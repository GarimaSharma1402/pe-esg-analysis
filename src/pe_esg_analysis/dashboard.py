"""Local Streamlit interface for single-report climate disclosure screening."""

import json
from dataclasses import asdict
from time import perf_counter

import pandas as pd
import pymupdf
import streamlit as st

from pe_esg_analysis.climatebert import ClimateBertDetector
from pe_esg_analysis.dashboard_analysis import analyze_report, summarize_relevance


@st.cache_resource
def load_detector() -> ClimateBertDetector:
    return ClimateBertDetector()


st.set_page_config(page_title="PE climate disclosure screening", layout="wide")
st.title("PE climate disclosure screening")
st.caption("Upload a pre-acquisition annual report to screen for climate-related passages.")
st.warning(
    "Research screening only: this is not a full ESG assessment or a financial risk score. "
    "Predictions and rule-based categories require human review."
)
st.info(
    "Use a text-readable PDF and verify its filing date and relevant page range. "
    "The first analysis may download the pinned ClimateBERT model; inference runs locally."
)

uploaded = st.file_uploader("Annual report PDF", type=["pdf"])
if uploaded is None:
    st.session_state.pop("dashboard_result", None)
    st.stop()

pdf = uploaded.getvalue()
try:
    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")
        page_count = len(document)
        if not page_count:
            raise ValueError("The PDF has no pages.")
except (ValueError, RuntimeError) as exc:
    st.session_state.pop("dashboard_result", None)
    st.error(f"Cannot open the PDF: {exc}")
    st.stop()

if st.session_state.get("dashboard_upload") != (uploaded.name, pdf):
    st.session_state.pop("dashboard_result", None)
    st.session_state["dashboard_upload"] = (uploaded.name, pdf)

st.caption(f"{uploaded.name}: {page_count} pages")
with st.form("report_details"):
    company = st.text_input("Company name")
    left, right = st.columns(2)
    filing = left.date_input("Filing or publication date", value=None)
    announcement = right.date_input("Acquisition announcement date", value=None)
    left, right = st.columns(2)
    start = left.number_input("First page to analyze", min_value=1, max_value=page_count, value=1)
    end = right.number_input("Last page to analyze", min_value=1, max_value=page_count, value=page_count)
    st.caption(
        "Both pages are included. Use the page numbers in your PDF viewer, "
        "which may differ from numbers printed in the report."
    )
    submitted = st.form_submit_button("Analyze report", type="primary")

if submitted:
    st.session_state.pop("dashboard_result", None)
    if not company.strip() or filing is None or announcement is None:
        st.error("Enter a company name, filing date and acquisition announcement date.")
    elif filing >= announcement:
        st.error("The filing date must be strictly before the acquisition announcement date.")
    elif start > end:
        st.error("The first page must not be after the last page.")
    else:
        try:
            started = perf_counter()
            with st.spinner(
                "Loading the model and analyzing the selected pages. This may take several minutes.",
                show_time=True,
            ):
                result = analyze_report(
                    pdf, uploaded.name, company, filing, announcement, start, end, load_detector()
                )
            result.metadata["processing_seconds"] = round(perf_counter() - started, 2)
            st.session_state["dashboard_result"] = result
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Analysis failed: {exc}")

result = st.session_state.get("dashboard_result")
if result is not None:
    metadata = result.metadata
    st.subheader(f"Results: {metadata['company_name']}")
    st.caption(
        f"File: {metadata['filename']} | Filing: {metadata['filing_date']} | "
        f"Announcement: {metadata['acquisition_announcement_date']} | "
        f"Pages analyzed: {metadata['selected_physical_pages'][0]}-{metadata['selected_physical_pages'][1]}"
    )
    duration = metadata.get("processing_seconds")
    if isinstance(duration, (int, float)):
        st.caption(f"Processing time: {duration:.1f} seconds")
    unreadable = [page["page"] for page in metadata["extraction_pages"] if page["status"] != "ok"]
    if unreadable:
        st.warning(
            f"Unreadable or blank pages: {', '.join(map(str, unreadable))}. "
            "Results are incomplete; inspect the original PDF and use OCR if needed."
        )
    predictions = pd.DataFrame([prediction.as_dict() for prediction in result.predictions])
    positives = predictions[predictions["is_climate_related"]]
    left, right = st.columns(2)
    left.metric("Extracted text blocks", len(predictions))
    right.metric("Model-flagged blocks", len(positives))
    st.caption("Counts depend on extraction and are not comparable company risk scores.")
    st.subheader("Financial relevance screening summary")
    summaries = summarize_relevance(result.predictions)
    metadata["financial_relevance_summary"] = {
        "method": "Highest rule-based financial relevance among climate-flagged blocks per category",
        "highest_relevance": summaries[0].highest_relevance if summaries else None,
        "categories": [asdict(summary) for summary in summaries],
    }
    if summaries:
        highest = summaries[0].highest_relevance
        leading = [summary.category.replace("_", " ") for summary in summaries if summary.highest_relevance == highest]
        st.markdown(f"**Highest flagged relevance: {highest.title()} - {', '.join(leading)}**")
        st.dataframe(
            pd.DataFrame([
                {
                    "Category": summary.category.replace("_", " ").title(),
                    "Highest relevance": summary.highest_relevance.title(),
                    "Flagged blocks": summary.flagged_blocks,
                    "Pages at highest relevance": ", ".join(summary.pages_at_highest_relevance),
                }
                for summary in summaries
            ]),
            hide_index=True, use_container_width=True,
        )
    else:
        st.info("No rating: no climate-related passages were flagged in the selected pages.")
    st.caption(
        "Each category shows its highest rule-based financial relevance among flagged blocks. "
        "A single passage can determine the result. This is not an ESG score or an assessment "
        "of actual risk or financial impact; verify the passages and source pages."
    )
    st.subheader("Flagged passages")
    if positives.empty:
        st.info("No passages were flagged. This does not mean the report contains no climate risk.")
    else:
        st.dataframe(
            positives[["page", "climate_confidence", "risk_category", "financial_relevance", "text"]],
            hide_index=True, use_container_width=True,
        )
        st.caption(
            "Confidence is the predicted class probability. Risk category and financial relevance "
            "are exploratory rules, not model predictions or impact estimates."
        )
    left, right = st.columns(2)
    left.download_button(
        "Download all predictions (CSV)", predictions.to_csv(index=False).encode("utf-8-sig"),
        file_name="climate_predictions.csv", mime="text/csv",
    )
    right.download_button(
        "Download provenance and extraction report (JSON)",
        json.dumps(metadata, indent=2).encode("utf-8"),
        file_name="climate_analysis_metadata.json", mime="application/json",
    )
