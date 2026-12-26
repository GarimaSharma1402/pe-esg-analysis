"""Analysis of a single uploaded PDF without modifying the research corpus."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pymupdf

from .classifiers import DisclosureClassifiers
from .climatebert import MODEL_ID, MODEL_REVISION, ClimateBertDetector
from .extraction import extract_pdf_pages
from .full_corpus import _CachedDetector
from .pipeline import ResearchPipeline
from .preprocessing import clean_text
from .schemas import RELEVANCE_LEVELS, RISK_CATEGORIES, Company, Disclosure, Prediction


@dataclass
class DashboardResult:
    predictions: list[Prediction]
    metadata: dict[str, object]


@dataclass(frozen=True)
class CategorySummary:
    category: str
    highest_relevance: str
    flagged_blocks: int
    pages_at_highest_relevance: list[str]


def summarize_relevance(predictions: list[Prediction]) -> list[CategorySummary]:
    """Summarize the highest rule-based relevance among climate flags per category."""
    levels = {level: index for index, level in enumerate(RELEVANCE_LEVELS)}
    grouped: dict[str, list[Prediction]] = {}
    for prediction in predictions:
        if not prediction.is_climate_related:
            continue
        if prediction.risk_category not in RISK_CATEGORIES or prediction.financial_relevance not in levels:
            raise ValueError(f"Invalid screening labels for record_id: {prediction.record_id}")
        grouped.setdefault(prediction.risk_category, []).append(prediction)
    summaries = []
    for category, records in grouped.items():
        highest = max(records, key=lambda record: levels[record.financial_relevance]).financial_relevance
        pages = list(dict.fromkeys(record.page for record in records if record.financial_relevance == highest))
        summaries.append(CategorySummary(category, highest, len(records), pages))
    return sorted(summaries, key=lambda summary: (-levels[summary.highest_relevance], summary.category))


def analyze_report(
    pdf: bytes, filename: str, company_name: str, filing_date: date,
    announcement_date: date, start_page: int, end_page: int,
    detector: ClimateBertDetector,
) -> DashboardResult:
    if not company_name.strip():
        raise ValueError("Enter a company name.")
    if filing_date >= announcement_date:
        raise ValueError("The filing date must be strictly before the acquisition announcement date.")
    if not pdf:
        raise ValueError("The uploaded PDF is empty.")
    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")
        records, pages = extract_pdf_pages(
            document, detector.tokenizer, start_page, end_page, company_id="uploaded",
            document_id=Path(filename).stem, document_date=filing_date.isoformat(),
            source=filename, record_prefix="uploaded",
        )
    if not records:
        raise ValueError("No readable text was extracted from the selected pages. Scanned PDFs require OCR.")
    disclosures = [
        Disclosure(
            record_id=row["record_id"], company_id=row["company_id"], document_id=row["document_id"],
            document_date=filing_date, source=row["source"], page=row["page"], text=row["text"],
        )
        for row in records
    ]
    texts = list(dict.fromkeys(clean_text(record.text) for record in disclosures))
    cache = dict(zip(texts, detector.predict_many(texts, batch_size=32), strict=True))
    company = Company("uploaded", company_name.strip(), announcement_date)
    pipeline = ResearchPipeline(classifiers=DisclosureClassifiers(climate_detector=_CachedDetector(cache)))
    predictions = pipeline.analyze([company], disclosures)
    return DashboardResult(predictions, {
        "company_name": company.company_name,
        "filename": filename,
        "filing_date": filing_date.isoformat(),
        "acquisition_announcement_date": announcement_date.isoformat(),
        "selected_physical_pages": [start_page, end_page],
        "pdf_sha256": hashlib.sha256(pdf).hexdigest(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "other_classifiers": "exploratory rules",
        "extraction_pages": pages,
        "limitations": [
            "Results are unreviewed climate-disclosure screening, not an ESG or financial risk score.",
            "Counts are extracted text blocks, not independent risks.",
            "Unreadable pages and imperfect PDF extraction can cause missing evidence.",
            "Specificity, risk category and financial relevance use exploratory rules.",
        ],
    })
