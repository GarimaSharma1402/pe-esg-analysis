from dataclasses import replace
from datetime import date

import pytest

pymupdf = pytest.importorskip("pymupdf")

from pe_esg_analysis.dashboard_analysis import analyze_report, summarize_relevance


class Detector:
    def tokenizer(self, text, **kwargs):
        return {"input_ids": list(range(len(text.split()) + 2))}

    def predict_many(self, texts, batch_size):
        return [("flood" in text.lower(), 0.9) for text in texts]


def make_pdf():
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "A facility faces significant flood risks.")
    document.new_page()
    document.new_page().insert_text((72, 72), "An unrelated disclosure.")
    data = document.tobytes()
    document.close()
    return data


def test_analyze_report_preserves_pages_and_warns_about_unreadable_pages():
    result = analyze_report(
        make_pdf(), "report.pdf", "Example", date(2022, 1, 1), date(2023, 1, 1), 1, 3, Detector()
    )
    assert [prediction.page for prediction in result.predictions] == ["1", "3"]
    assert [prediction.is_climate_related for prediction in result.predictions] == [True, False]
    assert result.metadata["extraction_pages"][1]["status"] == "unreadable or blank"
    assert len(result.metadata["pdf_sha256"]) == 64


def test_analyze_report_rejects_post_cutoff_and_empty_extraction():
    pdf = make_pdf()
    with pytest.raises(ValueError, match="strictly before"):
        analyze_report(pdf, "report.pdf", "Example", date(2023, 1, 1), date(2023, 1, 1), 1, 1, Detector())
    with pytest.raises(ValueError, match="No readable text"):
        analyze_report(pdf, "report.pdf", "Example", date(2022, 1, 1), date(2023, 1, 1), 2, 2, Detector())
    with pytest.raises(ValueError, match="invalid physical PDF page range"):
        analyze_report(pdf, "report.pdf", "Example", date(2022, 1, 1), date(2023, 1, 1), 1, 4, Detector())


def test_summary_uses_highest_relevance_per_category_and_keeps_ties():
    result = analyze_report(
        make_pdf(), "report.pdf", "Example", date(2022, 1, 1), date(2023, 1, 1), 1, 1, Detector()
    )
    base = result.predictions[0]
    predictions = [
        replace(base, risk_category="physical", financial_relevance="medium", page="1"),
        replace(base, risk_category="physical", financial_relevance="high", page="2"),
        replace(base, risk_category="physical", financial_relevance="high", page="2"),
        replace(base, risk_category="regulatory", financial_relevance="high", page="3"),
        replace(base, risk_category="transition", financial_relevance="low", page="4"),
        replace(base, is_climate_related=False, risk_category="other", financial_relevance="high", page="5"),
    ]
    summaries = summarize_relevance(predictions)
    assert [(item.category, item.highest_relevance) for item in summaries] == [
        ("physical", "high"), ("regulatory", "high"), ("transition", "low")
    ]
    assert summaries[0].flagged_blocks == 3
    assert summaries[0].pages_at_highest_relevance == ["2"]
    assert summarize_relevance([replace(base, is_climate_related=False)]) == []
