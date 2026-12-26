# PE ESG Analysis

Reproducible research code for detecting and structuring climate-risk evidence in private-equity acquisition targets.

The pipeline produces auditable CSV/JSON outputs and publication-ready summary tables.
An optional local dashboard screens individual annual-report PDFs.

## Dashboard: screen one report

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dashboard]"
.\.venv\Scripts\python.exe -m streamlit run src\pe_esg_analysis\dashboard.py --server.address localhost
```

If you do not already have `.venv`, create it first with `python -m venv .venv`.
Open the local URL printed by Streamlit. Upload a text-readable PDF, enter the
company name, filing/publication date and acquisition announcement date, and
select the first and last pages to analyze, using the numbers in your PDF viewer.
Both pages are included; viewer page numbers may differ from the numbers printed
in the report. The filing date must be strictly before the announcement. Click
**Analyze report**, watch the elapsed time while it runs, review the flagged
passages against their source pages, and download the predictions CSV and
extraction/provenance JSON. The first run may download the pinned ClimateBERT
model from Hugging Face; inference is local.

An example is `data/raw_documents/mimecast_2021.pdf`: Mimecast's 2021 Form 10-K
was filed on 2021-05-27, before Permira's 2021-12-07 acquisition announcement.
The downloaded PDF has 113 physical pages; use pages 1-113 to screen the whole
rendered filing, or select a smaller range for a quicker test.
The [SEC filing](https://www.sec.gov/Archives/edgar/data/1644675/000156459021030433/mime-10k_20210331.htm),
[announcement](https://media.permira.com/media/1relywtv/mimecast-permira-press-release.pdf),
and [completion announcement](https://www.sec.gov/Archives/edgar/data/1644675/000119312522157539/d302077dex991.htm)
provide source context. The PDF is a third-party rendering and must be checked
against the filing, including relevant page ranges; local reports are ignored by Git.
If it is absent in a fresh clone, download the
[PDF rendering](https://www.dealpointdata.com/rj?vb=Action.downloadPDF&app=corp&id=000156459021030433_mime-10k_20210331htm)
yourself and check its contents before use.

The dashboard processes the uploaded PDF in the local Streamlit process and
does not add it to the research corpus. It flags unreadable or blank pages but
does not perform OCR; such results are incomplete. Text extraction can be
imperfect even on pages marked readable. This is **climate-disclosure
screening**, not full ESG analysis, a company risk ranking, or an estimated
financial impact. The dashboard summarizes the highest rule-based financial
relevance among model-flagged passages for each category, including all
categories tied at the highest level. One passage can determine a category's
summary; no flags means no rating, not low risk. This is not an overall ESG
score. ClimateBERT flags and the rule-based specificity, category and financial
relevance labels are unreviewed and may be wrong. Check the complete passage and
original PDF page before use; no flagged passages does not
establish that a company has no climate risks. Counts depend on PDF extraction
and should not be compared as risk scores.

## Workflow

1. Prepare `data/company_metadata.csv` with `company_id`, `company_name`, `acquisition_announcement_date`, and optional `industry`.
2. Extract the locally downloaded PDFs (see `data/README.md` for current exclusions):

```powershell
python -m pip install -e ".[pdf,transformers,dev]"
python -m pe_esg_analysis.cli extract
```

The command writes `data/processed_text/disclosures.csv` and an extraction
report. Pages refer to 1-based physical PDF pages, not printed page numbers.
Review the report and extracted text before analysis. The command exits with an
error when any document or page is excluded or unreadable.

3. Run:
```powershell
python -m pip install -e ".[transformers,dev]"
python -m pe_esg_analysis.cli run `
  --disclosures data/processed_text/disclosures.csv `
  --companies data/company_metadata.csv `
  --output-dir outputs
```

The extractor uses PDF text blocks as approximate paragraphs, splitting blocks
over the model limit at word boundaries using the pinned ClimateBERT tokenizer.
PDF layout, tables, page breaks and OCR can require manual correction; the
result is not a validated annotation dataset. Files in `data/processed_text/`
are ignored by Git and should not be published without checking usage rights.
The default climate detector is the pretrained
[`climatebert/distilroberta-base-climate-detector`](https://huggingface.co/climatebert/distilroberta-base-climate-detector),
pinned to revision `2c3bc660d45a59e31b35f5d3e365ee4f59fdf76c`.
The first run downloads model files from Hugging Face; inference is local.
The detector is trained on English paragraphs, not sentences. Paragraphs longer than
512 tokens cause an error rather than silent truncation; split them before analysis.
`climate_confidence` is the predicted class probability, not a financial-risk score.
Use `--climate-detector heuristic` to run the original keyword baseline without
the optional transformer dependencies. Specificity, risk category and financial
relevance in `run` are still heuristic, not ClimateBERT outputs.

After manually labeling records, train the transparent supervised baseline:

```powershell
python -m pe_esg_analysis.cli prepare-annotations
# Complete the two annotation sheets before training or evaluation.
python -m pe_esg_analysis.cli train `
  --disclosures data/processed_text/annotations/train_disclosures.csv `
  --companies data/company_metadata.csv `
  --annotations data/processed_text/annotations/train_annotations.csv `
  --prediction-disclosures data/processed_text/annotations/test_disclosures.csv `
  --output-dir outputs
```

The default preparation selects 50 records per company, with 16 companies for
training and 4 for testing. This is a starting sample, not a validated sample
size. See [data/README.md](data/README.md) for the sampling protocol, annotation
codebook, and limitations. The command refuses to overwrite existing sheets.
Training and held-out records must not overlap. If `--prediction-disclosures`
is omitted, predictions are in-sample and unsuitable for reporting test performance.
For credible generalization, split by company or document before annotation/model
development; overlapping or near-duplicate passages can leak across record IDs.
The TF-IDF training command fits climate, specificity and risk models, so the
reviewed training set must supply at least two labeled classes for each task.
It ignores blank downstream labels instead of treating blanks as classes.

## Annotation format

The prepared annotation sheets contain `record_id`, source text and provenance,
`is_climate_related`, `is_specific`, `risk_category`, `financial_relevance`,
`annotation_status`, and `notes`. Labels are blank until a human annotates them.
For these sheets, every record must be marked `complete` or `unusable` before
training or evaluation; unusable records require a reason and are excluded.
Non-climate records have blank downstream labels. Legacy annotation files
without an `annotation_status` column remain supported.

```powershell
python -m pe_esg_analysis.cli evaluate `
  --predictions outputs/predictions.csv `
  --annotations data/processed_text/annotations/test_annotations.csv `
  --output outputs/evaluation.json
```

Run predictions on the held-out disclosures first. Evaluation writes JSON with per-class precision, recall, F1, support and confusion
matrices (rows are actual labels; columns are predictions), plus summary and
per-class CSV files. Macro scores average the labels observed in the evaluated
annotations or predictions. Blank labels are omitted independently for each task;
post-cutoff records and missing prediction IDs are rejected. Compare ClimateBERT
and TF-IDF using the same held-out annotated records and disclose the task-specific
sample counts. Evaluate climate detection separately from downstream predictions:
the latter are end-to-end results and depend on the climate gate.

### Climate detector comparison

With the reviewed local annotation sheets and the `transformers` extra available,
run both detectors on the same held-out records:

```powershell
python -m pe_esg_analysis.cli compare-climate --output-dir outputs/climate_comparison
```

The command trains the TF-IDF baseline on reviewed training records, runs the
pinned pretrained ClimateBERT detector, checks the company split and exact
training-text overlap, and writes aggregate metrics and paired record IDs.
It refuses to overwrite an existing output directory. It reports the random
sample and selected challenge set separately and suppresses precision and F1
for single-class sets. Near-duplicate overlap remains possible. The comparison
is for climate relevance only; the two pipelines' downstream classifiers differ.

Preliminary run on 2026-11-28:

| Held-out set | ClimateBERT | TF-IDF |
| --- | --- | --- |
| 153 reviewed random negatives | 153/153 correctly negative | 153/153 correctly negative |
| 6 selected challenge positives | 5/6 detected | 2/6 detected |

The random sample had no reviewed positives and excluded 47 unusable rows. The
challenge examples were AI-suggested, human-reviewed, selected for climate
content, and previously inspected. Its small, all-positive sample cannot give
representative precision or F1. These results are exploratory, not reliable
generalization estimates; more independently evaluated examples are needed.
Local annotations, reports and predictions are Git-ignored.

The financial relevance rules are exploratory: they look for potential financial
or operational impacts, with explicit material-adverse or significant
financial-impact language in the same sentence for high relevance. A percentage, specificity, or risk category
alone does not imply financial impact. The score is a rule-based indicator, not
an estimated amount. Specificity and risk classification use either exploratory
rules or the supervised baseline described above. Evidence selection prefers a
climate-related sentence with risk or impact language rather than the longest
sentence. These rules can miss context, mix unrelated risks, or select imperfect
evidence; inspect the full passage and verify the source before use. They have
not been established as reliable on held-out PE targets.
