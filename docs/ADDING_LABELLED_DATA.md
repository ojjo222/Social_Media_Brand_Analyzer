# Adding New Labelled Data & Running Independent Evaluations

## Step 1 — Audit Existing Datasets (Optional Check)
```powershell
.\venv\Scripts\python.exe scripts/inventory_datasets.py
```
Outputs `reports/dataset_inventory.json` and `reports/data_quality_report.md`. Never mix synthetic data (`synthetic-*`, `synthetic_200k`, `dashboard_comments_100k`) or archived test benchmarks (`data/benchmark/test.csv`, `data/benchmark/distilbert_v2/test.csv`) into new evaluation splits.

---

## Step 2 — Import Permitted Real-World Unlabelled Comments
From `data/processed/inference_150k/raw_comments_150k.csv` (or an external public CSV/JSONL matching `data/annotations/external_import_template.csv`):
```powershell
.\venv\Scripts\python.exe scripts/import_real_data.py --sample-per-source 300 --group-duplicates
```
For custom CSV/JSONL files:
```powershell
.\venv\Scripts\python.exe scripts/import_real_data.py `
  --input path/to/public_reviews.csv `
  --source-name "Trustpilot Electronics 2026" `
  --source-license "CC-BY-4.0 / Public" `
  --platform trustpilot `
  --group-duplicates
```
The collector automatically:
- Scrubs PII (`<EMAIL>`, `<PHONE>`, `<IP>`, `<ORDER_ID>`).
- Blocks synthetic provenance markers.
- Removes exact/normalized overlaps with archived benchmark test/validation files.
- Assigns normalized IDs and `feedback_domain` tags (`schemas/collected_comment.schema.json`).

---

## Step 3 — Annotate & Adjudicate Humans Only
Start the Streamlit annotation UI:
```powershell
.\venv\Scripts\streamlit.exe run src/dashboard/annotate.py
```
Annotations are stored atomically in `data/annotations/annotations_log.csv` following `schemas/annotated_comment.schema.json`.
Resolve all `needs_expert_review` / `ambiguous` items in the **Expert Adjudication** tab before building benchmark splits.

---

## Step 4 — Build Duplicate-Family-Grouped Splits
Once sufficient `agreed`/`adjudicated` real records exist:
```powershell
.\venv\Scripts\python.exe scripts/build_dataset_splits.py `
  --annotations data/annotations/annotations_log.csv `
  --output-dir data/datasets/v1 `
  --version v1
```
Optional unseen-brand test isolation: add `--holdout-brands "Nykaa,Myntra"`.
This produces `dev_train.csv`, `dev_val.csv`, `calibration.csv`, `independent_test.csv`, and `split_manifest.json` (`schemas/dataset_split_manifest.schema.json`), enforcing **0 synthetic rows** and **0 archived test leakage**.

---

## Step 5 — Run Versioned Model Evaluation
Compare DistilBERT, TF-IDF baseline, confidence calibration, sarcasm accuracy, and complaint clustering:
```powershell
.\venv\Scripts\python.exe scripts/evaluate_models.py `
  --test-csv data/datasets/v1/independent_test.csv `
  --calibration-csv data/datasets/v1/calibration.csv `
  --run-version real_v1
```
Results are saved under `reports/eval_runs/real_v1/comparison_report.json` and `comparison_report.md`.
