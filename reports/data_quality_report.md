# Dataset Inventory & Data Quality Report

## 1. Provenance Classification Summary (Excluding Intermediate Checkpoints)

| Provenance Class | Total Rows Across Non-Checkpoint CSVs | Permitted Uses |
|---|---:|---|
| `human_labelled_real` | 224,667 | Archived historical splits / curated baseline only (existing benchmark test must stay archived) |
| `llm_generated_synthetic` | 137,469 | Optional training ablation only; **strictly forbidden** in independent val/cal/test |
| `rule_generated_synthetic` | 202,314 | Smoke tests / pipeline fixtures only; **strictly forbidden** in independent val/cal/test |
| `unverified_or_unknown` | 351,197 | Includes unlabelled `inference_150k` (real open texts awaiting human annotation), simulated `dashboard_comments_100k`, and processed shards |

## 2. File-by-File Inventory

| File | Rows | Exact Unique | Alnum Unique | Provenance Breakdown | Notes |
|---|---:|---:|---:|---|---|
| `data/annotations/annotation_queue.csv` | 1,195 | N/A | N/A | unverified_or_unknown: 1,195 | real_world_annotation_queue_or_template (awaiting human labels) |
| `data/annotations/external_import_template.csv` | 2 | N/A | N/A | unverified_or_unknown: 2 | real_world_annotation_queue_or_template (awaiting human labels) |
| `data/benchmark/adversarial_eval.csv` | 35 | 35 | 35 | human_labelled_real: 35 | labelled |
| `data/benchmark/distilbert_v2/test.csv` | 7,473 | 7,473 | 7,427 | human_labelled_real: 7,473 | labelled |
| `data/benchmark/distilbert_v2/train.csv` | 128,587 | 128,587 | 126,434 | human_labelled_real: 59,858, llm_generated_synthetic: 68,729 | labelled |
| `data/benchmark/distilbert_v2/validation.csv` | 7,473 | 7,473 | 7,416 | human_labelled_real: 7,473 | labelled |
| `data/benchmark/test.csv` | 7,473 | 7,473 | 7,427 | human_labelled_real: 7,473 | labelled |
| `data/benchmark/train.csv` | 59,780 | 59,780 | 58,131 | human_labelled_real: 59,780 | labelled |
| `data/benchmark/validation.csv` | 7,473 | 7,473 | 7,416 | human_labelled_real: 7,473 | labelled |
| `data/demo/dashboard_comments_100k.csv` | 100,000 | 100,000 | 99,725 | unverified_or_unknown: 100,000 | demo_fixture_simulated_annotations (do not use for training/eval) |
| `data/processed/clustered_comments.csv` | 273 | 170 | 153 | rule_generated_synthetic: 273 | labelled |
| `data/processed/inference_150k/raw_comments_150k.csv` | 150,000 | 150,000 | 149,461 | unverified_or_unknown: 150,000 | real_public_texts_unlabelled (valid text source; awaits human annotation) |
| `data/processed/negative.csv` | 32,029 | 32,029 | 32,001 | unverified_or_unknown: 32,029 | simulated_demo_sentiment_shards (derived from dashboard_comments_100k; do not use for eval) |
| `data/processed/neutral.csv` | 18,854 | 18,854 | 18,828 | unverified_or_unknown: 18,854 | simulated_demo_sentiment_shards (derived from dashboard_comments_100k; do not use for eval) |
| `data/processed/positive.csv` | 49,117 | 49,117 | 49,039 | unverified_or_unknown: 49,117 | simulated_demo_sentiment_shards (derived from dashboard_comments_100k; do not use for eval) |
| `data/processed/smoke_test/clustered_complaints.csv` | 8 | 8 | 8 | rule_generated_synthetic: 8 | unlabelled |
| `data/processed/smoke_test/negative.csv` | 8 | 8 | 8 | rule_generated_synthetic: 8 | labelled |
| `data/processed/smoke_test/neutral.csv` | 4 | 4 | 4 | rule_generated_synthetic: 4 | labelled |
| `data/processed/smoke_test/positive.csv` | 3 | 3 | 3 | rule_generated_synthetic: 3 | labelled |
| `data/raw/comments_batch_01.csv` | 10,000 | 10,000 | 9,844 | human_labelled_real: 10,000 | labelled |
| `data/raw/comments_batch_02.csv` | 10,000 | 10,000 | 9,878 | human_labelled_real: 10,000 | labelled |
| `data/raw/comments_batch_03.csv` | 10,000 | 10,000 | 9,548 | human_labelled_real: 10,000 | labelled |
| `data/raw/comments_batch_04.csv` | 10,000 | 10,000 | 9,580 | human_labelled_real: 10,000 | labelled |
| `data/raw/comments_batch_05.csv` | 10,000 | 10,000 | 9,606 | human_labelled_real: 10,000 | labelled |
| `data/raw/comments_batch_06.csv` | 10,000 | 10,000 | 9,638 | human_labelled_real: 10,000 | labelled |
| `data/raw/comments_batch_07.csv` | 10,000 | 10,000 | 9,631 | human_labelled_real: 10,000 | labelled |
| `data/raw/comments_batch_08.csv` | 10,000 | 10,000 | 9,789 | human_labelled_real: 5,102, llm_generated_synthetic: 4,898 | labelled |
| `data/raw/comments_batch_09.csv` | 3,727 | 3,727 | 3,723 | llm_generated_synthetic: 3,727 | labelled |
| `data/raw/comments_batch_10.csv` | 10,000 | 10,000 | 9,990 | llm_generated_synthetic: 10,000 | labelled |
| `data/raw/comments_batch_11.csv` | 10,000 | 10,000 | 9,994 | llm_generated_synthetic: 10,000 | labelled |
| `data/raw/comments_batch_12.csv` | 10,000 | 10,000 | 9,986 | llm_generated_synthetic: 10,000 | labelled |
| `data/raw/comments_batch_13.csv` | 10,000 | 10,000 | 9,984 | llm_generated_synthetic: 10,000 | labelled |
| `data/raw/comments_batch_14.csv` | 10,000 | 10,000 | 9,991 | llm_generated_synthetic: 10,000 | labelled |
| `data/raw/comments_batch_15.csv` | 10,000 | 10,000 | 9,978 | llm_generated_synthetic: 10,000 | labelled |
| `data/raw/comments_batch_16.csv` | 115 | 115 | 115 | llm_generated_synthetic: 115 | labelled |
| `data/raw/smoke_test/smoke_comments.csv` | 15 | 15 | 15 | rule_generated_synthetic: 15 | unlabelled |
| `data/raw/test_comments.csv` | 3 | 3 | 3 | rule_generated_synthetic: 3 | unlabelled |
| `data/synthetic/comments.csv` | 800 | 413 | 359 | rule_generated_synthetic: 800 | labelled |
| `data/synthetic/distilbert_v2_200k/checkpoints/checkpoint_025000.csv` | 25,000 | 25,000 | 25,000 | rule_generated_synthetic: 25,000 | intermediate_snapshot_of_synthetic_200k |
| `data/synthetic/distilbert_v2_200k/checkpoints/checkpoint_050000.csv` | 50,000 | 50,000 | 50,000 | rule_generated_synthetic: 50,000 | intermediate_snapshot_of_synthetic_200k |
| `data/synthetic/distilbert_v2_200k/checkpoints/checkpoint_075000.csv` | 75,000 | 75,000 | 75,000 | rule_generated_synthetic: 75,000 | intermediate_snapshot_of_synthetic_200k |
| `data/synthetic/distilbert_v2_200k/checkpoints/checkpoint_100000.csv` | 100,000 | 100,000 | 100,000 | rule_generated_synthetic: 100,000 | intermediate_snapshot_of_synthetic_200k |
| `data/synthetic/distilbert_v2_200k/checkpoints/checkpoint_125000.csv` | 125,000 | 125,000 | 125,000 | rule_generated_synthetic: 125,000 | intermediate_snapshot_of_synthetic_200k |
| `data/synthetic/distilbert_v2_200k/checkpoints/checkpoint_150000.csv` | 150,000 | 150,000 | 150,000 | rule_generated_synthetic: 150,000 | intermediate_snapshot_of_synthetic_200k |
| `data/synthetic/distilbert_v2_200k/checkpoints/checkpoint_175000.csv` | 175,000 | 175,000 | 175,000 | rule_generated_synthetic: 175,000 | intermediate_snapshot_of_synthetic_200k |
| `data/synthetic/distilbert_v2_200k/checkpoints/checkpoint_200000.csv` | 200,000 | 200,000 | 200,000 | rule_generated_synthetic: 200,000 | intermediate_snapshot_of_synthetic_200k |
| `data/synthetic/distilbert_v2_200k/synthetic_200k_comments.csv` | 200,000 | 200,000 | 200,000 | rule_generated_synthetic: 200,000 | labelled |
| `data/synthetic/sentiment_train.csv` | 1,200 | 513 | 413 | rule_generated_synthetic: 1,200 | labelled |

## 3. Critical Data Quality Findings

1. **Zero Genuine Unexposed Human-Labelled Calibration/Test Pool Currently Exists Locally:** Existing `distilbert_v2/validation.csv` and `test.csv` have 16.6%–17.0% TF-IDF near-duplicate overlap with `train.csv` and must remain archived.
2. **Synthetic Contamination Boundaries:** `distilbert_v2/train.csv` (`53.45%` LLM-synthetic), `synthetic_200k_comments.csv` (`200,000` rule/template-generated rows), `data/synthetic/sentiment_train.csv` (`1,500` template rows), and `data/demo/dashboard_comments_100k.csv` (`100,000` simulated demo annotations) must NEVER be mixed into new validation, calibration, or test benchmarks.
3. **High-Value Unlabelled Real-World Pool Available:** `data/processed/inference_150k/raw_comments_150k.csv` provides `150,000` verified public-dataset comments/reviews (Amazon Polarity, TweetEval, Google Play, YouTube, Reddit, Yelp) with source manifests and zero archived benchmark overlap, ready for PII scrubbing, duplicate-family grouping, and human annotation.
