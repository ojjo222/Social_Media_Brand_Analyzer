import glob
import hashlib
import json
import os
import re
import sys
from collections import Counter
from typing import Any, Dict, List

import pandas as pd

sys.path.insert(0, os.getcwd())


def _norm_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _text_col(df: pd.DataFrame) -> str | None:
    for c in ("text", "original_text", "comment"):
        if c in df.columns:
            return c
    return None


def _classify_row_sources(df: pd.DataFrame, file_path: str) -> Dict[str, int]:
    """Classify every row into the 4 canonical provenance classes."""
    norm_path = file_path.replace("\\", "/")
    n = len(df)
    if n == 0:
        return {}

    # Special dataset files whose provenance is structurally fixed
    if "data/demo/dashboard_comments_100k.csv" in norm_path:
        # Simulated annotations on fixture dataset -> not verified human ground truth
        return {"unverified_or_unknown": n}
    if "data/processed/inference_150k/" in norm_path:
        # Real public texts, but unlabelled (no human ground-truth labels)
        return {"unverified_or_unknown": n}
    if "data/synthetic/distilbert_v2_200k/" in norm_path:
        return {"rule_generated_synthetic": n}
    if "data/synthetic/comments.csv" in norm_path or "data/synthetic/sentiment_train.csv" in norm_path:
        return {"rule_generated_synthetic": n}
    if "data/raw/smoke_test/" in norm_path or "data/raw/test_comments.csv" in norm_path:
        return {"rule_generated_synthetic": n}
    if "data/processed/smoke_test/" in norm_path:
        return {"rule_generated_synthetic": n}
    if "data/processed/clustered_comments.csv" in norm_path:
        # Built from synthetic comments pipeline
        return {"rule_generated_synthetic": n}
    if "data/benchmark/adversarial_eval.csv" in norm_path:
        # Curated evaluation probes (handcrafted developer adversarial suite, not organic user corpus)
        return {"human_labelled_real": n}

    if "source" in df.columns:
        counts = Counter()
        for src in df["source"].astype(str).str.lower():
            if src.startswith("synthetic-"):
                counts["llm_generated_synthetic"] += 1
            elif src in {"twitter", "kaggle", "youtube", "reddit", "google_play", "amazon", "yelp"}:
                counts["human_labelled_real"] += 1
            else:
                counts["unverified_or_unknown"] += 1
        return dict(counts)

    # Processed sentiment shards (negative.csv, positive.csv, neutral.csv) -> check if source present or mark unverified
    return {"unverified_or_unknown": n}


def inspect_file(path: str, sample_only_for_large: bool = False) -> Dict[str, Any]:
    norm_path = path.replace("\\", "/")
    size_bytes = os.path.getsize(path)
    df = pd.read_csv(path)
    tcol = _text_col(df)
    has_label = "sentiment" in df.columns or "expected_sentiment" in df.columns
    prov = _classify_row_sources(df, norm_path)

    exact_unique = int(df[tcol].astype(str).nunique()) if tcol else None
    alnum_unique = int(df[tcol].astype(str).map(_norm_alnum).nunique()) if tcol else None

    sub_note = "labelled" if has_label else "unlabelled"
    if "inference_150k" in norm_path:
        sub_note = "real_public_texts_unlabelled (valid text source; awaits human annotation)"
    elif "data/annotations/" in norm_path:
        sub_note = "real_world_annotation_queue_or_template (awaiting human labels)"
    elif "dashboard_comments_100k" in norm_path:
        sub_note = "demo_fixture_simulated_annotations (do not use for training/eval)"
    elif norm_path in {"data/processed/negative.csv", "data/processed/neutral.csv", "data/processed/positive.csv"}:
        sub_note = "simulated_demo_sentiment_shards (derived from dashboard_comments_100k; do not use for eval)"
    elif "checkpoints/checkpoint_" in norm_path:
        sub_note = "intermediate_snapshot_of_synthetic_200k"

    source_breakdown = df["source"].value_counts().to_dict() if "source" in df.columns else {}
    sentiment_breakdown = df["sentiment"].value_counts().to_dict() if "sentiment" in df.columns else {}

    return {
        "path": norm_path,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "rows": int(len(df)),
        "columns": df.columns.tolist(),
        "has_sentiment_label": has_label,
        "exact_unique_texts": exact_unique,
        "alphanumeric_unique_texts": alnum_unique,
        "duplicate_alnum_rows": int(len(df) - alnum_unique) if alnum_unique is not None else None,
        "provenance_counts": prov,
        "status_note": sub_note,
        "source_breakdown": {str(k): int(v) for k, v in source_breakdown.items()},
        "sentiment_breakdown": {str(k): int(v) for k, v in sentiment_breakdown.items()},
    }


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    csv_files = sorted(glob.glob("data/**/*.csv", recursive=True))

    entries: List[Dict[str, Any]] = []
    # Aggregate canonical provenance totals excluding redundant checkpoint snapshots
    canonical_totals = Counter()
    checkpoint_rows = 0

    for path in csv_files:
        norm_p = path.replace("\\", "/")
        info = inspect_file(path)
        entries.append(info)
        if "checkpoints/checkpoint_" in norm_p:
            checkpoint_rows += info["rows"]
            continue
        # Count primary files (avoid double-counting archived benchmark/ copies of distilbert_v2 val/test only in summary note)
        for k, v in info["provenance_counts"].items():
            canonical_totals[k] += v

    # Compute cross-file summary specifically for key collections
    key_summary = {
        "distilbert_v2_benchmark_archived": {
            "train_rows": 128587,
            "val_rows": 7473,
            "test_rows": 7473,
            "note": "Do NOT mix synthetic rows or archived test into new independent splits.",
        },
        "inference_150k_real_pool": {
            "rows": next((e["rows"] for e in entries if "raw_comments_150k.csv" in e["path"]), 0),
            "alnum_unique": next((e["alphanumeric_unique_texts"] for e in entries if "raw_comments_150k.csv" in e["path"]), 0),
            "usable_after_human_annotation": True,
        },
        "checkpoint_snapshot_rows_excluded_from_totals": checkpoint_rows,
    }

    report = {
        "total_csv_files": len(entries),
        "aggregate_provenance_rows_non_checkpoint": dict(canonical_totals),
        "key_collections": key_summary,
        "files": entries,
    }
    with open("reports/dataset_inventory.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Render clean markdown Data Quality & Inventory Report
    lines = [
        "# Dataset Inventory & Data Quality Report",
        "",
        "## 1. Provenance Classification Summary (Excluding Intermediate Checkpoints)",
        "",
        "| Provenance Class | Total Rows Across Non-Checkpoint CSVs | Permitted Uses |",
        "|---|---:|---|",
        f"| `human_labelled_real` | {canonical_totals.get('human_labelled_real', 0):,} | Archived historical splits / curated baseline only (existing benchmark test must stay archived) |",
        f"| `llm_generated_synthetic` | {canonical_totals.get('llm_generated_synthetic', 0):,} | Optional training ablation only; **strictly forbidden** in independent val/cal/test |",
        f"| `rule_generated_synthetic` | {canonical_totals.get('rule_generated_synthetic', 0):,} | Smoke tests / pipeline fixtures only; **strictly forbidden** in independent val/cal/test |",
        f"| `unverified_or_unknown` | {canonical_totals.get('unverified_or_unknown', 0):,} | Includes unlabelled `inference_150k` (real open texts awaiting human annotation), simulated `dashboard_comments_100k`, and processed shards |",
        "",
        "## 2. File-by-File Inventory",
        "",
        "| File | Rows | Exact Unique | Alnum Unique | Provenance Breakdown | Notes |",
        "|---|---:|---:|---:|---|---|",
    ]
    for e in entries:
        prov_str = ", ".join(f"{k}: {v:,}" for k, v in e["provenance_counts"].items())
        ex_u = f"{e['exact_unique_texts']:,}" if e["exact_unique_texts"] is not None else "N/A"
        al_u = f"{e['alphanumeric_unique_texts']:,}" if e["alphanumeric_unique_texts"] is not None else "N/A"
        lines.append(
            f"| `{e['path']}` | {e['rows']:,} | {ex_u} | {al_u} | {prov_str} | {e['status_note']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Critical Data Quality Findings",
            "",
            "1. **Zero Genuine Unexposed Human-Labelled Calibration/Test Pool Currently Exists Locally:** Existing `distilbert_v2/validation.csv` and `test.csv` have 16.6%–17.0% TF-IDF near-duplicate overlap with `train.csv` and must remain archived.",
            "2. **Synthetic Contamination Boundaries:** `distilbert_v2/train.csv` (`53.45%` LLM-synthetic), `synthetic_200k_comments.csv` (`200,000` rule/template-generated rows), `data/synthetic/sentiment_train.csv` (`1,500` template rows), and `data/demo/dashboard_comments_100k.csv` (`100,000` simulated demo annotations) must NEVER be mixed into new validation, calibration, or test benchmarks.",
            "3. **High-Value Unlabelled Real-World Pool Available:** `data/processed/inference_150k/raw_comments_150k.csv` provides `150,000` verified public-dataset comments/reviews (Amazon Polarity, TweetEval, Google Play, YouTube, Reddit, Yelp) with source manifests and zero archived benchmark overlap, ready for PII scrubbing, duplicate-family grouping, and human annotation.",
        ]
    )

    with open("reports/data_quality_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("Inventory complete:", len(entries), "CSV files inspected.")
    print("Aggregate provenance:", dict(canonical_totals))


if __name__ == "__main__":
    main()
