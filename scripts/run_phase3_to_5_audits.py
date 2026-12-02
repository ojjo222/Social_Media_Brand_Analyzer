import glob
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

sys.path.insert(0, os.getcwd())

from src.pipeline import Pipeline
from src.sentiment.calibration import compute_ece
from src.sentiment.distilbert_analyzer import DistilBertSentimentAnalyzer, clean_text_for_transformer

LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
INV_LABEL = {0: "negative", 1: "neutral", 2: "positive"}


def _alnum_norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _max_train_tfidf_cos(train_texts: list[str], query_texts: list[str], chunk_size: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=120000, sublinear_tf=True)
    x_tr = vec.fit_transform(train_texts)
    x_q = vec.transform(query_texts)
    max_sims = np.zeros(len(query_texts), dtype=np.float32)
    best_idx = np.zeros(len(query_texts), dtype=np.int32)
    for start in range(0, len(query_texts), chunk_size):
        end = min(start + chunk_size, len(query_texts))
        sims = (x_q[start:end] @ x_tr.T).toarray()
        idx_chunk = np.argmax(sims, axis=1)
        val_chunk = sims[np.arange(end - start), idx_chunk]
        max_sims[start:end] = val_chunk
        best_idx[start:end] = idx_chunk
    return max_sims, best_idx


def _classify_pair_overlap(test_txt: str, train_txt: str, sim: float) -> str:
    a_te = _alnum_norm(test_txt)
    a_tr = _alnum_norm(train_txt)
    if test_txt.strip().lower() == train_txt.strip().lower():
        return "exact_case_insensitive_duplicate"
    if a_te == a_tr:
        return "punctuation_or_handle_variant_duplicate"
    toks_te = set(a_te.split())
    toks_tr = set(a_tr.split())
    jacc = len(toks_te & toks_tr) / max(len(toks_te | toks_tr), 1)
    if len(toks_te) <= 4 or len(toks_tr) <= 4:
        return "short_phrase_natural_overlap"
    if jacc >= 0.75:
        return "near_duplicate_wording_or_template"
    return "shared_idiom_or_topic_similarity"


def run_all() -> None:
    os.makedirs("reports", exist_ok=True)
    t0 = time.time()

    print("[1/5] Loading datasets and DistilBERT v2...")
    train_df = pd.read_csv("data/benchmark/distilbert_v2/train.csv")
    val_df = pd.read_csv("data/benchmark/distilbert_v2/validation.csv")
    test_df = pd.read_csv("data/benchmark/distilbert_v2/test.csv")

    analyzer = DistilBertSentimentAnalyzer()
    if not analyzer.is_loaded():
        raise RuntimeError("DistilBERT model not loaded.")

    # Phase 4: Adversarial & Sarcasm evaluation
    print("[2/5] Running adversarial & sarcasm evaluation...")
    adv_df = pd.read_csv("data/benchmark/adversarial_eval.csv")
    pipe = Pipeline(sentiment_analyzer=analyzer)
    adv_texts = adv_df["text"].astype(str).tolist()
    adv_raw = analyzer.predict_batch(adv_texts, batch_size=32, return_logits=True)
    adv_pipe = pipe.process_batch([{"text": t, "platform": "eval", "brand": "eval"} for t in adv_texts], batch_size=32)

    adv_rows = []
    for row, raw_p, pipe_r in zip(adv_df.to_dict(orient="records"), adv_raw, adv_pipe):
        adv_rows.append(
            {
                "id": int(row["id"]),
                "category": row["category"],
                "text": row["text"],
                "expected_sentiment": row["expected_sentiment"],
                "raw_pred": raw_p["sentiment"],
                "raw_confidence": round(float(raw_p["confidence"]), 4),
                "margin": raw_p["margin"],
                "correct": raw_p["sentiment"] == row["expected_sentiment"],
                "pipeline_status": pipe_r["input_status"],
                "needs_review": pipe_r["needs_review"],
                "review_reasons": pipe_r["review_reasons"],
                "complaint_category": pipe_r["complaint_category"],
                "notes": row["notes"],
            }
        )
    adv_res_df = pd.DataFrame(adv_rows)
    by_cat = {}
    for cat, grp in adv_res_df.groupby("category"):
        by_cat[cat] = {
            "count": int(len(grp)),
            "raw_accuracy": round(float(grp["correct"].mean()), 4),
            "needs_review_count": int(grp["needs_review"].sum()),
            "avg_confidence_on_wrong": round(
                float(grp[~grp["correct"]]["raw_confidence"].mean()), 4
            )
            if (~grp["correct"]).any()
            else None,
        }

    # Check synthetic_200k_comments.csv sarcasm_indirect_irony subset
    syn_sarc_info = {"available": False}
    syn_path = "data/synthetic/distilbert_v2_200k/synthetic_200k_comments.csv"
    if os.path.exists(syn_path):
        syn_df = pd.read_csv(syn_path)
        if "subtype" in syn_df.columns or "category" in syn_df.columns:
            col = "subtype" if "subtype" in syn_df.columns else "category"
            sarc = syn_df[syn_df[col].astype(str).str.contains("sarcasm", case=False, na=False)]
        else:
            sarc = pd.DataFrame()
        # check columns & prompt/style
        syn_cols = syn_df.columns.tolist()
        if "phenomenon" in syn_cols:
            sarc = syn_df[syn_df["phenomenon"].astype(str).str.contains("sarcasm", case=False, na=False)]
        elif "style" in syn_cols:
            sarc = syn_df[syn_df["style"].astype(str) == "sarcasm_indirect_irony"]
        train_set = set(train_df["text"].astype(str))
        if len(sarc) > 0:
            unseen_sarc = sarc[~sarc["text"].astype(str).isin(train_set)].copy()
            sarc_sample = unseen_sarc.head(100) if len(unseen_sarc) > 0 else sarc.head(100)
            s_preds = analyzer.predict_batch(sarc_sample["text"].astype(str).tolist(), batch_size=32)
            s_acc = float(
                np.mean([p["sentiment"] == str(lbl).lower() for p, lbl in zip(s_preds, sarc_sample["sentiment"])])
            )
            syn_sarc_info = {
                "available": True,
                "total_synthetic_sarcasm_rows": int(len(sarc)),
                "in_distilbert_v2_train": int(sarc["text"].astype(str).isin(train_set).sum()),
                "unseen_synthetic_sarcasm_rows": int(len(unseen_sarc)),
                "eval_sample_size": int(len(sarc_sample)),
                "eval_accuracy_on_synthetic_sarcasm": round(s_acc, 4),
                "caveat": "LLM-generated synthetic irony is not equivalent to genuine human-labelled social-media sarcasm.",
            }
        else:
            syn_sarc_info = {"available": True, "columns": syn_cols, "note": "No sarcasm style column matched."}

    adv_report = {
        "total_cases": len(adv_rows),
        "overall_raw_accuracy": round(float(adv_res_df["correct"].mean()), 4),
        "overall_needs_review_rate": round(float(adv_res_df["needs_review"].mean()), 4),
        "wrong_cases_flagged_for_review": int(((~adv_res_df["correct"]) & adv_res_df["needs_review"]).sum()),
        "wrong_cases_total": int((~adv_res_df["correct"]).sum()),
        "by_category": by_cat,
        "synthetic_sarcasm_check": syn_sarc_info,
        "cases": adv_rows,
        "engineering_conclusion": (
            "Heuristic review triage can flag obvious mixed praise/failure contradictions for human review, "
            "but does NOT solve sarcasm or indirect irony. Real human-labelled sarcasm examples are required "
            "for genuine sarcasm robustness."
        ),
    }
    with open("reports/adversarial_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(adv_report, f, indent=2)
    print(f"[2/5] Adversarial overall raw accuracy: {adv_report['overall_raw_accuracy']:.4f}, review catch on errors: {adv_report['wrong_cases_flagged_for_review']}/{adv_report['wrong_cases_total']}")

    # Phase 3 & 5: Evaluate DistilBERT v2 once on data/benchmark/distilbert_v2/test.csv
    print("[3/5] Scoring DistilBERT v2 on benchmark test split (7,473 rows)...")
    test_texts = test_df["text"].astype(str).tolist()
    y_true = test_df["sentiment"].astype(str).str.lower().map(LABEL_MAP).to_numpy()
    preds = analyzer.predict_batch(test_texts, batch_size=64, return_logits=True)

    logits = np.array([p["logits"] for p in preds], dtype=np.float64)
    probs = np.array(
        [[p["probabilities"]["negative"], p["probabilities"]["neutral"], p["probabilities"]["positive"]] for p in preds],
        dtype=np.float64,
    )
    y_pred = np.argmax(probs, axis=1)
    max_conf = np.max(probs, axis=1)
    correct_mask = y_pred == y_true

    ece_report = compute_ece(probs, y_true, n_bins=10)
    high_conf_mask = max_conf >= 0.90
    high_conf_errors = int(np.sum((~correct_mask) & high_conf_mask))
    total_errors = int(np.sum(~correct_mask))

    # Audit independent calibration dataset availability
    batches = sorted(glob.glob("data/raw/comments_batch_*.csv"))
    bdf = pd.concat([pd.read_csv(b) for b in batches], ignore_index=True)
    all_used_clean = (
        set(train_df["text"].astype(str).map(clean_text_for_transformer).str.lower())
        | set(val_df["text"].astype(str).map(clean_text_for_transformer).str.lower())
        | set(test_df["text"].astype(str).map(clean_text_for_transformer).str.lower())
    )
    unexposed_clean = bdf[~bdf["text"].astype(str).map(clean_text_for_transformer).str.lower().isin(all_used_clean)]

    cal_report = {
        "model": "models/distilbert/gfg_distilbert_sentiment_v2",
        "evaluated_split": "data/benchmark/distilbert_v2/test.csv",
        "n_samples": len(test_df),
        "calibration_applied_in_production": False,
        "independent_calibration_split_available": False,
        "calibration_audit": {
            "validation_csv_rows": len(val_df),
            "validation_csv_usable_for_calibration": False,
            "reason_validation_unusable": "validation.csv was used for checkpoint selection during DistilBERT training and has 16.95% near-duplicate overlap with train.csv.",
            "test_csv_usable_for_calibration": False,
            "reason_test_unusable": "Fitting temperature on test.csv would cause benchmark leakage.",
            "inference_150k_has_labels": False,
            "raw_batches_unexposed_cleaned_rows": int(len(unexposed_clean)),
            "synthetic_200k_usable": False,
            "reason_synthetic_unusable": "Remaining rows in synthetic_200k_comments.csv are LLM-generated synthetic comments, not real human calibration labels.",
        },
        "uncalibrated_test_metrics": {
            **ece_report,
            "total_errors": total_errors,
            "errors_with_confidence_ge_0_90": high_conf_errors,
            "share_of_errors_with_confidence_ge_0_90": round(high_conf_errors / max(total_errors, 1), 4),
        },
        "limitation": (
            "No independent, genuinely real labelled calibration dataset exists locally in this repository. "
            "Per strict ML evaluation integrity, temperature scaling is implemented in src/sentiment/calibration.py "
            "(refusing validation/test leakage) but NOT fitted or deployed until a separate real labelled calibration split (e.g., 1,500-3,000 human-annotated comments) is collected."
        ),
    }
    with open("reports/calibration_report.json", "w", encoding="utf-8") as f:
        json.dump(cal_report, f, indent=2)
    print(f"[3/5] Uncalibrated test Acc={ece_report['accuracy']:.4f}, ECE={ece_report['ece']:.4f}, Brier={ece_report['brier_score']:.4f}, >=0.90 errors={high_conf_errors}/{total_errors}")

    # Phase 5: Benchmark Integrity & Stratified Breakdown
    print("[4/5] Computing train-test near-duplicate family audit & stratified breakdown...")
    train_clean = [clean_text_for_transformer(t).lower() for t in train_df["text"].astype(str)]
    test_clean = [clean_text_for_transformer(t).lower() for t in test_texts]
    val_clean = [clean_text_for_transformer(t).lower() for t in val_df["text"].astype(str)]

    max_sims, best_train_idx = _max_train_tfidf_cos(train_clean, test_clean, chunk_size=1000)

    exact_raw_overlap = int(test_df["text"].astype(str).isin(set(train_df["text"].astype(str))).sum())
    exact_clean_overlap = int(pd.Series(test_clean).isin(set(train_clean)).sum())
    exact_alnum_overlap = int(pd.Series([_alnum_norm(t) for t in test_texts]).isin(set(_alnum_norm(t) for t in train_df["text"].astype(str))).sum())

    overlap_types = Counter()
    near_dup_examples = defaultdict(list)
    train_raw_texts = train_df["text"].astype(str).tolist()
    train_sources = train_df["source"].astype(str).tolist()
    for i, sim in enumerate(max_sims):
        if sim >= 0.90:
            tr_i = int(best_train_idx[i])
            otype = _classify_pair_overlap(test_texts[i], train_raw_texts[tr_i], float(sim))
            overlap_types[otype] += 1
            if len(near_dup_examples[otype]) < 3:
                near_dup_examples[otype].append(
                    {
                        "test_text": test_texts[i],
                        "nearest_train_text": train_raw_texts[tr_i],
                        "train_source": train_sources[tr_i],
                        "test_source": str(test_df.iloc[i]["source"]),
                        "cosine": round(float(sim), 4),
                    }
                )

    def _subset_metrics(mask: np.ndarray) -> dict:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return {"count": 0}
        yt = y_true[idx]
        yp = y_pred[idx]
        return {
            "count": int(len(idx)),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(yt, yp, average="weighted", zero_division=0)), 4),
        }

    # Breakdown by source, overlap stratum, platform, top brands
    by_source = {
        str(src): _subset_metrics((test_df["source"].astype(str) == src).to_numpy())
        for src in sorted(test_df["source"].astype(str).unique())
    }
    by_platform = {
        str(pl): _subset_metrics((test_df["platform"].astype(str) == pl).to_numpy())
        for pl in sorted(test_df["platform"].astype(str).unique())
    }
    by_overlap_stratum = {
        "non_near_dup_cos_lt_0_85": _subset_metrics(max_sims < 0.85),
        "moderate_overlap_0_85_to_0_90": _subset_metrics((max_sims >= 0.85) & (max_sims < 0.90)),
        "near_dup_cos_ge_0_90": _subset_metrics(max_sims >= 0.90),
    }
    top_brands = test_df["brand"].astype(str).value_counts().head(12).index.tolist()
    by_brand = {
        str(br): _subset_metrics((test_df["brand"].astype(str) == br).to_numpy())
        for br in top_brands
    }

    with open("data/benchmark/distilbert_v2/dataset_summary.json", "r", encoding="utf-8") as f:
        ds_summary = json.load(f)

    integrity_report = {
        "benchmark_files": {
            "train": "data/benchmark/distilbert_v2/train.csv",
            "validation": "data/benchmark/distilbert_v2/validation.csv",
            "test": "data/benchmark/distilbert_v2/test.csv",
            "note": "Existing benchmark test.csv is preserved untouched as the historical baseline.",
        },
        "dataset_composition": {
            "train_rows": len(train_df),
            "train_sources": train_df["source"].value_counts().to_dict(),
            "train_synthetic_fraction": round(
                float(train_df["source"].astype(str).str.startswith("synthetic").mean()), 4
            ),
            "val_rows": len(val_df),
            "val_sources": val_df["source"].value_counts().to_dict(),
            "test_rows": len(test_df),
            "test_sources": test_df["source"].value_counts().to_dict(),
            "test_synthetic_fraction": round(
                float(test_df["source"].astype(str).str.startswith("synthetic").mean()), 4
            ),
            "reported_summary_provenance": ds_summary.get("sources"),
        },
        "train_test_overlap": {
            "exact_raw_text_matches": exact_raw_overlap,
            "exact_cleaned_text_matches": exact_clean_overlap,
            "exact_alphanumeric_matches": exact_alnum_overlap,
            "tfidf_cosine_ge_0_90_count": int(np.sum(max_sims >= 0.90)),
            "tfidf_cosine_ge_0_90_pct": round(float(np.mean(max_sims >= 0.90) * 100), 2),
            "classification_of_ge_0_90_pairs": dict(overlap_types),
            "sample_pairs_by_type": dict(near_dup_examples),
        },
        "overall_test_metrics": _subset_metrics(np.ones(len(test_df), dtype=bool)),
        "stratified_by_source": by_source,
        "stratified_by_overlap": by_overlap_stratum,
        "stratified_by_platform": by_platform,
        "stratified_top_brands": by_brand,
        "confusion_matrix_labels": ["negative", "neutral", "positive"],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1, 2], target_names=["negative", "neutral", "positive"], output_dict=True
        ),
        "future_independent_evaluation_protocol": {
            "1_dedup_grouping": "Normalize text (alphanumeric + minhash/TF-IDF >= 0.85 connected components) and group near-duplicate families BEFORE splitting (GroupShuffleSplit / StratifiedGroupKFold).",
            "2_zero_synthetic_benchmark": "Validation calibration and test benchmarks must contain 0% LLM-synthetic text; reserve synthetic data strictly for optional training augmentation experiments with ablation.",
            "3_stratification": "Stratify test benchmarks by source/platform (Twitter, Reddit, YouTube, app reviews), domain/brand, and genuine negative complaint categories.",
            "4_calibration_split": "Hold out an independent real human-labelled calibration split (~2,000 rows) separate from checkpoint selection validation and final test.",
            "5_adversarial_gate": "Always run adversarial/sarcasm & OOD gates alongside macro benchmark metrics.",
        },
    }
    with open("reports/benchmark_integrity_report.json", "w", encoding="utf-8") as f:
        json.dump(integrity_report, f, indent=2)

    elapsed = round(time.time() - t0, 1)
    print(f"[5/5] Completed all audits in {elapsed}s!")
    print("Stratified by source:", json.dumps(by_source))
    print("Stratified by overlap:", json.dumps(by_overlap_stratum))


if __name__ == "__main__":
    run_all()
