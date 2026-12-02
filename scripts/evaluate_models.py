import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)

sys.path.insert(0, os.getcwd())
from src.clustering.clusterer import ComplaintClusterer
from src.sentiment.analyzer import SentimentAnalyzer
from src.sentiment.calibration import TemperatureScaler, compute_ece, softmax_logits
from src.sentiment.distilbert_analyzer import DistilBertSentimentAnalyzer

LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}


def _extract_probs_and_preds(analyzer, texts: List[str], batch_size: int = 32, include_logits: bool = False):
    if hasattr(analyzer, "predict_batch") and include_logits and isinstance(analyzer, DistilBertSentimentAnalyzer):
        preds = analyzer.predict_batch(texts, batch_size=batch_size, return_logits=True)
    else:
        preds = analyzer.predict_batch(texts, batch_size=batch_size)
    probs = np.array(
        [
            [
                float(p.get("probabilities", {}).get("negative", 0.3333)),
                float(p.get("probabilities", {}).get("neutral", 0.3334)),
                float(p.get("probabilities", {}).get("positive", 0.3333)),
            ]
            for p in preds
        ],
        dtype=np.float64,
    )
    y_pred = np.array([LABEL_MAP.get(str(p.get("sentiment", "neutral")).lower(), 1) for p in preds], dtype=np.int64)
    logits = np.array([p["logits"] for p in preds], dtype=np.float64) if include_logits and "logits" in preds[0] else None
    return y_pred, probs, logits


def _score_classifier(name: str, y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    cal = compute_ece(probs, y_true, n_bins=10)
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1, 2], target_names=["negative", "neutral", "positive"], output_dict=True, zero_division=0
        ),
        "calibration": cal,
    }


def _evaluate_clustering(df_neg: pd.DataFrame, text_col: str, clusterer: ComplaintClusterer) -> Dict[str, Any]:
    if df_neg.empty or not clusterer.is_loaded():
        return {"evaluated": False, "reason": "No negative samples or clusterer unloaded."}
    texts = df_neg[text_col].astype(str).tolist()
    preds = clusterer.predict_batch(texts)
    cids = np.array([int(p.get("cluster_id", -1)) for p in preds])
    cats = [str(p.get("complaint_category", "")) for p in preds]
    uncertain_cnt = sum(1 for p in preds if p.get("uncertain"))

    out: Dict[str, Any] = {
        "evaluated": True,
        "method": getattr(clusterer, "method", None),
        "negative_count": len(texts),
        "uncertain_unassigned_count": int(uncertain_cnt),
        "uncertain_rate": round(uncertain_cnt / max(len(texts), 1), 4),
        "predicted_category_counts": dict(Counter(cats)),
    }

    # Unsupervised silhouette when >=2 non-noise clusters assigned
    valid_mask = cids >= 0
    if int(np.sum(valid_mask)) >= 4 and len(set(cids[valid_mask])) >= 2:
        _, emb = clusterer._encode_cleaned([texts[i] for i in np.where(valid_mask)[0]])
        out["silhouette_assigned_only"] = round(float(silhouette_score(emb, cids[valid_mask])), 4)

    # Supervised clustering metrics if human complaint_category labels exist
    cat_col = "complaint_category" if "complaint_category" in df_neg.columns else None
    if cat_col and df_neg[cat_col].notna().any():
        sub = df_neg[df_neg[cat_col].notna()].copy()
        gt = sub[cat_col].astype(str).tolist()
        pred_cats_sub = [cats[df_neg.index.get_loc(idx)] for idx in sub.index]
        # Purity by predicted cluster ID -> majority ground-truth category
        sub_cids = [int(cids[df_neg.index.get_loc(idx)]) for idx in sub.index]
        cluster_buckets: Dict[int, Counter] = {}
        for cid_v, gt_v in zip(sub_cids, gt):
            cluster_buckets.setdefault(cid_v, Counter())[gt_v] += 1
        correct_purity = sum(cnts.most_common(1)[0][1] for cnts in cluster_buckets.values())
        out["human_labelled_count"] = len(gt)
        out["cluster_purity"] = round(correct_purity / max(len(gt), 1), 4)
        out["exact_category_match_rate"] = round(
            sum(1 for g, p in zip(gt, pred_cats_sub) if g == p) / max(len(gt), 1), 4
        )
        out["ari"] = round(float(adjusted_rand_score(gt, pred_cats_sub)), 4)
        out["nmi"] = round(float(normalized_mutual_info_score(gt, pred_cats_sub)), 4)
    return out


def run_evaluation(
    test_csv: str,
    run_version: str,
    calibration_csv: Optional[str] = None,
    sarcasm_csv: Optional[str] = None,
    output_root: str = "reports/eval_runs",
    max_samples: int = 0,
    allow_legacy_benchmark: bool = False,
) -> Dict[str, Any]:
    df = pd.read_csv(test_csv)
    if "provenance_class" in df.columns and not allow_legacy_benchmark:
        bad = ~df["provenance_class"].astype(str).isin({"human_labelled_real"})
        if bad.any():
            raise ValueError(
                f"Test file '{test_csv}' contains {int(bad.sum())} non-human/synthetic rows. Use --allow-legacy-benchmark only for archived runs."
            )

    text_col = next((c for c in ("raw_text", "text", "original_text", "comment") if c in df.columns), None)
    lbl_col = next((c for c in ("sentiment_label", "sentiment", "expected_sentiment") if c in df.columns), None)
    if not text_col or not lbl_col:
        raise ValueError(f"Test dataset '{test_csv}' missing text or sentiment column.")

    df = df[df[lbl_col].astype(str).str.lower().isin(LABEL_MAP.keys())].copy().reset_index(drop=True)
    if max_samples > 0 and len(df) > max_samples:
        df = df.sample(max_samples, random_state=42).reset_index(drop=True)

    texts = df[text_col].astype(str).tolist()
    y_true = df[lbl_col].astype(str).str.lower().map(LABEL_MAP).to_numpy()

    db = DistilBertSentimentAnalyzer()
    tfidf = SentimentAnalyzer()
    clusterer = ComplaintClusterer()

    distilbert_res = None
    if db.is_loaded():
        y_pred_db, probs_db, logits_db = _extract_probs_and_preds(db, texts, batch_size=32, include_logits=True)
        distilbert_res = _score_classifier(f"DistilBertSentimentAnalyzer:{db.version}", y_true, y_pred_db, probs_db)

        # Optional post-hoc temperature scaling ONLY if a disjoint calibration CSV is provided
        if calibration_csv:
            cal_df = pd.read_csv(calibration_csv)
            c_txt = next((c for c in ("raw_text", "text", "original_text", "comment") if c in cal_df.columns), text_col)
            c_lbl = next((c for c in ("sentiment_label", "sentiment", "expected_sentiment") if c in cal_df.columns), lbl_col)
            cal_df = cal_df[cal_df[c_lbl].astype(str).str.lower().isin(LABEL_MAP.keys())].copy()
            _, _, cal_logits = _extract_probs_and_preds(db, cal_df[c_txt].astype(str).tolist(), batch_size=32, include_logits=True)
            cal_y = cal_df[c_lbl].astype(str).str.lower().map(LABEL_MAP).to_numpy()
            scaler = TemperatureScaler()
            temp = scaler.fit(cal_logits, cal_y, split_name=os.path.basename(calibration_csv))
            scaled_probs = softmax_logits(logits_db, temperature=temp)
            distilbert_res["temperature_scaled_calibration"] = {
                "fitted_on": calibration_csv,
                "temperature": temp,
                "after_scaling": compute_ece(scaled_probs, y_true, n_bins=10),
            }

    tfidf_res = None
    if tfidf.is_loaded():
        y_pred_tf, probs_tf, _ = _extract_probs_and_preds(tfidf, texts, batch_size=64, include_logits=False)
        tfidf_res = _score_classifier(f"SentimentAnalyzer:{tfidf.version}", y_true, y_pred_tf, probs_tf)

    # Sarcasm evaluation slice (dedicated sarcasm_csv OR tagged slice inside test_csv)
    sarcasm_res: Dict[str, Any] = {"evaluated": False}
    sarc_df = None
    if sarcasm_csv and os.path.exists(sarcasm_csv):
        sarc_df = pd.read_csv(sarcasm_csv)
    elif "is_sarcastic_or_ironic" in df.columns and df["is_sarcastic_or_ironic"].fillna(False).astype(bool).any():
        sarc_df = df[df["is_sarcastic_or_ironic"].fillna(False).astype(bool)].copy()

    if sarc_df is not None and not sarc_df.empty and db.is_loaded():
        st_col = next((c for c in ("raw_text", "text", "original_text", "comment") if c in sarc_df.columns), None)
        sl_col = next((c for c in ("sentiment_label", "sentiment", "expected_sentiment") if c in sarc_df.columns), None)
        if st_col and sl_col:
            sarc_df = sarc_df[sarc_df[sl_col].astype(str).str.lower().isin(LABEL_MAP.keys())]
            sy_true = sarc_df[sl_col].astype(str).str.lower().map(LABEL_MAP).to_numpy()
            sy_pred_db, _, _ = _extract_probs_and_preds(db, sarc_df[st_col].astype(str).tolist(), batch_size=32)
            sarcasm_res = {
                "evaluated": True,
                "source": sarcasm_csv or f"{test_csv}#is_sarcastic_or_ironic",
                "count": int(len(sarc_df)),
                "distilbert_accuracy": round(float(accuracy_score(sy_true, sy_pred_db)), 4),
            }
            if tfidf.is_loaded():
                sy_pred_tf, _, _ = _extract_probs_and_preds(tfidf, sarc_df[st_col].astype(str).tolist(), batch_size=64)
                sarcasm_res["tfidf_accuracy"] = round(float(accuracy_score(sy_true, sy_pred_tf)), 4)

    # Clustering quality on ground-truth negative subset
    df_neg = df[df[lbl_col].astype(str).str.lower() == "negative"].copy()
    clustering_res = _evaluate_clustering(df_neg, text_col, clusterer)

    run_dir = os.path.join(output_root, run_version)
    os.makedirs(run_dir, exist_ok=True)
    report = {
        "run_version": run_version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_csv": test_csv,
        "calibration_csv": calibration_csv,
        "sarcasm_csv": sarcasm_csv,
        "evaluated_samples": len(df),
        "distilbert": distilbert_res,
        "tfidf_baseline": tfidf_res,
        "sarcasm": sarcasm_res,
        "clustering": clustering_res,
    }
    json_path = os.path.join(run_dir, "comparison_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Render concise markdown summary
    md_lines = [
        f"# Model Evaluation Run: `{run_version}`",
        "",
        f"- **Test dataset:** `{test_csv}` (`{len(df)}` samples)",
        f"- **Calibration dataset:** `{calibration_csv or 'None (uncalibrated)'}`",
        "",
        "| Model | Accuracy | Macro F1 | Weighted F1 | ECE | Brier |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m_res in (distilbert_res, tfidf_res):
        if m_res:
            md_lines.append(
                f"| `{m_res['model']}` | {m_res['accuracy']:.4f} | {m_res['macro_f1']:.4f} | {m_res['weighted_f1']:.4f} | "
                f"{m_res['calibration']['ece']:.4f} | {m_res['calibration']['brier_score']:.4f} |"
            )
    if sarcasm_res.get("evaluated"):
        md_lines.extend(["", f"- **Sarcasm/Adversarial Accuracy (n={sarcasm_res['count']}):** DistilBERT `{sarcasm_res['distilbert_accuracy']:.4f}` vs TF-IDF `{sarcasm_res.get('tfidf_accuracy', 'N/A')}`"])
    if clustering_res.get("evaluated"):
        md_lines.append(
            f"- **Clustering (`{clustering_res.get('method')}` on {clustering_res['negative_count']} negative samples):** "
            f"uncertain={clustering_res['uncertain_rate']:.2%}, purity={clustering_res.get('cluster_purity', 'N/A (no human category labels)')}"
        )
    md_path = os.path.join(run_dir, "comparison_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # Update version index
    index_path = os.path.join(output_root, "index.json")
    index = []
    if os.path.exists(index_path):
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                index = json.load(f)
        except Exception:
            index = []
    index = [item for item in index if item.get("run_version") != run_version]
    index.append({"run_version": run_version, "timestamp_utc": report["timestamp_utc"], "test_csv": test_csv, "report_json": json_path})
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Versioned comparison harness for sentiment, calibration, sarcasm, and clustering.")
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--run-version", required=True)
    parser.add_argument("--calibration-csv", default=None)
    parser.add_argument("--sarcasm-csv", default=None)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--allow-legacy-benchmark", action="store_true")
    args = parser.parse_args()

    rep = run_evaluation(
        test_csv=args.test_csv,
        run_version=args.run_version,
        calibration_csv=args.calibration_csv,
        sarcasm_csv=args.sarcasm_csv,
        max_samples=args.max_samples,
        allow_legacy_benchmark=args.allow_legacy_benchmark,
    )
    print(json.dumps({"run_version": rep["run_version"], "distilbert": rep["distilbert"], "tfidf_baseline": rep["tfidf_baseline"], "sarcasm": rep["sarcasm"], "clustering": rep["clustering"]}, indent=2))


if __name__ == "__main__":
    main()
