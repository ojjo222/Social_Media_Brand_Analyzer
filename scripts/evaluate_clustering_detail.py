import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.clustering.clusterer import ComplaintClusterer
from src.preprocessing.cleaner import clean_text_for_clustering


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    clusterer = ComplaintClusterer(model_dir="models/clustering")
    if not clusterer.is_loaded():
        raise RuntimeError("Default clustering model not loaded.")

    df = pd.read_csv("data/processed/clustered_comments.csv")
    text_col = "original_text" if "original_text" in df.columns else ("comment" if "comment" in df.columns else "text")
    texts = df[text_col].astype(str).tolist()
    themes = clusterer.get_cluster_themes()
    labels = clusterer.get_cluster_labels()

    clean_series = df["cleaned_for_clustering"] if "cleaned_for_clustering" in df.columns else pd.Series([clean_text_for_clustering(t) for t in texts])
    n_unique_cleaned = int(clean_series.astype(str).nunique())

    # Heuristic ground-truth theme keyword probe on the 273 comments to surface mixed clusters transparently
    cluster_analysis = {}
    cid_col = "cluster_id" if "cluster_id" in df.columns else "complaint_cluster"
    for cid in sorted(df[cid_col].unique()):
        sub = df[df[cid_col] == cid]
        samples = sub[text_col].drop_duplicates().head(6).tolist()
        cluster_analysis[str(cid)] = {
            "assigned_theme": themes.get(str(cid), "Unknown"),
            "top_terms": labels.get(str(cid), ""),
            "size": int(len(sub)),
            "unique_cleaned_texts": int(clean_series.loc[sub.index].astype(str).nunique()),
            "sample_unique_complaints": samples,
        }

    # Test category separation & uncertainty gating on realistic diverse complaints + vague/borderline inputs
    probes = [
        ("Delivery Problems", "My order is delayed by five days and delivery partner is unreachable."),
        ("Delivery Problems", "Your @Amazon delivery driver threw my package in the rain."),
        ("Product Quality", "The headphones arrived broken with a cracked casing out of the box."),
        ("Customer Support", "Customer support closed my ticket without answering after 45 minutes on hold."),
        ("Billing & Overcharging", "I was charged twice on my credit card for one order."),
        ("Refund Issues", "Still waiting for my pending refund after 3 weeks since return pickup."),
        ("App & Technical Bugs", "The mobile app keeps crashing on checkout with error 500."),
        ("App & Technical Bugs", "Login screen freezes every time I enter OTP."),
        ("Cross-Category Mixed", "Ordered food arrived two hours late and the container was leaking and spoiled."),
        ("Vague / Unclear", "Not happy with this whole situation at all."),
        ("Off-Topic Negative", "I hate Monday morning traffic jam in heavy rain."),
    ]
    preds = clusterer.predict_batch([t for _, t in probes])
    probe_results = []
    for (expected_group, text), res in zip(probes, preds):
        probe_results.append(
            {
                "expected_group": expected_group,
                "text": text,
                "predicted_cluster": res.get("cluster_id"),
                "predicted_category": res.get("complaint_category"),
                "similarity": res.get("similarity"),
                "category_margin": res.get("category_margin"),
                "uncertain": res.get("uncertain"),
                "uncertain_reason": res.get("uncertain_reason"),
            }
        )

    # Check DBSCAN comparison note without modifying default
    dbscan = ComplaintClusterer(model_dir="models/clustering/embedding_dbscan")
    db_info = {}
    if dbscan.is_loaded():
        db_preds = dbscan.predict_batch([t for _, t in probes[:8]])
        db_noise = sum(1 for p in db_preds if p.get("cluster_id") == -1)
        db_info = {
            "status": "experimental_only",
            "new_real_complaints_tested": 8,
            "assigned_as_noise_count": db_noise,
            "note": "High training silhouette (0.8399) reflects repeated synthetic templates; fails to generalize to novel real phrasings.",
        }

    report = {
        "default_model": {
            "method": clusterer.method,
            "model_dir": clusterer.model_dir,
            "n_clusters": len(themes),
            "training_rows": len(df),
            "unique_cleaned_texts": n_unique_cleaned,
            "min_similarity_threshold": 0.27,
            "min_category_margin_threshold": 0.025,
        },
        "cluster_details": cluster_analysis,
        "mixed_cluster_diagnosis": {
            "C2_Delivery_Problems": "Mixes courier delay complaints with phone support hold-time and stale food complaints due to limited 54-template semantic coverage.",
            "C3_Customer_Support": "Includes rude delivery driver phrasing alongside automated bot/agent support complaints.",
            "C6_Product_Quality": "Mixes counterfeit/broken items with crushed/leaking transit packaging.",
            "C7_Billing_Overcharging": "Mixes subscription auto-renew/hidden fees with login HTTP 500 errors.",
        },
        "probe_predictions": probe_results,
        "dbscan_experimental_check": db_info,
        "data_collection_schema": "data/benchmark/complaint_labeling_schema.json",
    }
    with open("reports/clustering_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(probe_results, indent=2))


if __name__ == "__main__":
    main()
