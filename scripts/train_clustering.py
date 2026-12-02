import os
import sys
import json
import argparse
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.clustering.clusterer import ComplaintClusterer, _clean_for_embedding
from src.clustering.embeddings import embedding_generator
from src.preprocessing.cleaner import clean_text_for_clustering


def select_best_model(candidates: list) -> dict:
    """
    Select k using multiple clustering metrics (Silhouette, Davies-Bouldin,
    Calinski-Harabasz, cluster balance, and theme diversity) rather than
    maximizing Silhouette alone.
    """
    sils = np.array([c["silhouette"] for c in candidates], dtype=float)
    dbs = np.array([c["davies_bouldin"] for c in candidates], dtype=float)
    chs = np.array([c["calinski_harabasz"] for c in candidates], dtype=float)
    themes = np.array([c["unique_themes"] for c in candidates], dtype=float)
    max_ratios = np.array([c["max_cluster_share"] for c in candidates], dtype=float)

    def _norm(arr: np.ndarray, invert: bool = False) -> np.ndarray:
        rng = arr.max() - arr.min()
        scaled = (arr - arr.min()) / rng if rng > 1e-12 else np.ones_like(arr) * 0.5
        return 1.0 - scaled if invert else scaled

    composite = (
        0.30 * _norm(sils)
        + 0.25 * _norm(dbs, invert=True)
        + 0.20 * _norm(chs)
        + 0.15 * _norm(themes)
        + 0.10 * _norm(max_ratios, invert=True)
    )
    for idx, c in enumerate(candidates):
        c["composite_score"] = round(float(composite[idx]), 4)

    return max(candidates, key=lambda c: c["composite_score"])


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate complaint clustering model.")
    parser.add_argument("--data", default="data/synthetic/comments.csv", help="Input CSV path")
    parser.add_argument(
        "--method",
        choices=["tfidf", "embeddings", "dbscan"],
        default="embeddings",
        help="Clustering representation (default: embeddings)",
    )
    parser.add_argument("--n-clusters", type=int, default=None, help="Optional fixed k (skip sweep)")
    parser.add_argument("--eps", type=float, default=0.4, help="DBSCAN cosine eps")
    parser.add_argument("--min-samples", type=int, default=5, help="DBSCAN min_samples")
    parser.add_argument("--model-dir", default="models/clustering", help="Output directory")
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"Dataset {args.data} not found.")
        return

    df = pd.read_csv(args.data)
    text_col = "text" if "text" in df.columns else ("comment" if "comment" in df.columns else None)
    if "sentiment" not in df.columns or text_col is None:
        print("Missing required columns ('sentiment' and 'text'/'comment') in dataset.")
        return

    # Strictly filter to negative comments only
    neg_df = df[df["sentiment"].astype(str).str.lower() == "negative"].dropna(subset=[text_col]).copy()
    if neg_df.empty:
        print("No negative comments found.")
        return

    raw_texts = neg_df[text_col].astype(str).tolist()
    true_cats = (
        neg_df["complaint_category"].fillna("unknown").astype(str).tolist()
        if "complaint_category" in neg_df.columns
        else None
    )
    print(f"Loaded {len(raw_texts)} negative-only comments for '{args.method}' clustering.")

    if args.method in ["embeddings", "dbscan"]:
        cleaned_emb = [_clean_for_embedding(t) or "empty" for t in raw_texts]
        X_eval = np.asarray(embedding_generator.encode(cleaned_emb), dtype=np.float32)
    else:
        X_eval = None

    if args.method == "dbscan":
        clusterer = ComplaintClusterer(model_dir="__unloaded__")
        clusterer.train_dbscan(raw_texts, eps=args.eps, min_samples=args.min_samples)
        labels = clusterer.kmeans.labels_
        mask = labels != -1
        unique_non_noise = set(labels.tolist()) - {-1}
        noise_ratio = float((labels == -1).sum() / len(labels))
        sil = float(silhouette_score(X_eval[mask], labels[mask])) if len(unique_non_noise) > 1 else None
        db = float(davies_bouldin_score(X_eval[mask], labels[mask])) if len(unique_non_noise) > 1 else None
        ch = float(calinski_harabasz_score(X_eval[mask], labels[mask])) if len(unique_non_noise) > 1 else None
        ari = (
            float(adjusted_rand_score([true_cats[i] for i, m in enumerate(mask) if m], labels[mask]))
            if (true_cats is not None and len(unique_non_noise) > 1)
            else None
        )
        nmi = (
            float(normalized_mutual_info_score([true_cats[i] for i, m in enumerate(mask) if m], labels[mask]))
            if (true_cats is not None and len(unique_non_noise) > 1)
            else None
        )
        dist = Counter(labels.tolist())
        os.makedirs(args.model_dir, exist_ok=True)
        metrics = {
            "demo_only": True,
            "method": clusterer.method,
            "negative_comments_count": len(raw_texts),
            "n_clusters": len(unique_non_noise),
            "noise_ratio": round(noise_ratio, 4),
            "silhouette_score": round(sil, 4) if sil is not None else None,
            "davies_bouldin_score": round(db, 4) if db is not None else None,
            "calinski_harabasz_score": round(ch, 2) if ch is not None else None,
            "ari": round(ari, 4) if ari is not None else None,
            "nmi": round(nmi, 4) if nmi is not None else None,
            "cluster_distribution": {str(k): v for k, v in sorted(dist.items())},
            "cluster_labels": clusterer.cluster_labels,
            "cluster_themes": clusterer.cluster_themes,
        }
        with open(os.path.join(args.model_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4)
        clusterer.save(args.model_dir)
        print(
            f"DBSCAN saved to {args.model_dir}: clusters={len(unique_non_noise)}, "
            f"noise_ratio={noise_ratio:.4f}, silhouette={metrics['silhouette_score']}, "
            f"ARI={metrics['ari']}, NMI={metrics['nmi']}"
        )
        return

    k_range = [args.n_clusters] if args.n_clusters else range(3, 11)
    candidates = []
    for k in k_range:
        clusterer = ComplaintClusterer(model_dir="__unloaded__")
        if args.method == "embeddings":
            clusterer.train_embeddings(raw_texts, n_clusters=k)
            X_dense = X_eval
        else:
            clusterer.train(raw_texts, n_clusters=k)
            processed = [clean_text_for_clustering(t) for t in raw_texts]
            X_dense = clusterer.vectorizer.transform(processed).toarray()

        labels = clusterer.kmeans.labels_
        sil = float(silhouette_score(X_dense, labels))
        db = float(davies_bouldin_score(X_dense, labels))
        ch = float(calinski_harabasz_score(X_dense, labels))
        counts = Counter(labels.tolist())
        max_share = max(counts.values()) / len(labels)
        unique_themes = len(set(clusterer.cluster_themes.values()))

        rec = {
            "k": k,
            "silhouette": round(sil, 4),
            "davies_bouldin": round(db, 4),
            "calinski_harabasz": round(ch, 2),
            "unique_themes": unique_themes,
            "max_cluster_share": round(max_share, 4),
            "clusterer": clusterer,
        }
        if true_cats is not None:
            rec["ari"] = round(float(adjusted_rand_score(true_cats, labels)), 4)
            rec["nmi"] = round(float(normalized_mutual_info_score(true_cats, labels)), 4)
        candidates.append(rec)
        extra = f" | ARI={rec['ari']:.4f} | NMI={rec['nmi']:.4f}" if true_cats is not None else ""
        print(
            f"k={k:2d} | silhouette={sil:.4f} | DB={db:.4f} | CH={ch:.2f}"
            f" | themes={unique_themes} | max_share={max_share:.2f}{extra}"
        )

    best = select_best_model(candidates)
    best_k = best["k"]
    best_clusterer = best["clusterer"]
    print(
        f"\nSelected k={best_k} (composite={best['composite_score']:.4f}, "
        f"silhouette={best['silhouette']:.4f}, DB={best['davies_bouldin']:.4f}, "
        f"CH={best['calinski_harabasz']:.2f})"
    )

    labels = best_clusterer.kmeans.labels_
    dist = Counter(labels.tolist())
    neg_df["assigned_cluster"] = labels

    print("\nCluster Distribution, Themes & Representative Comments:")
    representative_examples = {}
    for cluster_id in sorted(dist.keys()):
        count = dist[cluster_id]
        cid_str = str(cluster_id)
        label = best_clusterer.cluster_labels.get(cid_str, cid_str)
        theme = best_clusterer.cluster_themes.get(cid_str, "Unknown")
        sub = neg_df[neg_df["assigned_cluster"] == cluster_id]
        samples = sub[text_col].head(3).tolist()
        representative_examples[cid_str] = samples
        print(f"\nCluster {cluster_id} [{theme}] (Keywords: {label}): {count} samples")
        for s in samples:
            print(f"  - {s}")

    metrics = {
        "demo_only": True,
        "method": best_clusterer.method,
        "negative_comments_count": len(raw_texts),
        "optimal_k": best_k,
        "silhouette_score": best["silhouette"],
        "davies_bouldin_score": best["davies_bouldin"],
        "calinski_harabasz_score": best["calinski_harabasz"],
        "ari": best.get("ari"),
        "nmi": best.get("nmi"),
        "composite_score": best["composite_score"],
        "k_sweep": [
            {k_name: v for k_name, v in c.items() if k_name != "clusterer"}
            for c in candidates
        ],
        "cluster_distribution": {str(k): v for k, v in sorted(dist.items())},
        "cluster_labels": best_clusterer.cluster_labels,
        "cluster_themes": best_clusterer.cluster_themes,
        "representative_examples": representative_examples,
    }

    os.makedirs(args.model_dir, exist_ok=True)
    with open(os.path.join(args.model_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    best_clusterer.save(args.model_dir)
    print(f"\nModel and metrics successfully saved to {args.model_dir}")


if __name__ == "__main__":
    main()
