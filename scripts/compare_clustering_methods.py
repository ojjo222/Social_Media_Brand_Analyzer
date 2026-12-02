import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.clustering.clusterer import ComplaintClusterer, _clean_for_embedding
from src.clustering.embeddings import embedding_generator
from src.preprocessing.cleaner import clean_text_for_clustering


def load_data(path):
    df = pd.read_csv(path)
    text_col = "comment" if "comment" in df.columns else "text"
    neg_df = df[df["sentiment"].astype(str).str.lower() == "negative"].dropna(subset=[text_col]).copy()
    texts = neg_df[text_col].astype(str).tolist()
    true_cats = (
        neg_df["complaint_category"].fillna("unknown").astype(str).tolist()
        if "complaint_category" in neg_df.columns
        else None
    )
    return texts, true_cats


def _compute_metrics(X_dense: np.ndarray, labels: np.ndarray, true_cats) -> dict:
    unique = set(labels.tolist()) - {-1}
    if len(unique) <= 1:
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None, "ari": None, "nmi": None}
    mask = labels != -1
    Xm = X_dense[mask]
    lm = labels[mask]
    res = {
        "silhouette": round(float(silhouette_score(Xm, lm)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(Xm, lm)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(Xm, lm)), 2),
    }
    if true_cats is not None:
        tc_masked = [true_cats[i] for i, m in enumerate(mask) if m]
        res["ari"] = round(float(adjusted_rand_score(tc_masked, lm)), 4)
        res["nmi"] = round(float(normalized_mutual_info_score(tc_masked, lm)), 4)
    return res


def eval_tfidf_kmeans(texts, true_cats=None, n_clusters=6):
    clusterer = ComplaintClusterer(model_dir="__unloaded__")
    clusterer.train(texts, n_clusters=n_clusters)
    X_dense = clusterer.vectorizer.transform([clean_text_for_clustering(t) for t in texts]).toarray()
    metrics = _compute_metrics(X_dense, clusterer.kmeans.labels_, true_cats)
    return {"method": "tfidf_kmeans", "n_clusters": n_clusters, "noise_ratio": 0.0, **metrics}


def eval_kmeans(texts, true_cats=None, n_clusters=6):
    clusterer = ComplaintClusterer(model_dir="__unloaded__")
    clusterer.train_embeddings(texts, n_clusters=n_clusters)
    emb = np.asarray(embedding_generator.encode([_clean_for_embedding(t) or "empty" for t in texts]))
    metrics = _compute_metrics(emb, clusterer.kmeans.labels_, true_cats)
    return {"method": "embedding_kmeans", "n_clusters": n_clusters, "noise_ratio": 0.0, **metrics}


def eval_dbscan(texts, true_cats=None, eps=0.4, min_samples=5):
    clusterer = ComplaintClusterer(model_dir="__unloaded__")
    clusterer.train_dbscan(texts, eps=eps, min_samples=min_samples)
    labels = clusterer.kmeans.labels_
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_ratio = round(float(list(labels).count(-1) / len(labels)), 4)
    emb = np.asarray(embedding_generator.encode([_clean_for_embedding(t) or "empty" for t in texts]))
    metrics = _compute_metrics(emb, labels, true_cats)
    return {"method": "embedding_dbscan", "n_clusters": n_clusters, "noise_ratio": noise_ratio, **metrics}


def compare(data_path, out_path):
    texts, true_cats = load_data(data_path)
    results = [
        eval_tfidf_kmeans(texts, true_cats=true_cats, n_clusters=6),
        eval_kmeans(texts, true_cats=true_cats, n_clusters=6),
        eval_dbscan(texts, true_cats=true_cats, eps=0.4, min_samples=5),
    ]
    summary = {r["method"]: {k: v for k, v in r.items() if k != "method"} for r in results}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    return summary


if __name__ == "__main__":
    data_file = os.path.join("data", "synthetic", "comments.csv")
    out_file = os.path.join("reports", "clustering_comparison.json")
    print(json.dumps(compare(data_file, out_file), indent=2))
