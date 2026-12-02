import os
import sys
import argparse
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.clustering.clusterer import ComplaintClusterer


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "text" in df.columns and "comment" not in df.columns:
        df = df.rename(columns={"text": "comment"})
    return df


def export_clustered(csv_path: str, out_path: str, method: str = "tfidf", **kwargs):
    df = load_data(csv_path)
    if "sentiment" not in df.columns or "comment" not in df.columns:
        raise ValueError("Input CSV must contain 'sentiment' and 'comment'/'text' columns.")

    # Strictly filter to negative comments only before complaint clustering
    neg_df = df[df["sentiment"].astype(str).str.lower() == "negative"].dropna(subset=["comment"]).copy()
    if neg_df.empty:
        raise ValueError("No negative comments found to cluster.")

    texts = neg_df["comment"].astype(str).tolist()
    clusterer = ComplaintClusterer(model_dir="__unloaded__")
    if method == "tfidf":
        n_clusters = kwargs.get("n_clusters", 6)
        clusterer.train(texts, n_clusters=n_clusters)
    elif method == "kmeans":
        n_clusters = kwargs.get("n_clusters", 6)
        clusterer.train_embeddings(texts, n_clusters=n_clusters)
    elif method == "dbscan":
        eps = kwargs.get("eps", 0.4)
        min_samples = kwargs.get("min_samples", 5)
        clusterer.train_dbscan(texts, eps=eps, min_samples=min_samples)
    else:
        raise ValueError(f"Unsupported method: {method}")

    predictions = clusterer.predict_batch(texts)
    pred_df = pd.DataFrame(predictions)
    if "complaint_category" in neg_df.columns:
        neg_df = neg_df.drop(columns=["complaint_category"])
    result_df = pd.concat([neg_df.reset_index(drop=True), pred_df], axis=1)
    result_df["original_text"] = result_df["comment"]
    result_df["complaint_cluster"] = result_df["cluster_id"]

    preferred_cols = [
        col for col in [
            "id", "platform", "brand", "comment", "original_text",
            "sentiment", "complaint_cluster", "complaint_category", "cluster_label",
        ]
        if col in result_df.columns
    ]
    result_df = result_df[preferred_cols]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    result_df.to_csv(out_path, index=False)
    print(f"Exported {len(result_df)} negative complaint rows to {out_path}")
    print(f"Columns: {result_df.columns.tolist()}")
    return result_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cluster negative comments and export CSV.")
    parser.add_argument("--input", default=os.path.join("data", "synthetic", "comments.csv"))
    parser.add_argument("--output", default=os.path.join("data", "processed", "clustered_comments.csv"))
    parser.add_argument("--method", choices=["tfidf", "kmeans", "dbscan"], default="tfidf")
    parser.add_argument("--n-clusters", type=int, default=6)
    args = parser.parse_args()
    export_clustered(args.input, args.output, method=args.method, n_clusters=args.n_clusters)
