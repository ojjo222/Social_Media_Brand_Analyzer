import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

sys.path.insert(0, os.getcwd())
from src.clustering.embeddings import embedding_generator


def build_reference(
    input_csv: str = "data/benchmark/distilbert_v2/train.csv",
    output_npz: str = "models/ood/domain_reference.npz",
    metadata_json: str = "models/ood/domain_reference_metadata.json",
    n_prototypes: int = 48,
    max_per_stratum: int = 350,
    random_state: int = 42,
) -> dict:
    """Build L2-normalized in-domain embedding prototypes strictly from non-test training text."""
    if "test.csv" in input_csv.replace("\\", "/").lower() or "validation.csv" in input_csv.replace("\\", "/").lower():
        raise ValueError("Refusing to build OOD domain reference from validation or test splits.")

    df = pd.read_csv(input_csv)
    text_col = next((c for c in ("text", "raw_text", "comment", "original_text") if c in df.columns), None)
    if not text_col:
        raise ValueError(f"No text column found in {input_csv}")

    group_cols = [c for c in ("source", "sentiment", "sentiment_label") if c in df.columns]
    if group_cols:
        sample = (
            df.groupby(group_cols, group_keys=False)
            .apply(lambda g: g.sample(min(len(g), max_per_stratum), random_state=random_state))
            .reset_index(drop=True)
        )
    else:
        sample = df.sample(min(len(df), 4000), random_state=random_state).reset_index(drop=True)

    texts = sample[text_col].dropna().astype(str).tolist()
    embs = embedding_generator.encode(texts)

    km = MiniBatchKMeans(n_clusters=n_prototypes, random_state=random_state, batch_size=512, n_init=5)
    km.fit(embs)
    protos = km.cluster_centers_
    protos = protos / np.maximum(np.linalg.norm(protos, axis=1, keepdims=True), 1e-12)
    global_centroid = embs.mean(axis=0)
    global_centroid = global_centroid / np.maximum(np.linalg.norm(global_centroid), 1e-12)

    train_proto_sims = np.max(embs @ protos.T, axis=1)
    os.makedirs(os.path.dirname(output_npz) or ".", exist_ok=True)
    np.savez(
        output_npz,
        prototypes=protos.astype(np.float32),
        global_centroid=global_centroid.astype(np.float32),
        train_q01=np.array([np.quantile(train_proto_sims, 0.01)], dtype=np.float32),
        train_q05=np.array([np.quantile(train_proto_sims, 0.05)], dtype=np.float32),
        train_q50=np.array([np.quantile(train_proto_sims, 0.50)], dtype=np.float32),
    )

    meta = {
        "source_split": input_csv.replace("\\", "/"),
        "split_leakage_note": "Strictly built from non-test training data only.",
        "sample_size": len(texts),
        "n_prototypes": n_prototypes,
        "embedding_model": embedding_generator.model_name,
        "train_max_proto_sim_quantiles": {
            "q01": round(float(np.quantile(train_proto_sims, 0.01)), 4),
            "q05": round(float(np.quantile(train_proto_sims, 0.05)), 4),
            "q10": round(float(np.quantile(train_proto_sims, 0.10)), 4),
            "q50": round(float(np.quantile(train_proto_sims, 0.50)), 4),
        },
    }
    with open(metadata_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reproducible in-domain embedding reference for OOD detection.")
    parser.add_argument("--input-csv", default="data/benchmark/distilbert_v2/train.csv")
    parser.add_argument("--output-npz", default="models/ood/domain_reference.npz")
    parser.add_argument("--metadata-json", default="models/ood/domain_reference_metadata.json")
    parser.add_argument("--n-prototypes", type=int, default=48)
    args = parser.parse_args()
    meta = build_reference(
        input_csv=args.input_csv,
        output_npz=args.output_npz,
        metadata_json=args.metadata_json,
        n_prototypes=args.n_prototypes,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
