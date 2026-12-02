import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())
from src.data.splitter import build_independent_splits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build duplicate-family-grouped dev/cal/test splits strictly from verified real human annotations."
    )
    parser.add_argument("--annotations", type=str, default="data/annotations/annotations_log.csv")
    parser.add_argument("--output-dir", type=str, default="data/datasets/v1")
    parser.add_argument("--version", type=str, default="v1")
    parser.add_argument("--similarity-threshold", type=float, default=0.85)
    parser.add_argument("--holdout-brands", type=str, default="", help="Comma-separated brands to isolate strictly into independent_test.")
    parser.add_argument("--include-pending", action="store_true", help="Include non-adjudicated rows (not recommended for benchmark splits).")
    args = parser.parse_args()

    if not os.path.exists(args.annotations):
        raise FileNotFoundError(
            f"Annotations file not found at '{args.annotations}'. Annotate real comments first using src/dashboard/annotate.py."
        )

    df = pd.read_csv(args.annotations)
    holdouts = [b.strip() for b in args.holdout_brands.split(",") if b.strip()]
    manifest = build_independent_splits(
        annotations_df=df,
        output_dir=args.output_dir,
        dataset_version=args.version,
        source_annotations_file=args.annotations,
        similarity_threshold=args.similarity_threshold,
        holdout_brands=holdouts,
        require_adjudicated=not args.include_pending,
    )
    print(json.dumps(manifest.model_dump(), indent=2))


if __name__ == "__main__":
    main()
