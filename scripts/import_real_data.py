import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())
from src.data.collector import export_collected_records, ingest_real_dataframe
from src.data.splitter import assign_duplicate_families


def main() -> None:
    parser = argparse.ArgumentParser(description="Import and normalize real-world unlabelled feedback for human annotation.")
    parser.add_argument(
        "--input",
        type=str,
        default="data/processed/inference_150k/raw_comments_150k.csv",
        help="Input CSV/JSONL path containing public real-world comments.",
    )
    parser.add_argument("--output-csv", type=str, default="data/annotations/annotation_queue.csv")
    parser.add_argument("--manifest", type=str, default="data/annotations/collection_manifest.json")
    parser.add_argument("--source-name", type=str, default=None)
    parser.add_argument("--source-license", type=str, default="Open Research / Permitted Public Corpus")
    parser.add_argument("--platform", type=str, default=None)
    parser.add_argument("--brand", type=str, default="unknown")
    parser.add_argument("--sample-per-source", type=int, default=400, help="If >0 and source column exists, cap stratified rows per source.")
    parser.add_argument("--group-duplicates", action="store_true", help="Assign duplicate_family_id after ingestion.")
    args = parser.parse_args()

    if args.input.lower().endswith(".jsonl"):
        df = pd.read_json(args.input, lines=True)
    else:
        df = pd.read_csv(args.input)

    if args.sample_per_source > 0 and "source" in df.columns:
        # Exclude legacy twitter_project_batches if importing from inference_150k
        eligible = df[~df["source"].astype(str).eq("twitter_project_batches")]
        df = (
            eligible.groupby("source", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), args.sample_per_source), random_state=42))
            .reset_index(drop=True)
        )

    records, stats = ingest_real_dataframe(
        df,
        default_source_name=args.source_name,
        default_source_license=args.source_license,
        default_platform=args.platform,
        default_brand=args.brand,
    )

    if args.group_duplicates and records:
        fams = assign_duplicate_families([r.raw_text for r in records])
        for rec, fid in zip(records, fams):
            rec.duplicate_family_id = fid

    export_collected_records(records, csv_path=args.output_csv, manifest_path=args.manifest, stats=stats)
    print(json.dumps({"output_csv": args.output_csv, "manifest": args.manifest, "stats": stats}, indent=2))


if __name__ == "__main__":
    main()
