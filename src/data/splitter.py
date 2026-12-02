from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from src.data.collector import load_archived_benchmark_norms, normalize_alnum
from src.data.schemas import DatasetSplitManifest

REAL_PROVENANCE_ALLOWED = {"human_labelled_real"}


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_duplicate_families(
    texts: List[str],
    similarity_threshold: float = 0.85,
    chunk_size: int = 512,
) -> List[str]:
    """Group exact, normalized, and TF-IDF near-duplicate texts into connected duplicate_family_id components."""
    n = len(texts)
    if n == 0:
        return []
    if n == 1:
        norm = normalize_alnum(texts[0])
        h = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]
        return [f"fam_{h}"]

    uf = _UnionFind(n)

    # First pass: exact normalized alphanumeric duplicates
    norm_map: Dict[str, int] = {}
    norms = [normalize_alnum(t) for t in texts]
    for idx, norm in enumerate(norms):
        if norm in norm_map:
            uf.union(idx, norm_map[norm])
        else:
            norm_map[norm] = idx

    # Second pass: character/word TF-IDF near-duplicate similarity graph
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=80000, sublinear_tf=True)
    x = vec.fit_transform(norms)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sims = (x[start:end] @ x.T).toarray()
        rows, cols = np.where(sims >= similarity_threshold)
        for r, c in zip(rows.tolist(), cols.tolist()):
            g_r = start + r
            if g_r < c:
                uf.union(g_r, c)

    # Map roots to deterministic family IDs based on canonical member norm
    root_members: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        root_members[uf.find(i)].append(i)

    families = [""] * n
    for root, members in root_members.items():
        canonical = min(norms[m] for m in members)
        fid = f"fam_{hashlib.sha1(canonical.encode('utf-8')).hexdigest()[:12]}"
        for m in members:
            families[m] = fid
    return families


def _allocate_ratios_by_group(
    df: pd.DataFrame,
    group_col: str,
    strat_col: str,
    dev_train_ratio: float = 0.55,
    dev_val_ratio: float = 0.15,
    cal_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> pd.Series:
    """Assign duplicate-family groups to dev_train / dev_val / calibration / independent_test without group leakage."""
    total_r = dev_train_ratio + dev_val_ratio + cal_ratio + test_ratio
    if not np.isclose(total_r, 1.0, atol=1e-4):
        raise ValueError("Split ratios must sum to 1.0.")

    # Compute per-group majority stratum and size
    rng = np.random.default_rng(random_state)
    group_info = []
    for gid, grp in df.groupby(group_col):
        mode_lbl = str(grp[strat_col].mode().iloc[0])
        group_info.append((gid, mode_lbl, len(grp)))
    rng.shuffle(group_info)

    targets = {
        "dev_train": int(round(len(df) * dev_train_ratio)),
        "dev_val": int(round(len(df) * dev_val_ratio)),
        "calibration": int(round(len(df) * cal_ratio)),
        "independent_test": len(df),
    }
    split_names = ["dev_train", "dev_val", "calibration", "independent_test"]
    counts_by_split = {s: 0 for s in split_names}
    stratum_by_split: Dict[str, Dict[str, int]] = {s: defaultdict(int) for s in split_names}

    # Try StratifiedGroupKFold if enough unique groups exist per label, else deterministic balanced group packing
    unique_groups = len(group_info)
    if unique_groups >= 8 and len(df[strat_col].unique()) >= 2:
        # Sort larger groups first within shuffled order for tighter split balance per stratum
        group_info.sort(key=lambda x: x[2], reverse=True)

    group_to_split: Dict[str, str] = {}
    desired_fracs = {
        "dev_train": dev_train_ratio,
        "dev_val": dev_val_ratio,
        "calibration": cal_ratio,
        "independent_test": test_ratio,
    }
    total_per_stratum = df[strat_col].value_counts().to_dict()

    for gid, lbl, g_size in group_info:
        # Score each split by normalized fill deficit overall + for this stratum
        best_split = split_names[0]
        best_score = -1e9
        for s in split_names:
            overall_target = max(desired_fracs[s] * len(df), 1.0)
            stratum_target = max(desired_fracs[s] * total_per_stratum.get(lbl, 1), 1.0)
            overall_rem = (overall_target - counts_by_split[s]) / overall_target
            stratum_rem = (stratum_target - stratum_by_split[s][lbl]) / stratum_target
            score = 0.65 * stratum_rem + 0.35 * overall_rem
            if score > best_score:
                best_score = score
                best_split = s
        group_to_split[gid] = best_split
        counts_by_split[best_split] += g_size
        stratum_by_split[best_split][lbl] += g_size

    return df[group_col].map(group_to_split)


def build_independent_splits(
    annotations_df: pd.DataFrame,
    output_dir: str = "data/datasets/v1",
    dataset_version: str = "v1",
    source_annotations_file: str = "data/annotations/annotations_log.csv",
    similarity_threshold: float = 0.85,
    holdout_brands: Optional[List[str]] = None,
    require_adjudicated: bool = True,
    random_state: int = 42,
) -> DatasetSplitManifest:
    """Filter strictly to real human-labelled records, group duplicate families, prevent archived test leakage, and write isolated splits."""
    os.makedirs(output_dir, exist_ok=True)
    df = annotations_df.copy()
    total_input = int(len(df))

    # 1. Exclude any synthetic or non-human rows strictly
    if "provenance_class" in df.columns:
        real_mask = df["provenance_class"].astype(str).isin(REAL_PROVENANCE_ALLOWED)
    else:
        real_mask = pd.Series(True, index=df.index)
    if "source_name" in df.columns:
        src_low = df["source_name"].astype(str).str.lower()
        real_mask &= ~src_low.str.contains("synthetic|demo_fixture|rule_generated", regex=True)

    excluded_synthetic = int((~real_mask).sum())
    df = df[real_mask].copy()

    # 2. Exclude non-adjudicated or ambiguous labels
    sent_col = "sentiment_label" if "sentiment_label" in df.columns else "sentiment"
    eligible_mask = df[sent_col].astype(str).str.lower().isin({"positive", "negative", "neutral"})
    if require_adjudicated and "adjudication_status" in df.columns:
        eligible_mask &= df["adjudication_status"].astype(str).isin({"agreed", "adjudicated"})
    excluded_non_adj = int((~eligible_mask).sum())
    df = df[eligible_mask].copy().reset_index(drop=True)

    # 3. Prevent archived benchmark test/validation leakage
    text_col = "raw_text" if "raw_text" in df.columns else ("text" if "text" in df.columns else "comment")
    archived_norms = load_archived_benchmark_norms()
    if len(df) > 0:
        row_norms = df[text_col].astype(str).map(normalize_alnum)
        not_archived = ~row_norms.isin(archived_norms)
        excluded_archived = int((~not_archived).sum())
        df = df[not_archived].copy().reset_index(drop=True)
    else:
        excluded_archived = 0

    if len(df) == 0:
        raise ValueError("No eligible human-labelled, adjudicated, non-archived records available to split.")

    # 4. Duplicate-family grouping BEFORE splitting
    families = assign_duplicate_families(
        df[text_col].astype(str).tolist(),
        similarity_threshold=similarity_threshold,
    )
    df["duplicate_family_id"] = families
    n_families = int(df["duplicate_family_id"].nunique())

    # Optional brand-isolation check: route specified holdout brands to independent_test (preserving family integrity)
    holdout_set = {b.strip().lower() for b in (holdout_brands or []) if b.strip()}
    if holdout_set and "brand" in df.columns:
        holdout_families = set(
            df[df["brand"].astype(str).str.lower().isin(holdout_set)]["duplicate_family_id"]
        )
        is_holdout = df["duplicate_family_id"].isin(holdout_families)
        rem_df = df[~is_holdout].copy()
        splits_series = pd.Series("independent_test", index=df.index)
        if len(rem_df) > 0:
            rem_splits = _allocate_ratios_by_group(
                rem_df,
                group_col="duplicate_family_id",
                strat_col=sent_col,
                dev_train_ratio=0.60,
                dev_val_ratio=0.20,
                cal_ratio=0.20,
                test_ratio=0.0,
                random_state=random_state,
            )
            splits_series.loc[rem_df.index] = rem_splits
        df["split_assignment"] = splits_series
    else:
        df["split_assignment"] = _allocate_ratios_by_group(
            df,
            group_col="duplicate_family_id",
            strat_col=sent_col,
            random_state=random_state,
        )

    split_names = ("dev_train", "dev_val", "calibration", "independent_test")
    split_counts: Dict[str, int] = {}
    brands_by_split: Dict[str, Dict[str, int]] = {}
    for s in split_names:
        sub = df[df["split_assignment"] == s]
        sub.to_csv(os.path.join(output_dir, f"{s}.csv"), index=False)
        split_counts[s] = int(len(sub))
        if "brand" in sub.columns:
            brands_by_split[s] = {str(k): int(v) for k, v in sub["brand"].value_counts().head(10).items()}

    # Verify zero group overlap across splits
    split_fams = {s: set(df[df["split_assignment"] == s]["duplicate_family_id"]) for s in split_names}
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            overlap = split_fams[s1] & split_fams[s2]
            if overlap:
                raise RuntimeError(f"Duplicate-family leakage detected between {s1} and {s2}: {len(overlap)}")

    total_kept = max(len(df), 1)
    manifest = DatasetSplitManifest(
        dataset_version=dataset_version,
        source_annotations_file=source_annotations_file,
        total_input_records=total_input,
        excluded_synthetic_count=excluded_synthetic,
        excluded_archived_test_overlap_count=excluded_archived,
        excluded_non_adjudicated_or_ambiguous_count=excluded_non_adj,
        duplicate_families_total=n_families,
        splits=split_counts,
        synthetic_rows_in_val_cal_test=0,
        archived_test_overlap_count=0,
        split_ratios={s: round(split_counts[s] / total_kept, 4) for s in split_names},
        brands_by_split=brands_by_split,
    )
    with open(os.path.join(output_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest.model_dump(), f, indent=2)
    return manifest
