from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

from src.data.schemas import (
    FEEDBACK_DOMAINS,
    CollectedCommentRecord,
    utc_today_iso,
)
from src.preprocessing.ood import InputQualityDetector

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){1,2}\d{4}\b")
_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_ORDER_ID_RE = re.compile(
    r"(?i)\b(order|tracking|ticket|ref(?:erence)?|awb|txn|transaction)\s*(?:#|no\.?|id|:)?\s*[:#-]?\s*([A-Z0-9-]{5,})"
)

# Synthetic / non-permitted source prefixes that must never enter real-world evaluation pools
BLOCKED_SYNTHETIC_MARKERS = (
    "synthetic",
    "demo_fixture",
    "rule_generated",
    "llm_generated",
)

SOURCE_LICENSES = {
    "amazon_polarity": ("Amazon Polarity Review Dataset", "Apache 2.0 / Public Benchmark", "https://huggingface.co/datasets/fancyzhx/amazon_polarity"),
    "cardiffnlp_tweet_eval_sentiment": ("TweetEval Sentiment Benchmark", "Open Research / MIT", "https://huggingface.co/datasets/cardiffnlp/tweet_eval"),
    "google_play_store_reviews": ("Google Play Store Apps Ratings & Reviews", "Open Data / Public Domain", "https://huggingface.co/datasets/lara-popovic/google_play_store_reviews"),
    "youtube_comments": ("YouTube Video Comments Dataset", "Open Access / Public Domain", "https://huggingface.co/datasets/breadlicker45/youtube-comments"),
    "reddit_gadgets": ("Pushshift Reddit Comments Corpus", "Pushshift Research Data License / Open Access", "https://huggingface.co/datasets/HuggingFaceGECLM/REDDIT_comments"),
    "yelp_review_full": ("Yelp Review Full Dataset", "Yelp Open Dataset License / Academic Research", "https://huggingface.co/datasets/Yelp/yelp_review_full"),
}


def normalize_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def scrub_pii(text: str) -> str:
    """Scrub emails, phone numbers, IPs, and sensitive order/ticket IDs while preserving feedback semantics."""
    out = _EMAIL_RE.sub("<EMAIL>", str(text))
    out = _IP_RE.sub("<IP>", out)
    out = _PHONE_RE.sub("<PHONE>", out)
    out = _ORDER_ID_RE.sub(lambda m: f"{m.group(1)} <ORDER_ID>", out)
    return re.sub(r"\s+", " ", out).strip()


def infer_feedback_domain(text: str, platform: str = "", source_name: str = "") -> str:
    low = f"{text} {platform} {source_name}".lower()
    if any(k in low for k in ("delivery", "courier", "shipping", "arrived", "package", "parcel", "delayed", "late")):
        return "delivery_feedback"
    if any(k in low for k in ("refund", "charged twice", "overcharged", "billing", "payment", "invoice", "debited")):
        return "payment_refund_complaint"
    if any(k in low for k in ("customer support", "helpdesk", "support agent", "helpline", "on hold", "ticket")):
        return "customer_support_feedback"
    if platform.lower() in {"google_play", "app_store", "playstore"} or any(
        k in low for k in ("app ", "crash", "crashes", "login", "checkout bug", "update", "freeze", "error 500")
    ):
        return "application_review"
    if any(k in low for k in ("defective", "broken", "counterfeit", "worst", "terrible", "scam", "complaint")):
        return "brand_product_complaint"
    return "general_product_review"


def load_archived_benchmark_norms(
    paths: Iterable[str] = (
        "data/benchmark/test.csv",
        "data/benchmark/validation.csv",
        "data/benchmark/distilbert_v2/test.csv",
        "data/benchmark/distilbert_v2/validation.csv",
    ),
) -> Set[str]:
    """Load alphanumeric-normalized strings from archived test/val splits to guarantee zero leakage."""
    norms: Set[str] = set()
    for p in paths:
        if os.path.exists(p):
            df = pd.read_csv(p, usecols=lambda c: c in {"text", "original_text", "comment"})
            for col in ("text", "original_text", "comment"):
                if col in df.columns:
                    norms.update(df[col].dropna().astype(str).map(normalize_alnum))
                    break
    norms.discard("")
    return norms


def _deterministic_comment_id(source_name: str, platform: str, alnum_norm: str) -> str:
    digest = hashlib.sha256(f"{source_name}|{platform}|{alnum_norm}".encode("utf-8")).hexdigest()[:16]
    return f"rc_{digest}"


def ingest_real_dataframe(
    df: pd.DataFrame,
    default_source_name: Optional[str] = None,
    default_source_license: str = "Open Research / Permitted Public Corpus",
    default_platform: Optional[str] = None,
    default_brand: str = "unknown",
    collection_date: Optional[str] = None,
    provenance_class: str = "real_public_unlabelled",
    filter_ood: bool = True,
    exclude_archived_overlap: bool = True,
    archived_norms: Optional[Set[str]] = None,
) -> Tuple[List[CollectedCommentRecord], Dict[str, Any]]:
    """Validate, scrub PII, filter synthetic/archived-test/OOD inputs, and normalize ingested rows."""
    if provenance_class in {"llm_generated_synthetic", "rule_generated_synthetic"}:
        raise ValueError("Refusing to import synthetic provenance into the real-world collection pipeline.")

    if archived_norms is None and exclude_archived_overlap:
        archived_norms = load_archived_benchmark_norms()
    elif archived_norms is None:
        archived_norms = set()

    col_date = collection_date or utc_today_iso()
    detector = InputQualityDetector(use_embeddings=False) if filter_ood else None

    seen_norms: Set[str] = set()
    records: List[CollectedCommentRecord] = []
    stats = {
        "input_rows": int(len(df)),
        "accepted_rows": 0,
        "skipped_empty_or_short": 0,
        "skipped_blocked_synthetic": 0,
        "skipped_archived_overlap": 0,
        "skipped_exact_duplicate": 0,
        "skipped_ood_structural": 0,
    }

    for _, row in df.iterrows():
        raw = None
        for c in ("raw_text", "text", "comment", "original_text"):
            if c in row and pd.notna(row[c]):
                raw = str(row[c]).strip()
                break
        if not raw:
            stats["skipped_empty_or_short"] += 1
            continue

        src = str(row.get("source_name") or row.get("source") or default_source_name or "").strip()
        if not src:
            src = "unspecified_public_source"
        prov_row = str(row.get("provenance_class") or provenance_class).strip().lower()
        low_meta = f"{src} {prov_row} {row.get('provenance', '')}".lower()
        if any(m in low_meta for m in BLOCKED_SYNTHETIC_MARKERS):
            stats["skipped_blocked_synthetic"] += 1
            continue

        scrubbed = scrub_pii(raw)
        alnum = normalize_alnum(scrubbed)
        if len(alnum) < 3:
            stats["skipped_empty_or_short"] += 1
            continue

        if alnum in archived_norms:
            stats["skipped_archived_overlap"] += 1
            continue
        if alnum in seen_norms:
            stats["skipped_exact_duplicate"] += 1
            continue

        if detector is not None:
            q = detector.assess(scrubbed)
            if q.is_out_of_domain:
                stats["skipped_ood_structural"] += 1
                continue

        plat = str(row.get("platform") or default_platform or "unknown").strip() or "unknown"
        brand_val = row.get("brand")
        brand = str(brand_val).strip() if pd.notna(brand_val) and str(brand_val).strip() else default_brand

        # Enrich license / URL when importing known public corpora
        if src in SOURCE_LICENSES:
            pretty_name, lic, url = SOURCE_LICENSES[src]
            source_license = str(row.get("source_license") or lic)
            source_url = str(row.get("source_url_or_ref") or url)
            source_label = pretty_name
        else:
            source_license = str(row.get("source_license") or default_source_license)
            source_url = str(row.get("source_url_or_ref")) if pd.notna(row.get("source_url_or_ref")) else None
            source_label = src

        domain_val = row.get("feedback_domain")
        if pd.notna(domain_val) and str(domain_val).strip() in FEEDBACK_DOMAINS:
            domain = str(domain_val).strip()
        else:
            domain = infer_feedback_domain(scrubbed, plat, src)

        cid = str(row.get("comment_id") or row.get("id") or _deterministic_comment_id(src, plat, alnum))
        lang = str(row.get("language") or "en").strip() or "en"
        row_date = str(row.get("collection_date") or col_date).strip() or col_date

        rec = CollectedCommentRecord(
            comment_id=cid,
            raw_text=scrubbed,
            cleaned_text_norm=alnum,
            feedback_domain=domain,  # type: ignore[arg-type]
            source_name=source_label,
            source_license=source_license,
            source_url_or_ref=source_url,
            platform=plat,
            brand=brand,
            collection_date=row_date,
            provenance_class="real_public_unlabelled" if prov_row not in {"human_labelled_real", "real_public_unlabelled"} else prov_row,  # type: ignore[arg-type]
            language=lang,
            pii_scrubbed=True,
        )
        seen_norms.add(alnum)
        records.append(rec)
        stats["accepted_rows"] += 1

    return records, stats


def export_collected_records(records: List[CollectedCommentRecord], csv_path: str, manifest_path: Optional[str] = None, stats: Optional[Dict[str, Any]] = None) -> str:
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    df = pd.DataFrame([r.model_dump() for r in records])
    df.to_csv(csv_path, index=False)
    if manifest_path:
        os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)
        payload = {
            "output_csv": csv_path,
            "total_records": len(records),
            "collection_stats": stats or {},
            "domain_counts": df["feedback_domain"].value_counts().to_dict() if not df.empty else {},
            "platform_counts": df["platform"].value_counts().to_dict() if not df.empty else {},
            "source_counts": df["source_name"].value_counts().to_dict() if not df.empty else {},
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    return csv_path
