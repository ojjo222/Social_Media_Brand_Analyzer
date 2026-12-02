from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

CANONICAL_COMPLAINT_CATEGORIES = (
    "Delivery Problems",
    "Refund Issues",
    "Product Quality",
    "Customer Support",
    "App & Technical Bugs",
    "Billing & Overcharging",
)

FEEDBACK_DOMAINS = (
    "brand_product_complaint",
    "customer_support_feedback",
    "delivery_feedback",
    "application_review",
    "payment_refund_complaint",
    "general_product_review",
)

PROVENANCE_CLASSES = (
    "human_labelled_real",
    "real_public_unlabelled",
    "llm_generated_synthetic",
    "rule_generated_synthetic",
    "unverified_or_unknown",
)

SENTIMENT_ANNOTATION_LABELS = ("positive", "negative", "neutral", "ambiguous")
ANNOTATION_CONFIDENCE_LEVELS = ("high", "medium", "low")
ADJUDICATION_STATUSES = ("pending", "agreed", "needs_expert_review", "adjudicated")

ProvenanceClass = Literal[
    "human_labelled_real",
    "real_public_unlabelled",
    "llm_generated_synthetic",
    "rule_generated_synthetic",
    "unverified_or_unknown",
]

FeedbackDomain = Literal[
    "brand_product_complaint",
    "customer_support_feedback",
    "delivery_feedback",
    "application_review",
    "payment_refund_complaint",
    "general_product_review",
]


def utc_today_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class CollectedCommentRecord(BaseModel):
    """Canonical schema for ingested public customer feedback prior to human annotation."""

    comment_id: str = Field(..., min_length=1)
    raw_text: str = Field(..., min_length=1)
    cleaned_text_norm: str = Field(..., min_length=1)
    feedback_domain: FeedbackDomain
    source_name: str = Field(..., min_length=1)
    source_license: str = Field(..., min_length=1)
    source_url_or_ref: Optional[str] = None
    platform: str = Field(..., min_length=1)
    brand: str = Field(default="unknown", min_length=1)
    collection_date: str = Field(default_factory=utc_today_iso)
    provenance_class: ProvenanceClass
    language: str = Field(default="en", min_length=2)
    pii_scrubbed: bool = True
    duplicate_family_id: Optional[str] = None


class AnnotatedCommentRecord(BaseModel):
    """Canonical schema for human-annotated sentiment & complaint records."""

    annotation_id: str = Field(..., min_length=1)
    comment_id: str = Field(..., min_length=1)
    raw_text: str = Field(..., min_length=1)
    platform: str = Field(default="unknown")
    brand: str = Field(default="unknown")
    source_name: str = Field(default="unknown")
    language: str = Field(default="en", min_length=2)
    sentiment_label: Literal["positive", "negative", "neutral", "ambiguous"]
    complaint_category: Optional[str] = None
    is_sarcastic_or_ironic: bool = False
    annotator_id: str = Field(..., min_length=1)
    annotation_confidence: Literal["high", "medium", "low"]
    adjudication_status: Literal["pending", "agreed", "needs_expert_review", "adjudicated"]
    adjudicated_by: Optional[str] = None
    notes: Optional[str] = None
    annotated_at: str = Field(default_factory=utc_now_iso)
    provenance_class: Literal["human_labelled_real"] = "human_labelled_real"
    duplicate_family_id: Optional[str] = None

    @field_validator("complaint_category")
    @classmethod
    def _validate_complaint_category(cls, v: Optional[str]) -> Optional[str]:
        if v is None or str(v).strip() == "":
            return None
        val = str(v).strip()
        if val not in CANONICAL_COMPLAINT_CATEGORIES:
            raise ValueError(
                f"Unsupported complaint_category '{val}'. Must be one of: {CANONICAL_COMPLAINT_CATEGORIES}"
            )
        return val


class DatasetSplitManifest(BaseModel):
    """Metadata manifest guaranteeing split isolation and leakage prevention."""

    dataset_version: str
    created_at: str = Field(default_factory=utc_now_iso)
    source_annotations_file: str
    total_input_records: int
    excluded_synthetic_count: int
    excluded_archived_test_overlap_count: int
    excluded_non_adjudicated_or_ambiguous_count: int
    duplicate_families_total: int
    splits: Dict[str, int]
    synthetic_rows_in_val_cal_test: int = 0
    archived_test_overlap_count: int = 0
    split_ratios: Dict[str, float]
    brands_by_split: Dict[str, Dict[str, int]] = Field(default_factory=dict)


def export_json_schemas(output_dir: str = "schemas") -> List[str]:
    """Export JSON Schema definitions for all dataset models."""
    os.makedirs(output_dir, exist_ok=True)
    targets = {
        "collected_comment.schema.json": CollectedCommentRecord.model_json_schema(),
        "annotated_comment.schema.json": AnnotatedCommentRecord.model_json_schema(),
        "dataset_split_manifest.schema.json": DatasetSplitManifest.model_json_schema(),
    }
    paths: List[str] = []
    for filename, schema in targets.items():
        path = os.path.join(output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(schema, f, indent=2)
        paths.append(path)
    return paths
