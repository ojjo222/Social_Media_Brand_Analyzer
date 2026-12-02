from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Optional

import pandas as pd

from src.data.schemas import (
    ADJUDICATION_STATUSES,
    ANNOTATION_CONFIDENCE_LEVELS,
    CANONICAL_COMPLAINT_CATEGORIES,
    SENTIMENT_ANNOTATION_LABELS,
    AnnotatedCommentRecord,
    utc_now_iso,
)

DEFAULT_QUEUE_PATH = "data/annotations/annotation_queue.csv"
DEFAULT_ANNOTATIONS_PATH = "data/annotations/annotations_log.csv"


def load_queue_df(queue_path: str = DEFAULT_QUEUE_PATH) -> pd.DataFrame:
    if not os.path.exists(queue_path):
        return pd.DataFrame()
    return pd.read_csv(queue_path)


def load_annotations_df(annotations_path: str = DEFAULT_ANNOTATIONS_PATH) -> pd.DataFrame:
    if not os.path.exists(annotations_path):
        cols = list(AnnotatedCommentRecord.model_fields.keys())
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(annotations_path)
    for text_col in (
        "annotation_id",
        "comment_id",
        "raw_text",
        "platform",
        "brand",
        "source_name",
        "language",
        "sentiment_label",
        "complaint_category",
        "annotator_id",
        "annotation_confidence",
        "adjudication_status",
        "adjudicated_by",
        "notes",
        "annotated_at",
        "provenance_class",
        "duplicate_family_id",
    ):
        if text_col in df.columns:
            df[text_col] = df[text_col].astype("object")
    return df


def make_annotation_id(comment_id: str, annotator_id: str, timestamp: str) -> str:
    raw = f"{comment_id}|{annotator_id}|{timestamp}".encode("utf-8")
    return f"ann_{hashlib.sha1(raw).hexdigest()[:14]}"


def save_annotation_record(
    record: AnnotatedCommentRecord,
    annotations_path: str = DEFAULT_ANNOTATIONS_PATH,
) -> pd.DataFrame:
    """Append or update an annotation record by (comment_id, annotator_id) atomically."""
    os.makedirs(os.path.dirname(annotations_path) or ".", exist_ok=True)
    df = load_annotations_df(annotations_path)
    row_dict = record.model_dump()

    if not df.empty:
        existing_mask = (
            (df["comment_id"].astype(str) == record.comment_id)
            & (df["annotator_id"].astype(str) == record.annotator_id)
        )
        df = df[~existing_mask]

    updated = pd.concat([df, pd.DataFrame([row_dict])], ignore_index=True)
    tmp_path = f"{annotations_path}.tmp"
    updated.to_csv(tmp_path, index=False)
    os.replace(tmp_path, annotations_path)
    return updated


def resolve_adjudication_record(
    annotation_id: str,
    final_sentiment: str,
    final_complaint_category: Optional[str],
    is_sarcastic: bool,
    expert_id: str,
    notes: str = "",
    annotations_path: str = DEFAULT_ANNOTATIONS_PATH,
) -> pd.DataFrame:
    """Resolve an ambiguous or expert-review annotation into final adjudicated status."""
    df = load_annotations_df(annotations_path)
    if df.empty or "annotation_id" not in df.columns:
        raise ValueError("No annotations found to adjudicate.")
    mask = df["annotation_id"].astype(str) == str(annotation_id)
    if not mask.any():
        raise KeyError(f"Annotation ID '{annotation_id}' not found.")

    if final_sentiment not in SENTIMENT_ANNOTATION_LABELS:
        raise ValueError(f"Invalid sentiment '{final_sentiment}'")
    if final_complaint_category and final_complaint_category not in CANONICAL_COMPLAINT_CATEGORIES:
        raise ValueError(f"Invalid complaint category '{final_complaint_category}'")

    df.loc[mask, "sentiment_label"] = final_sentiment
    df.loc[mask, "complaint_category"] = final_complaint_category if final_sentiment == "negative" else None
    df.loc[mask, "is_sarcastic_or_ironic"] = bool(is_sarcastic)
    df.loc[mask, "adjudication_status"] = "adjudicated"
    df.loc[mask, "adjudicated_by"] = expert_id
    if notes:
        df.loc[mask, "notes"] = notes

    tmp_path = f"{annotations_path}.tmp"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, annotations_path)
    return df


def get_pending_items(queue_df: pd.DataFrame, annotations_df: pd.DataFrame, annotator_id: str) -> pd.DataFrame:
    """Return queue rows not yet annotated by `annotator_id`."""
    if queue_df.empty:
        return queue_df
    if annotations_df.empty or "comment_id" not in annotations_df.columns:
        return queue_df.reset_index(drop=True)
    done_ids = set(
        annotations_df[annotations_df["annotator_id"].astype(str) == str(annotator_id)]["comment_id"].astype(str)
    )
    return queue_df[~queue_df["comment_id"].astype(str).isin(done_ids)].reset_index(drop=True)


def compute_annotation_stats(annotations_df: pd.DataFrame) -> Dict[str, Any]:
    if annotations_df.empty:
        return {
            "total_annotations": 0,
            "unique_comments": 0,
            "ambiguous_or_review": 0,
            "adjudicated_or_agreed": 0,
            "sarcastic_count": 0,
            "sentiment_counts": {},
            "category_counts": {},
        }
    return {
        "total_annotations": int(len(annotations_df)),
        "unique_comments": int(annotations_df["comment_id"].astype(str).nunique()),
        "ambiguous_or_review": int(
            (
                (annotations_df["sentiment_label"].astype(str) == "ambiguous")
                | (annotations_df["adjudication_status"].astype(str) == "needs_expert_review")
            ).sum()
        ),
        "adjudicated_or_agreed": int(
            annotations_df["adjudication_status"].astype(str).isin({"agreed", "adjudicated"}).sum()
        ),
        "sarcastic_count": int(annotations_df["is_sarcastic_or_ironic"].fillna(False).astype(bool).sum()),
        "sentiment_counts": annotations_df["sentiment_label"].value_counts().to_dict(),
        "category_counts": annotations_df["complaint_category"].dropna().value_counts().to_dict(),
    }


def render_annotation_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="Real-World Feedback Annotation & Adjudication", layout="wide")
    st.title("Human Annotation & Adjudication Studio")
    st.caption(
        "Creates verified real-world labelled datasets with sarcasm tracking, ambiguity escalation, and full provenance."
    )

    with st.sidebar:
        st.header("Session Settings")
        annotator_id = st.text_input("Annotator ID *", value="annotator_01").strip()
        queue_path = st.text_input("Queue CSV Path", value=DEFAULT_QUEUE_PATH)
        annotations_path = st.text_input("Annotations Output CSV", value=DEFAULT_ANNOTATIONS_PATH)
        st.info("Tip: Generate a real queue via `scripts/import_real_data.py` before starting.")

    queue_df = load_queue_df(queue_path)
    ann_df = load_annotations_df(annotations_path)
    stats = compute_annotation_stats(ann_df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Annotations", stats["total_annotations"])
    c2.metric("Unique Comments Labelled", stats["unique_comments"])
    c3.metric("Ambiguous / Expert Review", stats["ambiguous_or_review"])
    c4.metric("Ready (Agreed/Adjudicated)", stats["adjudicated_or_agreed"])

    tab_ann, tab_adj, tab_exp = st.tabs(["Annotate Queue", "Expert Adjudication", "Export & Audit"])

    with tab_ann:
        if not annotator_id:
            st.warning("Enter an Annotator ID in the sidebar to begin annotating.")
        elif queue_df.empty:
            st.warning(f"No queue loaded from `{queue_path}`. Run `python scripts/import_real_data.py` first.")
        else:
            pending = get_pending_items(queue_df, ann_df, annotator_id)
            st.write(f"Pending items for **{annotator_id}**: **{len(pending)}** / {len(queue_df)}")
            if pending.empty:
                st.success("All items in this queue have been annotated by you!")
            else:
                row = pending.iloc[0]
                st.markdown("---")
                meta_cols = st.columns(4)
                meta_cols[0].write(f"**Comment ID:** `{row.get('comment_id', '')}`")
                meta_cols[1].write(f"**Platform:** `{row.get('platform', 'unknown')}`")
                meta_cols[2].write(f"**Brand:** `{row.get('brand', 'unknown')}`")
                meta_cols[3].write(f"**Domain:** `{row.get('feedback_domain', 'unknown')}`")

                st.text_area("Customer Comment (PII-scrubbed)", value=str(row.get("raw_text", "")), height=120, disabled=True)

                with st.form("annotation_form", clear_on_submit=True):
                    f1, f2 = st.columns(2)
                    sentiment_choice = f1.radio(
                        "Sentiment Label *",
                        options=list(SENTIMENT_ANNOTATION_LABELS),
                        horizontal=True,
                        help="Choose 'ambiguous' instead of guessing when polarity cannot be reliably inferred.",
                    )
                    complaint_choice = f2.selectbox(
                        "Complaint Category (for negative feedback)",
                        options=["(None / Not Applicable)"] + list(CANONICAL_COMPLAINT_CATEGORIES),
                    )
                    f3, f4, f5 = st.columns(3)
                    is_sarcastic = f3.checkbox("Sarcasm or Irony present")
                    language = f4.text_input("Language (ISO-639-1)", value=str(row.get("language", "en") or "en"))
                    conf = f5.selectbox("Annotation Confidence *", options=list(ANNOTATION_CONFIDENCE_LEVELS))

                    default_adj = "needs_expert_review" if sentiment_choice == "ambiguous" else "agreed"
                    adj_status = st.selectbox(
                        "Adjudication Status",
                        options=list(ADJUDICATION_STATUSES),
                        index=list(ADJUDICATION_STATUSES).index(default_adj),
                    )
                    notes = st.text_input("Notes / Rationale (optional)")

                    col_sub, col_esc = st.columns(2)
                    submit_btn = col_sub.form_submit_button("Save Annotation", type="primary")
                    escalate_btn = col_esc.form_submit_button("Flag for Expert Review")

                    if submit_btn or escalate_btn:
                        final_sentiment = "ambiguous" if escalate_btn else sentiment_choice
                        final_adj = "needs_expert_review" if (escalate_btn or final_sentiment == "ambiguous") else adj_status
                        final_cat = (
                            None
                            if final_sentiment != "negative" or complaint_choice == "(None / Not Applicable)"
                            else complaint_choice
                        )
                        now_ts = utc_now_iso()
                        rec = AnnotatedCommentRecord(
                            annotation_id=make_annotation_id(str(row["comment_id"]), annotator_id, now_ts),
                            comment_id=str(row["comment_id"]),
                            raw_text=str(row["raw_text"]),
                            platform=str(row.get("platform", "unknown")),
                            brand=str(row.get("brand", "unknown")),
                            source_name=str(row.get("source_name", "unknown")),
                            language=language.strip() or "en",
                            sentiment_label=final_sentiment,  # type: ignore[arg-type]
                            complaint_category=final_cat,
                            is_sarcastic_or_ironic=bool(is_sarcastic),
                            annotator_id=annotator_id,
                            annotation_confidence=conf,  # type: ignore[arg-type]
                            adjudication_status=final_adj,  # type: ignore[arg-type]
                            notes=notes.strip() or None,
                            annotated_at=now_ts,
                            duplicate_family_id=(
                                str(row["duplicate_family_id"])
                                if pd.notna(row.get("duplicate_family_id")) and str(row.get("duplicate_family_id")).strip()
                                else None
                            ),
                        )
                        save_annotation_record(rec, annotations_path=annotations_path)
                        st.success(f"Saved annotation {rec.annotation_id} ({rec.sentiment_label}, {rec.adjudication_status}).")
                        st.rerun()

    with tab_adj:
        st.subheader("Items Flagged for Expert Review")
        if ann_df.empty:
            st.info("No annotations recorded yet.")
        else:
            review_df = ann_df[
                (ann_df["adjudication_status"].astype(str) == "needs_expert_review")
                | (ann_df["sentiment_label"].astype(str) == "ambiguous")
            ]
            if review_df.empty:
                st.success("No items currently awaiting expert review.")
            else:
                st.dataframe(review_df[["annotation_id", "raw_text", "sentiment_label", "complaint_category", "annotator_id", "notes"]], use_container_width=True)
                sel_id = st.selectbox("Select Annotation ID to Adjudicate", review_df["annotation_id"].tolist())
                sel_row = review_df[review_df["annotation_id"] == sel_id].iloc[0]
                st.write(f"**Text:** {sel_row['raw_text']}")
                with st.form("adjudication_form"):
                    a_sent = st.radio("Adjudicated Sentiment", options=list(SENTIMENT_ANNOTATION_LABELS), horizontal=True)
                    a_cat = st.selectbox("Adjudicated Complaint Category", options=["(None / Not Applicable)"] + list(CANONICAL_COMPLAINT_CATEGORIES))
                    a_sarc = st.checkbox("Sarcasm/Irony confirmed", value=bool(sel_row.get("is_sarcastic_or_ironic", False)))
                    a_notes = st.text_input("Adjudication Notes")
                    if st.form_submit_button("Finalize Adjudication", type="primary"):
                        resolve_adjudication_record(
                            annotation_id=sel_id,
                            final_sentiment=a_sent,
                            final_complaint_category=None if a_cat == "(None / Not Applicable)" else a_cat,
                            is_sarcastic=a_sarc,
                            expert_id=annotator_id or "expert_lead",
                            notes=a_notes,
                            annotations_path=annotations_path,
                        )
                        st.success(f"Adjudicated {sel_id}.")
                        st.rerun()

    with tab_exp:
        st.subheader("Annotation Log & Distribution")
        if ann_df.empty:
            st.info("No annotations logged yet.")
        else:
            st.dataframe(ann_df, use_container_width=True)
            st.download_button(
                "Download Annotations CSV",
                data=ann_df.to_csv(index=False).encode("utf-8"),
                file_name="annotations_log.csv",
                mime="text/csv",
            )
            st.download_button(
                "Download Annotations JSONL",
                data="\n".join(ann_df.apply(lambda r: r.to_json(), axis=1).tolist()).encode("utf-8"),
                file_name="annotations_log.jsonl",
                mime="application/json",
            )


if __name__ == "__main__":
    render_annotation_app()
