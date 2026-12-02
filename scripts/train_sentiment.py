import os
import re
import sys
import json
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing.cleaner import clean_text, DEFAULT_BRAND_PLATFORM_STOPWORDS
from src.sentiment.analyzer import SentimentAnalyzer

LABEL_ORDER = ["negative", "neutral", "positive"]
_BRAND_RE = re.compile(
    r"\b(" + "|".join(re.escape(b) for b in sorted(DEFAULT_BRAND_PLATFORM_STOPWORDS)) + r")\b"
)


def extract_template_group(text: str) -> str:
    """Normalize text and mask brand/platform tokens to prevent template leakage across splits."""
    cleaned = clean_text(text)
    return _BRAND_RE.sub("<brand>", cleaned)


def prepare_synthetic_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["text", "sentiment"]).copy()
    df["text"] = df["text"].astype(str)
    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    df = df[df["sentiment"].isin(LABEL_ORDER)]
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0]

    # Remove conflicting labels for identical cleaned text
    label_counts = df.groupby("clean_text")["sentiment"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    if conflicting:
        df = df[~df["clean_text"].isin(conflicting)]

    # Remove exact duplicates before splitting/evaluation
    df = df.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    df["template_group"] = df["text"].apply(extract_template_group)
    return df


def main():
    data_path = "data/synthetic/sentiment_train.csv"
    model_dir = "models/sentiment"
    metrics_path = os.path.join(model_dir, "metrics.json")

    if not os.path.exists(data_path):
        print(f"Error: Data file {data_path} not found.")
        return

    df_raw = pd.read_csv(data_path)
    if "text" not in df_raw.columns or "sentiment" not in df_raw.columns:
        print("Error: Dataset must contain 'text' and 'sentiment' columns.")
        return

    df = prepare_synthetic_dataset(df_raw)
    if len(df) == 0:
        print("Error: Dataset is empty after cleaning and deduplication.")
        return

    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_true = []
    oof_pred = []
    fold_metrics = []

    for fold_idx, (train_idx, test_idx) in enumerate(
        sgkf.split(df["text"], df["sentiment"], groups=df["template_group"])
    ):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)

        assert len(set(train_df["clean_text"]).intersection(set(test_df["clean_text"]))) == 0
        assert len(set(train_df["template_group"]).intersection(set(test_df["template_group"]))) == 0

        fold_analyzer = SentimentAnalyzer(model_dir="__unloaded__")
        fold_analyzer.train(
            train_df["text"].tolist(),
            train_df["sentiment"].tolist(),
            class_weight="balanced",
            demo_only=True,
        )
        fold_preds = [d["sentiment"] for d in fold_analyzer.predict_batch(test_df["text"].tolist())]
        fold_true = test_df["sentiment"].tolist()
        oof_true.extend(fold_true)
        oof_pred.extend(fold_preds)
        fold_metrics.append({
            "fold": fold_idx,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "accuracy": round(float(accuracy_score(fold_true, fold_preds)), 4),
            "macro_f1": round(float(f1_score(fold_true, fold_preds, labels=LABEL_ORDER, average="macro", zero_division=0)), 4),
        })

    y_test = oof_true
    y_pred = oof_pred

    # Train final DEMO_ONLY baseline artifact on all unique deduplicated rows after OOF evaluation
    analyzer = SentimentAnalyzer(model_dir=model_dir)
    print(
        f"[DEMO_ONLY] Evaluated 5-fold StratifiedGroupKFold OOF across {len(df)} unique synthetic rows "
        f"({df['template_group'].nunique()} template groups); fitting final artifact on all {len(df)} unique rows..."
    )
    analyzer.train(df["text"].tolist(), df["sentiment"].tolist(), class_weight="balanced", demo_only=True)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_macro = float(precision_score(y_test, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_test, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, labels=LABEL_ORDER, average="weighted", zero_division=0))

    precision_none = precision_score(y_test, y_pred, labels=LABEL_ORDER, average=None, zero_division=0)
    recall_none = recall_score(y_test, y_pred, labels=LABEL_ORDER, average=None, zero_division=0)
    f1_none = f1_score(y_test, y_pred, labels=LABEL_ORDER, average=None, zero_division=0)

    cm = confusion_matrix(y_test, y_pred, labels=LABEL_ORDER)

    metrics = {
        "demo_only": True,
        "warning": (
            "DEMO_ONLY: Trained and evaluated on templated synthetic data "
            "(data/synthetic/sentiment_train.csv). Do NOT report these metrics "
            "as real-world production performance."
        ),
        "dataset": {
            "path": data_path,
            "raw_rows": int(len(df_raw)),
            "unique_clean_rows": int(len(df)),
            "unique_template_groups": int(df["template_group"].nunique()),
            "split_strategy": "5-fold StratifiedGroupKFold OOF grouped by template_group",
            "oof_evaluated_rows": int(len(y_test)),
            "final_fit_rows": int(len(df)),
            "exact_text_overlap_per_fold": 0,
            "template_group_overlap_per_fold": 0,
            "class_distribution": df["sentiment"].value_counts().to_dict(),
            "fold_metrics": fold_metrics,
        },
        "accuracy": accuracy,
        "macro_avg": {
            "precision": precision_macro,
            "recall": recall_macro,
            "f1_score": f1_macro,
        },
        "weighted_f1": f1_weighted,
        "per_class": {
            cls: {
                "precision": float(precision_none[i]),
                "recall": float(recall_none[i]),
                "f1_score": float(f1_none[i]),
            }
            for i, cls in enumerate(LABEL_ORDER)
        },
        "confusion_matrix": cm.tolist(),
        "classes": LABEL_ORDER,
    }

    print(f"\n[DEMO_ONLY] 5-Fold OOF Accuracy:    {accuracy:.4f}")
    print(f"[DEMO_ONLY] 5-Fold OOF Macro F1:    {f1_macro:.4f}")
    print(f"[DEMO_ONLY] 5-Fold OOF Weighted F1: {f1_weighted:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=LABEL_ORDER, digits=4, zero_division=0))
    print("Confusion Matrix (rows=true, cols=pred; order=negative, neutral, positive):")
    print(cm)

    os.makedirs(model_dir, exist_ok=True)
    analyzer.save(model_dir)
    print(f"\nModel and preprocessing metadata saved to {model_dir}")

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
