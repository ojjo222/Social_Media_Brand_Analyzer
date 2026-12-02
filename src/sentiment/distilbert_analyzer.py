import html
import logging
import re
from pathlib import Path
from typing import Any, List, Dict, Optional, Union

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logger = logging.getLogger(__name__)

DEFAULT_ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}


def clean_text_for_transformer(text: Union[str, None]) -> str:
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class DistilBertSentimentAnalyzer:
    def __init__(self, model_dir: str = "models/distilbert", device: Optional[str] = None):
        self.model_dir = model_dir
        self.tokenizer = None
        self.model = None
        self.model_path: Optional[str] = None
        self.version = "unknown"
        self.id2label = DEFAULT_ID2LABEL.copy()
        self.demo_only: bool = False

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.load(model_dir)

    @staticmethod
    def preprocess(text: Union[str, None]) -> str:
        return clean_text_for_transformer(text)

    def _resolve_model_path(self, model_dir: str) -> Path:
        base_path = Path(model_dir)
        if (base_path / "config.json").exists():
            return base_path
        v2_path = base_path / "gfg_distilbert_sentiment_v2"
        if v2_path.exists() and (v2_path / "config.json").exists():
            return v2_path
        v1_path = base_path / "gfg_distilbert_sentiment"
        if v1_path.exists() and (v1_path / "config.json").exists():
            return v1_path
        return base_path

    def artifacts_available(self) -> bool:
        resolved = self._resolve_model_path(self.model_dir)
        has_config = (resolved / "config.json").exists()
        has_weights = (resolved / "model.safetensors").exists() or (resolved / "pytorch_model.bin").exists()
        return has_config and has_weights

    def load(self, model_dir: Optional[str] = None):
        load_dir = model_dir or self.model_dir
        self.model_dir = load_dir
        resolved_path = self._resolve_model_path(load_dir)

        has_config = resolved_path.exists() and (resolved_path / "config.json").exists()
        has_weights = (resolved_path / "model.safetensors").exists() or (resolved_path / "pytorch_model.bin").exists()
        if not has_config or not has_weights:
            self.tokenizer = None
            self.model = None
            self.model_path = None
            self.version = "unknown"
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(resolved_path), local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(str(resolved_path), local_files_only=True)
        except Exception as exc:
            logger.error("Failed to load DistilBERT artifacts from %s: %s", resolved_path, exc)
            self.tokenizer = None
            self.model = None
            self.model_path = None
            self.version = "unknown"
            return

        self.model.to(self.device)
        self.model.eval()
        self.model_path = str(resolved_path)
        self.version = "v2" if "v2" in resolved_path.name.lower() else "v1"

        if hasattr(self.model.config, "id2label") and self.model.config.id2label:
            self.id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        else:
            self.id2label = DEFAULT_ID2LABEL.copy()

    def is_loaded(self) -> bool:
        return self.tokenizer is not None and self.model is not None

    def _format_prob_result(self, probs_row: torch.Tensor, logits_row: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        top_idx = int(torch.argmax(probs_row).item())
        sorted_probs, _ = torch.sort(probs_row, descending=True)
        margin = float((sorted_probs[0] - sorted_probs[1]).item()) if probs_row.numel() >= 2 else float(probs_row[top_idx].item())
        prob_dict = {
            self.id2label.get(i, str(i)): round(float(probs_row[i].item()), 6)
            for i in range(probs_row.numel())
        }
        res: Dict[str, Any] = {
            "sentiment": self.id2label.get(top_idx, "neutral"),
            "confidence": float(probs_row[top_idx].item()),
            "margin": round(margin, 6),
            "probabilities": prob_dict,
        }
        if logits_row is not None:
            res["logits"] = [float(x) for x in logits_row.tolist()]
        return res

    def predict(self, text: str) -> Dict[str, Any]:
        if not self.is_loaded():
            raise RuntimeError("DistilBERT model is not loaded.")

        cleaned = self.preprocess(text)
        if not cleaned:
            return {
                "sentiment": "neutral",
                "confidence": 0.3333,
                "margin": 0.0,
                "probabilities": {"negative": 0.3333, "neutral": 0.3334, "positive": 0.3333},
            }

        inputs = self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            max_length=128
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)[0]
            return self._format_prob_result(probs)

    def predict_batch(self, texts: List[str], batch_size: int = 32, return_logits: bool = False) -> List[Dict[str, Any]]:
        if not self.is_loaded():
            raise RuntimeError("DistilBERT model is not loaded.")

        if not texts:
            return []

        results = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            cleaned_chunk = [self.preprocess(t) for t in chunk]

            non_empty_indices = [idx for idx, c in enumerate(cleaned_chunk) if c]
            batch_results = [
                {
                    "sentiment": "neutral",
                    "confidence": 0.3333,
                    "margin": 0.0,
                    "probabilities": {"negative": 0.3333, "neutral": 0.3334, "positive": 0.3333},
                }
                for _ in range(len(chunk))
            ]

            if non_empty_indices:
                texts_to_score = [cleaned_chunk[idx] for idx in non_empty_indices]
                inputs = self.tokenizer(
                    texts_to_score,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt"
                ).to(self.device)

                with torch.no_grad():
                    outputs = self.model(**inputs)
                    probs = F.softmax(outputs.logits, dim=-1)

                for local_pos, orig_idx in enumerate(non_empty_indices):
                    logits_row = outputs.logits[local_pos] if return_logits else None
                    batch_results[orig_idx] = self._format_prob_result(probs[local_pos], logits_row=logits_row)

            results.extend(batch_results)

        return results
