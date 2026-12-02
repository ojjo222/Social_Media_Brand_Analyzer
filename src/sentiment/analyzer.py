import os
import json
import joblib
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from typing import List, Dict, Optional

from src.preprocessing.cleaner import preprocess_for_ml


class SentimentAnalyzer:
    def __init__(self, model_dir: str = "models/sentiment"):
        self.model_dir = model_dir
        self.pipeline: Optional[Pipeline] = None
        self.model_path: Optional[str] = None
        self.demo_only: bool = False
        self.version: str = "tfidf"
        self.metadata: Dict = {}
        self.load(model_dir)

    @staticmethod
    def preprocess(text: str) -> str:
        return preprocess_for_ml(text)

    def train(
        self,
        texts: List[str],
        labels: List[str],
        class_weight: Optional[str] = "balanced",
        demo_only: bool = True,
    ):
        if not texts or not labels or len(texts) != len(labels):
            raise ValueError("Texts and labels must be non-empty and of the same length.")

        vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        classifier = LogisticRegression(max_iter=1000, class_weight=class_weight)

        self.pipeline = Pipeline([
            ("tfidf", vectorizer),
            ("clf", classifier),
        ])

        processed_texts = [self.preprocess(text) for text in texts]
        self.pipeline.fit(processed_texts, labels)
        self.demo_only = demo_only
        self.metadata = {
            "model_type": "TfidfLogisticRegression",
            "preprocessing": "preprocess_for_ml",
            "class_weight": class_weight,
            "demo_only": demo_only,
            "classes": [str(c) for c in self.pipeline.classes_],
        }

    def predict(self, text: str) -> Dict:
        if not self.is_loaded():
            raise RuntimeError("Sentiment model is not loaded or trained.")

        processed_text = self.preprocess(text)
        if not processed_text:
            return {
                "sentiment": "neutral",
                "confidence": 0.3333,
                "margin": 0.0,
                "probabilities": {"negative": 0.3333, "neutral": 0.3334, "positive": 0.3333},
            }

        probs = self.pipeline.predict_proba([processed_text])[0]
        classes = self.pipeline.classes_

        best_idx = int(np.argmax(probs))
        sorted_p = np.sort(probs)[::-1]
        margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) >= 2 else float(probs[best_idx])
        return {
            "sentiment": str(classes[best_idx]),
            "confidence": float(probs[best_idx]),
            "margin": round(margin, 6),
            "probabilities": {str(c): round(float(p), 6) for c, p in zip(classes, probs)},
        }

    def predict_batch(self, texts: List[str], batch_size: int = 32) -> List[Dict]:
        if not self.is_loaded():
            raise RuntimeError("Sentiment model is not loaded or trained.")
        if not texts:
            return []

        processed_texts = [self.preprocess(text) for text in texts]
        non_empty_indices = [idx for idx, pt in enumerate(processed_texts) if pt]
        results = [
            {
                "sentiment": "neutral",
                "confidence": 0.3333,
                "margin": 0.0,
                "probabilities": {"negative": 0.3333, "neutral": 0.3334, "positive": 0.3333},
            }
            for _ in texts
        ]

        if non_empty_indices:
            to_score = [processed_texts[idx] for idx in non_empty_indices]
            probs = self.pipeline.predict_proba(to_score)
            classes = self.pipeline.classes_
            for local_pos, orig_idx in enumerate(non_empty_indices):
                p = probs[local_pos]
                best_idx = int(np.argmax(p))
                sorted_p = np.sort(p)[::-1]
                margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) >= 2 else float(p[best_idx])
                results[orig_idx] = {
                    "sentiment": str(classes[best_idx]),
                    "confidence": float(p[best_idx]),
                    "margin": round(margin, 6),
                    "probabilities": {str(c): round(float(prob), 6) for c, prob in zip(classes, p)},
                }
        return results

    def save(self, model_dir: Optional[str] = None):
        if not self.is_loaded():
            raise RuntimeError("Cannot save an untrained model.")

        save_dir = model_dir or self.model_dir
        os.makedirs(save_dir, exist_ok=True)

        model_path = os.path.join(save_dir, "pipeline.joblib")
        joblib.dump(self.pipeline, model_path)
        self.model_path = model_path

        preprocessing_info = {
            "cleaner": "src.preprocessing.cleaner.preprocess_for_ml",
            "lowercase": True,
            "strip_urls": True,
            "strip_mentions": True,
            "strip_punctuation": True,
            "stopword_removal": True,
            "demo_only": self.demo_only,
        }
        with open(os.path.join(save_dir, "preprocessing.json"), "w", encoding="utf-8") as f:
            json.dump(preprocessing_info, f, indent=4)

        if self.metadata:
            with open(os.path.join(save_dir, "metadata.json"), "w", encoding="utf-8") as f:
                json.dump(self.metadata, f, indent=4)

    def load(self, model_dir: Optional[str] = None):
        load_dir = model_dir or self.model_dir or "models/sentiment"
        model_path = os.path.join(load_dir, "pipeline.joblib")

        self.model_dir = load_dir
        if os.path.exists(model_path):
            self.pipeline = joblib.load(model_path)
            self.model_path = model_path
            meta_path = os.path.join(load_dir, "metadata.json")
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
                self.demo_only = bool(self.metadata.get("demo_only", False))
            self.version = "tfidf_demo_only" if self.demo_only else "tfidf"
        else:
            self.pipeline = None
            self.model_path = None
            self.metadata = {}
            self.version = "unknown"

    def artifacts_available(self) -> bool:
        return bool(self.model_dir and Path(self.model_dir, "pipeline.joblib").exists())

    def is_loaded(self) -> bool:
        return self.pipeline is not None
