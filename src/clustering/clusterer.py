import os
import re
import json
import joblib
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.cluster import KMeans, DBSCAN

from src.clustering.embeddings import embedding_generator
from src.preprocessing.cleaner import (
    clean_text_for_clustering,
    DEFAULT_BRAND_PLATFORM_STOPWORDS,
)

DEFAULT_BRAND_STOPWORDS = set(DEFAULT_BRAND_PLATFORM_STOPWORDS)

THEME_KEYWORDS = {
    "Delivery Problems": [
        "delivery", "late", "tracking", "delivered", "order", "package",
        "delayed", "delay", "driver", "shipping", "arrived", "wait", "waited", "days",
    ],
    "Customer Support": [
        "customer", "support", "service", "hold", "bot", "human", "agent",
        "reply", "representative", "ticket", "unresponsive", "phone", "help", "rude",
    ],
    "Billing & Overcharging": [
        "charged", "overcharged", "twice", "billing", "fee", "fees", "invoice",
        "renew", "unauthorized", "duplicate", "deducted", "payment", "tax", "bill",
    ],
    "Refund Issues": [
        "refund", "money", "bank", "reflecting", "return", "returned",
        "pending", "rejected", "processed", "claim", "scam", "fraudulent",
    ],
    "App & Technical Bugs": [
        "app", "crash", "crashing", "bug", "buggy", "login", "log", "checkout",
        "error", "website", "pay", "freeze", "freezes", "glitchy", "respond",
        "buttons", "cart", "search",
    ],
    "Product Quality": [
        "quality", "broken", "cold", "stale", "packaging", "item", "food",
        "damaged", "defective", "counterfeit", "spoiled", "fake", "cheap",
        "crushed", "leaking",
    ],
}

_BRAND_MENTION_URL_RE = re.compile(r"https?://\S+|@\w+|#")


def _clean_for_embedding(text: str) -> str:
    """Strip URLs, @mentions, hashtags, and brand/platform names while keeping semantic phrasing."""
    if not isinstance(text, str):
        return ""
    cleaned = _BRAND_MENTION_URL_RE.sub(" ", text)
    brand_pattern = re.compile(
        r"\b(" + "|".join(re.escape(b) for b in sorted(DEFAULT_BRAND_STOPWORDS)) + r")\b",
        flags=re.IGNORECASE,
    )
    cleaned = brand_pattern.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def infer_theme_category(keywords: str) -> str:
    tokens = set(keywords.lower().split())
    best_theme = None
    max_matches = 0
    for theme, kw_list in THEME_KEYWORDS.items():
        matches = sum(1 for kw in kw_list if kw in tokens or any(kw in t for t in tokens))
        if matches > max_matches:
            max_matches = matches
            best_theme = theme
    return best_theme if best_theme else keywords.title()


def _extract_distinct_keywords(terms, scores, top_n: int = 5) -> str:
    """Pick top_n distinct single/bigram terms without repeating overlapping words."""
    chosen: List[str] = []
    seen_words = set()
    for idx in scores.argsort()[::-1]:
        term = str(terms[idx])
        words = set(term.split())
        if words.issubset(seen_words):
            continue
        chosen.append(term)
        seen_words.update(words)
        if len(chosen) >= top_n:
            break
    return " ".join(chosen)


class ComplaintClusterer:
    def __init__(self, model_dir: str = "models/clustering"):
        self.model_dir = model_dir
        self.method: Optional[str] = None
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.kmeans: Optional[object] = None
        self.cluster_labels: Dict[str, str] = {}
        self.cluster_themes: Dict[str, str] = {}
        self.dbscan_eps: float = 0.5
        self.dbscan_core_embeddings: Optional[np.ndarray] = None
        self.dbscan_core_labels: Optional[np.ndarray] = None

        has_model = os.path.exists(os.path.join(model_dir, "kmeans.joblib"))
        has_labels = os.path.exists(os.path.join(model_dir, "cluster_labels.json"))
        has_vec_or_meta = (
            os.path.exists(os.path.join(model_dir, "vectorizer.joblib"))
            or os.path.exists(os.path.join(model_dir, "clustering_metadata.json"))
        )
        if has_model and has_labels and has_vec_or_meta:
            self.load(model_dir)

    def artifacts_available(self) -> bool:
        base = Path(self.model_dir)
        return (base / "kmeans.joblib").exists() and (base / "cluster_labels.json").exists()

    def train(self, texts: List[str], n_clusters: int = 6):
        if not texts or len(texts) < n_clusters:
            raise ValueError(f"Texts list must contain at least {n_clusters} samples.")

        self.method = "tfidf_kmeans"
        self.dbscan_core_embeddings = None
        self.dbscan_core_labels = None

        processed = [clean_text_for_clustering(t) for t in texts]
        combined_stops = list(ENGLISH_STOP_WORDS.union(DEFAULT_BRAND_STOPWORDS))

        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words=combined_stops,
        )
        X = self.vectorizer.fit_transform(processed)
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.kmeans.fit(X)
        self._generate_cluster_labels(n_clusters)

    def _generate_cluster_labels(self, n_clusters: int, top_n: int = 5):
        terms = self.vectorizer.get_feature_names_out()
        centroids = self.kmeans.cluster_centers_
        self.cluster_labels = {}
        self.cluster_themes = {}

        for i in range(n_clusters):
            keywords = _extract_distinct_keywords(terms, centroids[i], top_n=top_n) or f"cluster_{i}"
            self.cluster_labels[str(i)] = keywords
            self.cluster_themes[str(i)] = infer_theme_category(keywords)

    def _generate_embedding_cluster_labels(
        self,
        cleaned_texts: List[str],
        cluster_ids: List[int],
        label_ids: List[int],
        top_n: int = 5,
    ):
        self.cluster_labels = {}
        self.cluster_themes = {}
        combined_stops = list(ENGLISH_STOP_WORDS.union(DEFAULT_BRAND_STOPWORDS))
        for cid in label_ids:
            c_texts = [cleaned_texts[idx] for idx, lbl in enumerate(cluster_ids) if lbl == cid]
            if c_texts:
                try:
                    c_vec = TfidfVectorizer(
                        max_features=50,
                        stop_words=combined_stops,
                        ngram_range=(1, 2),
                    )
                    X = c_vec.fit_transform(c_texts)
                    mean_scores = X.mean(axis=0).A1
                    terms = c_vec.get_feature_names_out()
                    keywords = _extract_distinct_keywords(terms, mean_scores, top_n=top_n)
                except Exception:
                    keywords = f"cluster_{cid}"
            else:
                keywords = f"cluster_{cid}"
            if not keywords.strip():
                keywords = f"cluster_{cid}"
            self.cluster_labels[str(cid)] = keywords
            self.cluster_themes[str(cid)] = infer_theme_category(keywords)

    @staticmethod
    def _encode_cleaned(texts: List[str]) -> tuple[List[str], np.ndarray]:
        cleaned = [_clean_for_embedding(t) for t in texts]
        non_empty = [c if c else "empty" for c in cleaned]
        emb = embedding_generator.encode(non_empty)
        return cleaned, np.asarray(emb, dtype=np.float32)

    def train_embeddings(self, texts: List[str], n_clusters: int = 6):
        if not texts or len(texts) < n_clusters:
            raise ValueError(f"Texts list must contain at least {n_clusters} samples.")
        self.method = "embedding_kmeans"
        self.vectorizer = None
        self.dbscan_core_embeddings = None
        self.dbscan_core_labels = None

        cleaned, emb = self._encode_cleaned(texts)
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_ids = self.kmeans.fit_predict(emb)
        self._generate_embedding_cluster_labels(
            cleaned,
            cluster_ids.tolist(),
            list(range(n_clusters)),
        )

    def train_dbscan(self, texts: List[str], eps: float = 0.5, min_samples: int = 5):
        if not texts:
            raise ValueError("Texts list must not be empty.")
        self.method = "embedding_dbscan"
        self.vectorizer = None
        self.dbscan_eps = float(eps)

        cleaned, emb = self._encode_cleaned(texts)
        self.kmeans = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
        cluster_ids = self.kmeans.fit_predict(emb)

        core_idx = getattr(self.kmeans, "core_sample_indices_", np.array([], dtype=int))
        if len(core_idx) > 0:
            self.dbscan_core_embeddings = emb[core_idx]
            self.dbscan_core_labels = cluster_ids[core_idx]
        else:
            self.dbscan_core_embeddings = np.empty((0, emb.shape[1]), dtype=np.float32)
            self.dbscan_core_labels = np.empty((0,), dtype=int)

        unique_labels = sorted([int(lbl) for lbl in set(cluster_ids) if lbl != -1])
        self._generate_embedding_cluster_labels(cleaned, cluster_ids.tolist(), unique_labels)
        self.cluster_labels["-1"] = "noise"
        self.cluster_themes["-1"] = "Outlier / Uncategorized"

    def _predict_dbscan_batch(self, emb: np.ndarray) -> List[int]:
        if self.dbscan_core_embeddings is None or len(self.dbscan_core_embeddings) == 0:
            return [-1] * len(emb)
        # Cosine distance on L2-normalized embeddings (normalize defensively)
        q_norm = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        c_norm = self.dbscan_core_embeddings / np.maximum(
            np.linalg.norm(self.dbscan_core_embeddings, axis=1, keepdims=True), 1e-12
        )
        cos_sim = np.clip(q_norm @ c_norm.T, -1.0, 1.0)
        cos_dist = 1.0 - cos_sim
        nearest_idx = np.argmin(cos_dist, axis=1)
        nearest_dist = cos_dist[np.arange(len(emb)), nearest_idx]
        out: List[int] = []
        for idx, dist in zip(nearest_idx, nearest_dist):
            if float(dist) <= self.dbscan_eps:
                out.append(int(self.dbscan_core_labels[idx]))
            else:
                out.append(-1)
        return out

    def _format_prediction(
        self,
        cluster_id: int,
        similarity: Optional[float] = None,
        uncertain_reason: Optional[str] = None,
        category_margin: Optional[float] = None,
    ) -> Dict:
        cid_str = str(cluster_id)
        if cluster_id == -1:
            is_dbscan = self.method == "embedding_dbscan"
            result = {
                "cluster_id": -1,
                "cluster_label": self.cluster_labels.get("-1", "noise") if is_dbscan else "unassigned",
                "complaint_category": (
                    self.cluster_themes.get("-1", "Outlier / Uncategorized")
                    if is_dbscan
                    else "Uncategorized / Low Confidence"
                ),
                "uncertain": True,
            }
        else:
            result = {
                "cluster_id": cluster_id,
                "cluster_label": self.cluster_labels.get(cid_str, cid_str),
                "complaint_category": self.cluster_themes.get(
                    cid_str, self.cluster_labels.get(cid_str, cid_str)
                ),
                "uncertain": False,
            }
        if similarity is not None:
            result["similarity"] = round(float(similarity), 4)
        if category_margin is not None:
            result["category_margin"] = round(float(category_margin), 4)
        if uncertain_reason:
            result["uncertain_reason"] = uncertain_reason
        return result

    def predict_embeddings(self, text: str) -> dict:
        return self.predict_batch_embeddings([text])[0]

    def predict_batch_embeddings(
        self,
        texts: List[str],
        min_similarity: float = 0.27,
        min_category_margin: float = 0.025,
    ) -> list:
        if not self.is_loaded():
            raise RuntimeError("Clustering model is not loaded or trained.")
        if not texts:
            return []
        cleaned, emb = self._encode_cleaned(texts)
        if self.method == "embedding_dbscan" or isinstance(self.kmeans, DBSCAN):
            cluster_ids = self._predict_dbscan_batch(emb)
            return [
                self._format_prediction(
                    int(cid),
                    uncertain_reason="outside_dbscan_eps" if cid == -1 else None,
                )
                for cid in cluster_ids
            ]

        centers = self.kmeans.cluster_centers_
        emb_norm = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        c_norm = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
        sims = np.clip(emb_norm @ c_norm.T, -1.0, 1.0)
        raw_ids = np.argmax(sims, axis=1).tolist()

        n_clusters = sims.shape[1]
        cluster_themes = [
            self.cluster_themes.get(str(c), self.cluster_labels.get(str(c), str(c)))
            for c in range(n_clusters)
        ]

        results = []
        for idx, cid in enumerate(raw_ids):
            if not cleaned[idx]:
                results.append(self._format_prediction(-1, similarity=0.0, uncertain_reason="empty_after_cleaning"))
                continue
            sim = float(sims[idx, int(cid)])
            top_theme = cluster_themes[int(cid)]
            other_theme_sims = [
                float(sims[idx, c_i])
                for c_i in range(n_clusters)
                if cluster_themes[c_i] != top_theme
            ]
            cat_margin = (sim - max(other_theme_sims)) if other_theme_sims else sim

            if sim < min_similarity:
                results.append(
                    self._format_prediction(
                        -1,
                        similarity=sim,
                        category_margin=cat_margin,
                        uncertain_reason="low_centroid_similarity",
                    )
                )
            elif sim < 0.40 and other_theme_sims and cat_margin < min_category_margin:
                results.append(
                    self._format_prediction(
                        -1,
                        similarity=sim,
                        category_margin=cat_margin,
                        uncertain_reason="ambiguous_category_margin",
                    )
                )
            else:
                results.append(self._format_prediction(int(cid), similarity=sim, category_margin=cat_margin))
        return results

    def predict(self, text: str) -> dict:
        if not self.is_loaded():
            raise RuntimeError("Clustering model is not loaded or trained.")
        if self.vectorizer is not None:
            return self.predict_batch([text])[0]
        return self.predict_embeddings(text)

    def predict_batch(self, texts: List[str]) -> list:
        if not self.is_loaded():
            raise RuntimeError("Clustering model is not loaded or trained.")
        if not texts:
            return []
        if self.vectorizer is not None:
            processed = [clean_text_for_clustering(t) for t in texts]
            X = self.vectorizer.transform(processed)
            cluster_ids = self.kmeans.predict(X)
            results = []
            for idx, cid in enumerate(cluster_ids):
                if not processed[idx] or X[idx].nnz == 0:
                    results.append(self._format_prediction(-1, similarity=0.0, uncertain_reason="no_known_terms"))
                else:
                    results.append(self._format_prediction(int(cid)))
            return results
        return self.predict_batch_embeddings(texts)

    def get_cluster_labels(self) -> dict:
        return self.cluster_labels

    def get_cluster_themes(self) -> dict:
        return self.cluster_themes

    def save(self, model_dir: Optional[str] = None):
        if not self.is_loaded():
            raise RuntimeError("No model to save.")
        dir_to_save = model_dir or self.model_dir
        os.makedirs(dir_to_save, exist_ok=True)
        self.model_dir = dir_to_save

        vec_file = os.path.join(dir_to_save, "vectorizer.joblib")
        if self.vectorizer is not None:
            joblib.dump(self.vectorizer, vec_file)
        elif os.path.exists(vec_file):
            os.remove(vec_file)

        joblib.dump(self.kmeans, os.path.join(dir_to_save, "kmeans.joblib"))

        with open(os.path.join(dir_to_save, "cluster_labels.json"), "w", encoding="utf-8") as f:
            json.dump(self.cluster_labels, f, indent=4)
        with open(os.path.join(dir_to_save, "cluster_themes.json"), "w", encoding="utf-8") as f:
            json.dump(self.cluster_themes, f, indent=4)

        method = self.method or (
            "tfidf_kmeans" if self.vectorizer is not None
            else ("embedding_dbscan" if isinstance(self.kmeans, DBSCAN) else "embedding_kmeans")
        )
        metadata = {
            "method": method,
            "brand_stopwords": sorted(DEFAULT_BRAND_STOPWORDS),
            "n_clusters": len([k for k in self.cluster_labels if k != "-1"]),
        }
        with open(os.path.join(dir_to_save, "clustering_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)

        if method == "embedding_dbscan":
            joblib.dump(
                {
                    "eps": self.dbscan_eps,
                    "core_embeddings": self.dbscan_core_embeddings,
                    "core_labels": self.dbscan_core_labels,
                },
                os.path.join(dir_to_save, "dbscan_state.joblib"),
            )

    def load(self, model_dir: Optional[str] = None):
        dir_to_load = model_dir or self.model_dir
        self.model_dir = dir_to_load
        self.vectorizer = None
        self.kmeans = None
        self.method = None
        self.cluster_labels = {}
        self.cluster_themes = {}
        self.dbscan_core_embeddings = None
        self.dbscan_core_labels = None

        model_file = os.path.join(dir_to_load, "kmeans.joblib")
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"Clustering model file not found: {model_file}")

        self.kmeans = joblib.load(model_file)

        vec_file = os.path.join(dir_to_load, "vectorizer.joblib")
        if os.path.exists(vec_file):
            self.vectorizer = joblib.load(vec_file)

        meta_file = os.path.join(dir_to_load, "clustering_metadata.json")
        if os.path.exists(meta_file):
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.method = meta.get("method")
        else:
            self.method = (
                "tfidf_kmeans" if self.vectorizer is not None
                else ("embedding_dbscan" if isinstance(self.kmeans, DBSCAN) else "embedding_kmeans")
            )

        dbscan_file = os.path.join(dir_to_load, "dbscan_state.joblib")
        if os.path.exists(dbscan_file):
            state = joblib.load(dbscan_file)
            self.dbscan_eps = float(state.get("eps", 0.5))
            self.dbscan_core_embeddings = state.get("core_embeddings")
            self.dbscan_core_labels = state.get("core_labels")

        labels_file = os.path.join(dir_to_load, "cluster_labels.json")
        if os.path.exists(labels_file):
            with open(labels_file, "r", encoding="utf-8") as f:
                self.cluster_labels = json.load(f)

        themes_file = os.path.join(dir_to_load, "cluster_themes.json")
        if os.path.exists(themes_file):
            with open(themes_file, "r", encoding="utf-8") as f:
                self.cluster_themes = json.load(f)
        else:
            self.cluster_themes = {
                cid: ("Outlier / Uncategorized" if cid == "-1" else infer_theme_category(label))
                for cid, label in self.cluster_labels.items()
            }

    def is_loaded(self) -> bool:
        return self.kmeans is not None


CLUSTERING_ALIASES = {
    "tfidf": "tfidf_kmeans",
    "tfidf_kmeans": "tfidf_kmeans",
    "kmeans": "embedding_kmeans",
    "embeddings": "embedding_kmeans",
    "embedding_kmeans": "embedding_kmeans",
    "dbscan": "embedding_dbscan",
    "embedding_dbscan": "embedding_dbscan",
}


def get_complaint_clusterer(
    method: Optional[str] = None,
    model_dir: Optional[str] = None,
    strict: bool = False,
) -> ComplaintClusterer:
    """Resolve and load the configured ComplaintClusterer without silently training."""
    from src.config import settings

    raw_method = (method or getattr(settings, "CLUSTERING_METHOD", "embedding_kmeans")).lower()
    if raw_method not in CLUSTERING_ALIASES:
        raise ValueError(
            f"Unsupported clustering method '{raw_method}'. "
            f"Choose from {sorted(set(CLUSTERING_ALIASES.values()))}."
        )
    target_method = CLUSTERING_ALIASES[raw_method]
    base_dir = model_dir or getattr(settings, "CLUSTERING_MODEL_DIR", "models/clustering")

    candidates = [base_dir] if model_dir else [os.path.join(base_dir, target_method), base_dir]
    for candidate in candidates:
        clusterer = ComplaintClusterer(model_dir=candidate)
        if clusterer.is_loaded() and (method is None and model_dir is None or clusterer.method == target_method or os.path.basename(candidate) == target_method):
            if clusterer.method == target_method or model_dir is not None:
                return clusterer

    # Fallback: if base_dir has any valid loaded clustering model and caller did not pin an explicit directory
    if not strict and model_dir is None:
        base_clusterer = ComplaintClusterer(model_dir=base_dir)
        if base_clusterer.is_loaded():
            return base_clusterer

    if strict:
        raise FileNotFoundError(
            f"No trained clustering artifacts found for method '{target_method}' in {candidates}."
        )
    return ComplaintClusterer(model_dir=candidates[0])
