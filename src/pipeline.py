from src.preprocessing.cleaner import clean_text
from src.preprocessing.validator import validate_comment
from src.preprocessing.ood import (
    QualityAssessment,
    assess_prediction_reliability,
    get_input_quality_detector,
)
from src.sentiment import get_sentiment_analyzer
from src.clustering.clusterer import get_complaint_clusterer


def finalize_prediction_record(
    text: str,
    cleaned_text: str,
    sentiment_res: dict,
    quality: QualityAssessment,
    cluster_res: dict | None,
    sent_id: str,
    clust_method: str | None,
    platform: str | None = None,
    brand: str | None = None,
) -> dict:
    """Build a unified, reliability-annotated prediction dictionary."""
    raw_label = str(sentiment_res.get("sentiment", "neutral")).lower()
    raw_conf = float(sentiment_res.get("confidence", 0.0))
    margin = sentiment_res.get("margin")
    rel = assess_prediction_reliability(
        text=text,
        quality=quality,
        raw_sentiment=raw_label,
        raw_confidence=raw_conf,
        margin=margin,
    )

    is_negative = rel["is_negative"]
    review_reasons = list(rel["review_reasons"])
    needs_review = bool(rel["needs_review"])
    input_status = str(rel["input_status"])

    cluster_id = None
    category = None
    cluster_similarity = None
    if rel["is_out_of_domain"]:
        clustering_status = "skipped_out_of_domain"
    elif not is_negative:
        clustering_status = "skipped_non_negative"
    elif cluster_res is not None:
        cluster_id = cluster_res.get("cluster_id")
        category = cluster_res.get("complaint_category") or cluster_res.get("cluster_label")
        cluster_similarity = cluster_res.get("similarity")
        if cluster_res.get("uncertain"):
            clustering_status = "uncertain"
            needs_review = True
            input_status = "needs_review"
            u_reason = cluster_res.get("uncertain_reason") or "uncertain_complaint_cluster"
            if u_reason not in review_reasons:
                review_reasons.append(u_reason)
        else:
            clustering_status = "assigned"
    else:
        clustering_status = "unavailable"

    return {
        "original_text": text,
        "cleaned_text": cleaned_text,
        "sentiment": rel["sentiment"],
        "sentiment_confidence": raw_conf,
        "raw_sentiment": rel["raw_sentiment"],
        "raw_confidence": rel["raw_confidence"],
        "confidence_margin": rel["confidence_margin"],
        "is_negative": is_negative,
        "input_status": input_status,
        "is_out_of_domain": rel["is_out_of_domain"],
        "needs_review": needs_review,
        "review_reasons": review_reasons,
        "domain_similarity": rel["domain_similarity"],
        "complaint_cluster": cluster_id,
        "complaint_category": category,
        "cluster_similarity": cluster_similarity,
        "clustering_status": clustering_status,
        "platform": platform,
        "brand": brand,
        "sentiment_model": sent_id,
        "clustering_method": clust_method if is_negative else None,
    }


class Pipeline:
    def __init__(self, sentiment_analyzer=None, clusterer=None, quality_detector=None):
        self._sentiment_analyzer = sentiment_analyzer
        self._clusterer = clusterer
        self._quality_detector = quality_detector

    @property
    def sentiment_analyzer(self):
        if self._sentiment_analyzer is None:
            self._sentiment_analyzer = get_sentiment_analyzer()
        return self._sentiment_analyzer

    @property
    def clusterer(self):
        if self._clusterer is None:
            self._clusterer = get_complaint_clusterer()
        return self._clusterer

    @property
    def quality_detector(self):
        if self._quality_detector is None:
            self._quality_detector = get_input_quality_detector()
        return self._quality_detector

    def _sentiment_identity(self) -> str:
        name = self.sentiment_analyzer.__class__.__name__
        ver = getattr(self.sentiment_analyzer, "version", None)
        return f"{name}:{ver}" if ver and ver != "unknown" else name

    def process_comment(self, text, platform=None, brand=None):
        is_valid, msg = validate_comment({"text": text})
        if not is_valid:
            return {"error": msg}

        if not self.sentiment_analyzer.is_loaded():
            raise RuntimeError("Sentiment model is not loaded.")

        cleaned = clean_text(text)

        # Pass raw text so each analyzer applies its own training-consistent preprocessing
        sentiment_result = self.sentiment_analyzer.predict(text)
        quality = self.quality_detector.assess(text)
        raw_label = str(sentiment_result.get("sentiment", "neutral")).lower()
        is_in_domain_negative = (not quality.is_out_of_domain) and (raw_label == "negative")

        cluster_result = None
        if is_in_domain_negative:
            if not self.clusterer.is_loaded():
                raise RuntimeError("Clustering model is not loaded.")
            cluster_result = self.clusterer.predict(text)

        return finalize_prediction_record(
            text=text,
            cleaned_text=cleaned,
            sentiment_res=sentiment_result,
            quality=quality,
            cluster_res=cluster_result,
            sent_id=self._sentiment_identity(),
            clust_method=getattr(self.clusterer, "method", None),
            platform=platform,
            brand=brand,
        )

    def process_batch(self, comments, batch_size: int = 32):
        valid_items = []
        for comment in comments:
            text = comment.get("text", "")
            if isinstance(text, str) and text.strip():
                valid_items.append(comment)

        if not valid_items:
            return []

        if not self.sentiment_analyzer.is_loaded():
            raise RuntimeError("Sentiment model is not loaded.")

        texts = [c["text"] for c in valid_items]
        sent_preds = self.sentiment_analyzer.predict_batch(texts, batch_size=batch_size)
        qualities = self.quality_detector.assess_batch(texts)
        sent_id = self._sentiment_identity()

        neg_indices = [
            idx for idx, (pred, qual) in enumerate(zip(sent_preds, qualities))
            if (not qual.is_out_of_domain) and str(pred.get("sentiment", "")).lower() == "negative"
        ]
        cluster_preds = {}
        if neg_indices:
            if not self.clusterer.is_loaded():
                raise RuntimeError("Clustering model is not loaded.")
            neg_texts = [texts[idx] for idx in neg_indices]
            c_out = self.clusterer.predict_batch(neg_texts)
            for idx, c_res in zip(neg_indices, c_out):
                cluster_preds[idx] = c_res

        clust_method = getattr(self.clusterer, "method", None)
        results = []
        for idx, comment in enumerate(valid_items):
            text = comment["text"]
            results.append(
                finalize_prediction_record(
                    text=text,
                    cleaned_text=clean_text(text),
                    sentiment_res=sent_preds[idx],
                    quality=qualities[idx],
                    cluster_res=cluster_preds.get(idx),
                    sent_id=sent_id,
                    clust_method=clust_method,
                    platform=comment.get("platform"),
                    brand=comment.get("brand"),
                )
            )
        return results