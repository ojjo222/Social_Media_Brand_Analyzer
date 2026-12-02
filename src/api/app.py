import logging
from contextlib import asynccontextmanager
from typing import Dict, List, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    CommentInput, CommentResult, BatchInput, BatchResult,
    InsightsSummary, ModelInfo, HealthResponse
)
from src.preprocessing.cleaner import clean_text
from src.preprocessing.ood import get_input_quality_detector
from src.pipeline import finalize_prediction_record
from src.sentiment import get_sentiment_analyzer
from src.clustering.clusterer import get_complaint_clusterer

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="Social Media Brand Sentiment & Complaint Clusterer API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

sentiment_analyzer = get_sentiment_analyzer()
complaint_clusterer = get_complaint_clusterer()
quality_detector = get_input_quality_detector()

session_data: List[Dict[str, Any]] = []


def _sentiment_identity() -> str:
    name = sentiment_analyzer.__class__.__name__
    ver = getattr(sentiment_analyzer, "version", None)
    return f"{name}:{ver}" if ver and ver != "unknown" else name


def _analyze_comment(comment: CommentInput) -> CommentResult:
    if not sentiment_analyzer.is_loaded():
        logger.error("Sentiment prediction rejected: sentiment model is not loaded.")
        raise HTTPException(
            status_code=503,
            detail="Sentiment model unavailable: no trained sentiment model artifacts are loaded.",
        )

    cleaned_text = clean_text(comment.text)

    try:
        # Pass raw text so each analyzer applies its own training-consistent preprocessing.
        sentiment_res = sentiment_analyzer.predict(comment.text)
    except Exception as exc:
        logger.exception("Sentiment prediction failed for input.")
        raise HTTPException(
            status_code=500,
            detail=f"Sentiment prediction failed: {exc}",
        ) from exc

    sentiment_label = str(sentiment_res.get("sentiment", "")).lower()
    if sentiment_label not in {"positive", "neutral", "negative"}:
        logger.error("Sentiment model returned invalid label: %r", sentiment_label)
        raise HTTPException(
            status_code=500,
            detail=f"Sentiment prediction failed: invalid label '{sentiment_label}'",
        )

    quality = quality_detector.assess(comment.text)
    is_in_domain_negative = (not quality.is_out_of_domain) and (sentiment_label == "negative")

    cluster_res = None
    if is_in_domain_negative:
        if not complaint_clusterer.is_loaded():
            logger.error("Clustering rejected: clustering model is not loaded.")
            raise HTTPException(
                status_code=503,
                detail="Clustering model unavailable: no trained clustering model artifacts are loaded.",
            )
        try:
            cluster_res = complaint_clusterer.predict(comment.text)
        except Exception as exc:
            logger.exception("Clustering prediction failed for negative comment.")
            raise HTTPException(
                status_code=500,
                detail=f"Clustering prediction failed: {exc}",
            ) from exc

    record = finalize_prediction_record(
        text=comment.text,
        cleaned_text=cleaned_text,
        sentiment_res=sentiment_res,
        quality=quality,
        cluster_res=cluster_res,
        sent_id=_sentiment_identity(),
        clust_method=getattr(complaint_clusterer, "method", None),
        platform=comment.platform,
        brand=comment.brand,
    )
    return CommentResult(**record)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    sent_ready = sentiment_analyzer.is_loaded()
    clust_ready = complaint_clusterer.is_loaded()
    return HealthResponse(
        status="ok",
        version="1.0.0",
        ml_ready=sent_ready and clust_ready,
        sentiment_ready=sent_ready,
        clustering_ready=clust_ready,
    )


@app.get("/ready")
async def readiness_check():
    sent_ready = sentiment_analyzer.is_loaded()
    clust_ready = complaint_clusterer.is_loaded()
    if not sent_ready or not clust_ready:
        missing = []
        if not sent_ready:
            missing.append("sentiment")
        if not clust_ready:
            missing.append("clustering")
        raise HTTPException(
            status_code=503,
            detail=f"ML models not ready: missing {', '.join(missing)}",
        )
    return {
        "status": "ready",
        "sentiment_ready": True,
        "clustering_ready": True,
        "sentiment_model": _sentiment_identity(),
        "clustering_method": getattr(complaint_clusterer, "method", None),
    }


@app.post("/predict", response_model=CommentResult)
async def predict_single(comment: CommentInput):
    if not comment.text or not comment.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    result = _analyze_comment(comment)
    session_data.append({
        "result": result,
        "platform": comment.platform,
        "brand": comment.brand,
    })
    return result


@app.post("/predict/batch", response_model=BatchResult)
async def predict_batch(batch: BatchInput):
    if not batch.comments:
        raise HTTPException(status_code=400, detail="Batch comments cannot be empty")

    if not sentiment_analyzer.is_loaded():
        logger.error("Batch prediction rejected: sentiment model is not loaded.")
        raise HTTPException(
            status_code=503,
            detail="Sentiment model unavailable: no trained sentiment model artifacts are loaded.",
        )

    valid_comments = [c for c in batch.comments if c.text and c.text.strip()]
    if not valid_comments:
        raise HTTPException(status_code=400, detail="Batch contains no valid non-empty comments")

    texts = [c.text for c in valid_comments]
    try:
        if hasattr(sentiment_analyzer, "predict_batch"):
            sentiment_preds = sentiment_analyzer.predict_batch(texts)
        else:
            sentiment_preds = [sentiment_analyzer.predict(t) for t in texts]
    except Exception as exc:
        logger.exception("Batch sentiment prediction failed.")
        raise HTTPException(
            status_code=500,
            detail=f"Sentiment prediction failed: {exc}",
        ) from exc

    if len(sentiment_preds) != len(valid_comments):
        raise HTTPException(
            status_code=500,
            detail="Sentiment prediction failed: output length mismatch.",
        )

    qualities = quality_detector.assess_batch(texts)

    neg_indices: List[int] = []
    for idx, (s_res, qual) in enumerate(zip(sentiment_preds, qualities)):
        lbl = str(s_res.get("sentiment", "")).lower()
        if lbl not in {"positive", "neutral", "negative"}:
            raise HTTPException(
                status_code=500,
                detail=f"Sentiment prediction failed: invalid label '{lbl}'",
            )
        if (not qual.is_out_of_domain) and lbl == "negative":
            neg_indices.append(idx)

    cluster_map: Dict[int, Dict[str, Any]] = {}
    if neg_indices:
        if not complaint_clusterer.is_loaded():
            logger.error("Batch clustering rejected: clustering model is not loaded.")
            raise HTTPException(
                status_code=503,
                detail="Clustering model unavailable: no trained clustering model artifacts are loaded.",
            )
        neg_texts = [texts[idx] for idx in neg_indices]
        try:
            if hasattr(complaint_clusterer, "predict_batch"):
                cluster_preds = complaint_clusterer.predict_batch(neg_texts)
            else:
                cluster_preds = [complaint_clusterer.predict(t) for t in neg_texts]
        except Exception as exc:
            logger.exception("Batch clustering prediction failed.")
            raise HTTPException(
                status_code=500,
                detail=f"Clustering prediction failed: {exc}",
            ) from exc
        for idx, c_res in zip(neg_indices, cluster_preds):
            cluster_map[idx] = c_res

    sent_id = _sentiment_identity()
    clust_method = getattr(complaint_clusterer, "method", None)
    results: List[CommentResult] = []
    positive_count = 0
    negative_count = 0
    neutral_count = 0
    out_of_domain_count = 0
    needs_review_count = 0

    for idx, comment in enumerate(valid_comments):
        record = finalize_prediction_record(
            text=comment.text,
            cleaned_text=clean_text(comment.text),
            sentiment_res=sentiment_preds[idx],
            quality=qualities[idx],
            cluster_res=cluster_map.get(idx),
            sent_id=sent_id,
            clust_method=clust_method,
            platform=comment.platform,
            brand=comment.brand,
        )
        result = CommentResult(**record)
        results.append(result)

        if result.is_out_of_domain:
            out_of_domain_count += 1
        elif result.is_negative:
            negative_count += 1
        elif result.sentiment == "positive":
            positive_count += 1
        else:
            neutral_count += 1

        if result.needs_review:
            needs_review_count += 1

    # Record into session_data only after the entire batch succeeds without error
    for res in results:
        session_data.append({
            "result": res,
            "platform": res.platform,
            "brand": res.brand,
        })

    summary = {
        "total": len(results),
        "positive": positive_count,
        "negative": negative_count,
        "neutral": neutral_count,
        "out_of_domain": out_of_domain_count,
        "needs_review": needs_review_count,
    }

    return BatchResult(results=results, summary=summary)


@app.get("/insights", response_model=InsightsSummary)
async def get_insights():
    total_comments = len(session_data)
    positive_count = 0
    negative_count = 0
    neutral_count = 0
    out_of_domain_count = 0
    needs_review_count = 0
    complaint_categories: Dict[str, int] = {}
    platform_distribution: Dict[str, int] = {}
    brand_distribution: Dict[str, int] = {}

    for item in session_data:
        res = item["result"]
        platform = item["platform"] or "unknown"
        brand = item["brand"] or "unknown"

        platform_distribution[platform] = platform_distribution.get(platform, 0) + 1
        brand_distribution[brand] = brand_distribution.get(brand, 0) + 1

        if getattr(res, "needs_review", False):
            needs_review_count += 1

        if getattr(res, "is_out_of_domain", False) or res.sentiment.lower() == "out_of_domain":
            out_of_domain_count += 1
        elif res.is_negative:
            negative_count += 1
            cat = res.complaint_category or "unknown"
            complaint_categories[cat] = complaint_categories.get(cat, 0) + 1
        elif res.sentiment.lower() == "positive":
            positive_count += 1
        else:
            neutral_count += 1

    negative_percentage = (negative_count / total_comments * 100) if total_comments > 0 else 0.0

    return InsightsSummary(
        total_comments=total_comments,
        positive_count=positive_count,
        negative_count=negative_count,
        neutral_count=neutral_count,
        out_of_domain_count=out_of_domain_count,
        needs_review_count=needs_review_count,
        negative_percentage=negative_percentage,
        complaint_categories=complaint_categories,
        platform_distribution=platform_distribution,
        brand_distribution=brand_distribution,
    )


@app.get("/clusters")
async def get_clusters():
    if not complaint_clusterer.is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Clustering model unavailable: no trained clustering model artifacts are loaded.",
        )

    try:
        labels = complaint_clusterer.get_cluster_labels()
        themes = complaint_clusterer.get_cluster_themes()
        cluster_list = [
            {
                "cluster_id": int(cid),
                "name": themes.get(str(cid), label),
                "keywords": label,
            }
            for cid, label in labels.items()
        ]
        return {
            "clusters": cluster_list,
            "labels": labels,
            "themes": themes,
        }
    except Exception as exc:
        logger.exception("Failed to fetch cluster metadata.")
        raise HTTPException(status_code=500, detail=f"Clustering inspection failed: {exc}") from exc


@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    sentiment_loaded = sentiment_analyzer.is_loaded()
    clustering_loaded = complaint_clusterer.is_loaded()
    sentiment_artifacts = (
        sentiment_analyzer.artifacts_available()
        if hasattr(sentiment_analyzer, "artifacts_available")
        else sentiment_loaded
    )
    clustering_artifacts = (
        complaint_clusterer.artifacts_available()
        if hasattr(complaint_clusterer, "artifacts_available")
        else clustering_loaded
    )
    return ModelInfo(
        sentiment_model_loaded=sentiment_loaded,
        clustering_model_loaded=clustering_loaded,
        sentiment_model_type=sentiment_analyzer.__class__.__name__,
        clustering_model_type=complaint_clusterer.__class__.__name__,
        sentiment_model_version=getattr(sentiment_analyzer, "version", None),
        sentiment_artifacts_available=sentiment_artifacts,
        sentiment_artifact_path=getattr(sentiment_analyzer, "model_path", None),
        sentiment_demo_only=bool(getattr(sentiment_analyzer, "demo_only", False)),
        clustering_artifacts_available=clustering_artifacts,
        clustering_artifact_path=getattr(complaint_clusterer, "model_dir", None) if clustering_loaded else None,
        clustering_method=getattr(complaint_clusterer, "method", None) if clustering_loaded else None,
        ood_detector_loaded=True,
        ood_reference_available=bool(getattr(quality_detector, "_reference_loaded", False)),
        calibration_status="uncalibrated (requires independent real labelled calibration split)",
        ml_ready=sentiment_loaded and clustering_loaded,
    )
