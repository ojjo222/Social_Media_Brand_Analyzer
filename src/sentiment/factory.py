import logging
from typing import Optional, Union
from src.config import settings
from src.sentiment.analyzer import SentimentAnalyzer
from src.sentiment.distilbert_analyzer import DistilBertSentimentAnalyzer

logger = logging.getLogger(__name__)

DISTILBERT_ALIASES = {"distilbert", "transformer", "bert", "distilbert_v2", "v2", "distilbert_v1", "v1"}
TFIDF_ALIASES = {"tfidf", "logistic_regression"}


def get_sentiment_analyzer(
    model_name: Optional[str] = None,
    model_dir: Optional[str] = None,
    device: Optional[str] = None,
    fallback_model_dir: str = "models/sentiment",
    strict: bool = False,
    allow_fallback: Optional[bool] = None,
) -> Union[DistilBertSentimentAnalyzer, SentimentAnalyzer]:
    selected = (model_name or getattr(settings, "SENTIMENT_MODEL", "distilbert")).lower()
    use_fallback = (
        getattr(settings, "ALLOW_SENTIMENT_FALLBACK", True)
        if allow_fallback is None
        else allow_fallback
    )

    if selected in DISTILBERT_ALIASES:
        if model_dir:
            candidate_dirs = [model_dir]
        elif selected in ["distilbert_v1", "v1"]:
            candidate_dirs = ["models/distilbert/gfg_distilbert_sentiment"]
        elif selected in ["distilbert_v2", "v2"]:
            candidate_dirs = ["models/distilbert/gfg_distilbert_sentiment_v2"]
        else:
            candidate_dirs = [
                "models/distilbert/gfg_distilbert_sentiment_v2",
                "models/distilbert/gfg_distilbert_sentiment",
                "models/distilbert",
            ]

        for target_dir in candidate_dirs:
            try:
                analyzer = DistilBertSentimentAnalyzer(model_dir=target_dir, device=device)
                if analyzer.is_loaded():
                    logger.info(
                        "Loaded DistilBERT analyzer from %s (version: %s)",
                        analyzer.model_path,
                        analyzer.version,
                    )
                    return analyzer
            except Exception as exc:
                logger.warning("Failed to initialize DistilBERT at %s (%s).", target_dir, exc)

        # Only fall back to TF-IDF if fallback is permitted AND a trained TF-IDF model exists on disk.
        if use_fallback:
            fallback = SentimentAnalyzer(model_dir=fallback_model_dir)
            if fallback.is_loaded():
                logger.warning(
                    "DistilBERT artifacts missing at %s; falling back to trained TF-IDF model at %s.",
                    candidate_dirs,
                    fallback_model_dir,
                )
                return fallback

        msg = (
            f"No trained DistilBERT artifacts found in {candidate_dirs}"
            + (f" and no trained TF-IDF fallback model found at '{fallback_model_dir}'." if use_fallback else " (TF-IDF fallback disabled).")
        )
        logger.error(msg)
        if strict:
            raise FileNotFoundError(msg)
        # Do not silently switch to an untrained TF-IDF fallback model; return the
        # requested analyzer in an explicit unloaded state.
        return DistilBertSentimentAnalyzer(model_dir=candidate_dirs[0], device=device)

    if selected in TFIDF_ALIASES:
        target_dir = model_dir or fallback_model_dir
        analyzer = SentimentAnalyzer(model_dir=target_dir)
        if not analyzer.is_loaded():
            msg = f"No trained TF-IDF sentiment model found at '{target_dir}'."
            logger.error(msg)
            if strict:
                raise FileNotFoundError(msg)
        return analyzer

    raise ValueError(f"Unsupported sentiment model '{selected}'. Choose from {sorted(DISTILBERT_ALIASES | TFIDF_ALIASES)}.")
