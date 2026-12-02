import re
import html
import logging
from typing import Iterable, Optional
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

logger = logging.getLogger(__name__)

_STOP_WORDS = None
_LEMMATIZER = None

DEFAULT_BRAND_PLATFORM_STOPWORDS = frozenset({
    "amazon", "flipkart", "swiggy", "zomato", "phonepe", "paytm",
    "twitter", "instagram", "facebook", "reddit", "youtube", "yelp", "google",
})


def _get_stopwords() -> set[str]:
    global _STOP_WORDS
    if _STOP_WORDS is not None:
        return _STOP_WORDS
    try:
        from nltk.corpus import stopwords
        _STOP_WORDS = set(stopwords.words("english"))
    except (LookupError, OSError, PermissionError, ImportError) as exc:
        logger.warning(
            "NLTK stopwords unavailable (%s); falling back to sklearn ENGLISH_STOP_WORDS.",
            type(exc).__name__,
        )
        _STOP_WORDS = set(ENGLISH_STOP_WORDS)
    return _STOP_WORDS


def _get_lemmatizer():
    global _LEMMATIZER
    if _LEMMATIZER is not None:
        return _LEMMATIZER
    try:
        from nltk.stem import WordNetLemmatizer
        lem = WordNetLemmatizer()
        lem.lemmatize("test")
        _LEMMATIZER = lem
    except (LookupError, OSError, PermissionError, ImportError) as exc:
        logger.warning(
            "NLTK WordNet unavailable (%s); skipping lemmatization.",
            type(exc).__name__,
        )
        _LEMMATIZER = False
    return _LEMMATIZER


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_text_for_clustering(
    text: str,
    brand_stopwords: Optional[Iterable[str]] = None,
) -> str:
    """Clean text for complaint clustering by stripping URLs, @mentions, and brand/platform names."""
    cleaned = clean_text(text)
    if not cleaned:
        return ""
    stops = set(DEFAULT_BRAND_PLATFORM_STOPWORDS)
    if brand_stopwords is not None:
        stops.update(w.lower() for w in brand_stopwords)
    tokens = [tok for tok in cleaned.split() if tok not in stops]
    return " ".join(tokens)


def preprocess_for_ml(text):
    text = clean_text(text)
    if not text:
        return ""
    stop_words = _get_stopwords()
    lemmatizer = _get_lemmatizer()

    words = [w for w in text.split() if w not in stop_words]
    if lemmatizer:
        words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)


def clean_comments(comments):
    cleaned_comments = []
    for comment in comments:
        cleaned_comment = comment.copy()
        cleaned_text = clean_text(comment.get("text", ""))
        cleaned_comment["cleaned_text"] = cleaned_text
        cleaned_comments.append(cleaned_comment)
    return cleaned_comments