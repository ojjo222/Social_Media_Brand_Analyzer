import pytest
from src.sentiment.factory import get_sentiment_analyzer
from src.sentiment.analyzer import SentimentAnalyzer
from src.sentiment.distilbert_analyzer import DistilBertSentimentAnalyzer

_V1_AVAILABLE = DistilBertSentimentAnalyzer(model_dir="models/distilbert/gfg_distilbert_sentiment").is_loaded()
_V2_AVAILABLE = DistilBertSentimentAnalyzer(model_dir="models/distilbert/gfg_distilbert_sentiment_v2").is_loaded()


@pytest.mark.skipif(not _V2_AVAILABLE, reason="DistilBERT v2 artifacts not present locally")
@pytest.mark.integration
def test_factory_returns_distilbert_v2_by_default():
    analyzer = get_sentiment_analyzer("distilbert")
    assert isinstance(analyzer, DistilBertSentimentAnalyzer)
    assert analyzer.is_loaded() is True
    assert analyzer.version == "v2"
    assert "gfg_distilbert_sentiment_v2" in analyzer.model_path


@pytest.mark.skipif(not _V1_AVAILABLE, reason="DistilBERT v1 artifacts not present locally")
@pytest.mark.integration
def test_factory_returns_distilbert_v1_explicit():
    analyzer = get_sentiment_analyzer("distilbert_v1")
    assert isinstance(analyzer, DistilBertSentimentAnalyzer)
    assert analyzer.is_loaded() is True
    assert analyzer.version == "v1"
    assert "gfg_distilbert_sentiment" in analyzer.model_path


@pytest.mark.skipif(not _V2_AVAILABLE, reason="DistilBERT v2 artifacts not present locally")
@pytest.mark.integration
def test_factory_returns_distilbert_v2_explicit():
    analyzer = get_sentiment_analyzer("distilbert_v2")
    assert isinstance(analyzer, DistilBertSentimentAnalyzer)
    assert analyzer.is_loaded() is True
    assert analyzer.version == "v2"


@pytest.mark.model
def test_factory_returns_tfidf_explicit():
    analyzer = get_sentiment_analyzer("tfidf")
    assert isinstance(analyzer, SentimentAnalyzer)
    assert analyzer.is_loaded() is True


@pytest.mark.model
def test_factory_fallback_on_invalid_distilbert_path():
    analyzer = get_sentiment_analyzer("distilbert", model_dir="non_existent_folder_abc123")
    assert isinstance(analyzer, SentimentAnalyzer)
    assert analyzer.is_loaded() is True


@pytest.mark.unit
def test_factory_does_not_silently_switch_to_untrained_fallback():
    analyzer = get_sentiment_analyzer(
        "distilbert",
        model_dir="non_existent_distilbert_123",
        fallback_model_dir="non_existent_tfidf_123",
    )
    assert isinstance(analyzer, DistilBertSentimentAnalyzer)
    assert analyzer.is_loaded() is False

    with pytest.raises(FileNotFoundError):
        get_sentiment_analyzer(
            "distilbert",
            model_dir="non_existent_distilbert_123",
            fallback_model_dir="non_existent_tfidf_123",
            strict=True,
        )


@pytest.mark.unit
def test_factory_missing_tfidf_strict_raises():
    with pytest.raises(FileNotFoundError):
        get_sentiment_analyzer("tfidf", model_dir="non_existent_tfidf_123", strict=True)


@pytest.mark.model
def test_factory_analyzers_interface_uniformity():
    tfidf = get_sentiment_analyzer("tfidf")
    analyzers = [tfidf]
    if _V2_AVAILABLE:
        analyzers.append(get_sentiment_analyzer("distilbert_v2"))
    if _V1_AVAILABLE:
        analyzers.append(get_sentiment_analyzer("distilbert_v1"))

    text = "The product arrived broken and customer support was rude."
    batch_texts = ["Great experience!", "Awful delay and bad packaging."]

    for analyzer in analyzers:
        res = analyzer.predict(text)
        assert "sentiment" in res
        assert "confidence" in res
        assert res["sentiment"] in ["positive", "neutral", "negative"]
        assert 0.0 <= res["confidence"] <= 1.0

        b_res = analyzer.predict_batch(batch_texts)
        assert len(b_res) == 2
