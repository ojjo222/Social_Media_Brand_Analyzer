import os
import json
import pytest
from src.sentiment.analyzer import SentimentAnalyzer


@pytest.mark.model
def test_sentiment_analyzer_loaded():
    analyzer = SentimentAnalyzer()
    assert analyzer.is_loaded() is True
    assert analyzer.artifacts_available() is True
    assert analyzer.demo_only is True
    assert os.path.exists(os.path.join("models", "sentiment", "preprocessing.json"))
    with open(os.path.join("models", "sentiment", "metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)
    assert metrics["demo_only"] is True
    assert metrics["dataset"]["exact_text_overlap_per_fold"] == 0
    assert metrics["dataset"]["template_group_overlap_per_fold"] == 0


@pytest.mark.model
def test_sentiment_analyzer_predict_positive():
    analyzer = SentimentAnalyzer()
    res = analyzer.predict("Absolutely love using this service! It is amazing.")
    assert "sentiment" in res
    assert "confidence" in res
    assert res["sentiment"] == "positive"
    assert 0.0 < res["confidence"] <= 1.0


@pytest.mark.model
def test_sentiment_analyzer_predict_negative():
    analyzer = SentimentAnalyzer()
    res = analyzer.predict("Terrible experience. Worst customer support and late delivery.")
    assert res["sentiment"] == "negative"
    assert 0.0 < res["confidence"] <= 1.0


@pytest.mark.model
def test_sentiment_analyzer_predict_neutral():
    analyzer = SentimentAnalyzer()
    res = analyzer.predict("Just downloaded the app today.")
    assert res["sentiment"] == "neutral"
    assert 0.0 < res["confidence"] <= 1.0


@pytest.mark.model
def test_sentiment_analyzer_predict_batch():
    analyzer = SentimentAnalyzer()
    texts = [
        "Highly recommended! Five stars.",
        "Worst app ever, completely broken.",
        "Just downloaded the app today.",
    ]
    results = analyzer.predict_batch(texts)
    assert len(results) == 3
    assert results[0]["sentiment"] == "positive"
    assert results[1]["sentiment"] == "negative"
    assert results[2]["sentiment"] == "neutral"


@pytest.mark.model
def test_sentiment_analyzer_edge_cases():
    analyzer = SentimentAnalyzer()
    res_short = analyzer.predict("good")
    assert "sentiment" in res_short

    res_url = analyzer.predict("https://example.com #awesome @brand Great!")
    assert res_url["sentiment"] == "positive"

    res_empty = analyzer.predict("   ")
    assert res_empty["sentiment"] == "neutral"


@pytest.mark.unit
def test_sentiment_analyzer_untrained_error():
    analyzer = SentimentAnalyzer(model_dir="non_existent_dir_123")
    assert analyzer.is_loaded() is False
    assert analyzer.artifacts_available() is False
    with pytest.raises(RuntimeError):
        analyzer.predict("Test")
    with pytest.raises(RuntimeError):
        analyzer.predict_batch(["Test"])
