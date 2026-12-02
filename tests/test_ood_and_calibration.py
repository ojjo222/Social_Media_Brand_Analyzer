import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.app import app, session_data
from src.clustering.clusterer import ComplaintClusterer
from src.pipeline import Pipeline
from src.preprocessing.ood import InputQualityDetector, assess_prediction_reliability
from src.sentiment.calibration import TemperatureScaler, compute_brier_score, compute_ece

client = TestClient(app)


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_text,expected_reason",
    [
        ("xyzabc qqq 98765", "gibberish_or_unintelligible"),
        ("asdfghjkl qwertyuiop zxcvbnm", "gibberish_or_unintelligible"),
        ("1234567890", "numbers_or_timestamps_only"),
        ("2026-12-02T14:32:01Z 192.168.1.1", "numbers_or_timestamps_only"),
        ("SELECT * FROM users WHERE id = 1;", "sql_statement"),
        ("def calc_total(items): return sum(items)", "source_code_or_structured_data"),
        ('{"status": 200, "error": null}', "source_code_or_structured_data"),
        ("!!!!????...---", "punctuation_only"),
        ("https://example.com/item @Amazon", "url_or_handle_only"),
        ("यह एक परीक्षण संदेश है", "unsupported_language_or_script"),
        ("Hola este producto es muy malo gracias", "unsupported_language_likely"),
        ("x", "too_short_uninformative"),
    ],
)
def test_ood_detector_structural_rejections(bad_text, expected_reason):
    detector = InputQualityDetector(use_embeddings=False)
    res = detector.assess(bad_text)
    assert res.is_out_of_domain is True
    assert res.is_valid is False
    assert res.needs_review is True
    assert res.input_status == "out_of_domain"
    assert expected_reason in res.reasons


@pytest.mark.unit
@pytest.mark.parametrize(
    "valid_text",
    [
        "Good",
        "Bad",
        "Not working",
        "ok",
        "Delivery is delayed by 5 days and customer care ignored me.",
        "I absolutely love this product! Fast shipping.",
        "What is the return window for electronics?",
    ],
)
def test_ood_detector_preserves_valid_short_and_normal_comments(valid_text):
    detector = InputQualityDetector(use_embeddings=False)
    res = detector.assess(valid_text)
    assert res.is_out_of_domain is False
    assert res.is_valid is True
    assert res.input_status == "valid"


@pytest.mark.model
def test_ood_detector_embedding_irrelevant_topic():
    detector = InputQualityDetector(use_embeddings=True)
    res_irrel = detector.assess("Mitochondria is the powerhouse of the cell in eukaryotic biology.")
    assert res_irrel.is_out_of_domain is True
    assert "out_of_domain_embedding" in res_irrel.reasons

    res_valid = detector.assess("My @Flipkart order arrived broken and support refused a refund.")
    assert res_valid.is_out_of_domain is False


@pytest.mark.unit
def test_pipeline_blocks_ood_from_clustering_and_preserves_raw():
    class FakeSent:
        version = "fake"

        def is_loaded(self):
            return True

        def predict(self, text):
            # Simulate dangerous false negative high-conf prediction on SQL/OOD
            return {"sentiment": "negative", "confidence": 0.96, "margin": 0.92}

    class ForbiddenClusterer:
        method = "fake_kmeans"

        def is_loaded(self):
            return True

        def predict(self, text):
            raise AssertionError("OOD text must never reach clustering!")

    pipe = Pipeline(
        sentiment_analyzer=FakeSent(),
        clusterer=ForbiddenClusterer(),
        quality_detector=InputQualityDetector(use_embeddings=False),
    )
    out = pipe.process_comment("SELECT * FROM users WHERE id = 1;")
    assert out["sentiment"] == "out_of_domain"
    assert out["is_out_of_domain"] is True
    assert out["is_negative"] is False
    assert out["needs_review"] is True
    assert out["raw_sentiment"] == "negative"
    assert out["raw_confidence"] == pytest.approx(0.96)
    assert out["complaint_cluster"] is None
    assert out["clustering_status"] == "skipped_out_of_domain"


@pytest.mark.unit
def test_reliability_triage_flags_low_margin_and_possible_sarcasm():
    det = InputQualityDetector(use_embeddings=False)
    q = det.assess("Oh wonderful, Flipkart delivered an empty box, best service ever!")
    rel = assess_prediction_reliability(
        text="Oh wonderful, Flipkart delivered an empty box, best service ever!",
        quality=q,
        raw_sentiment="positive",
        raw_confidence=0.99,
        margin=0.98,
    )
    assert rel["needs_review"] is True
    assert "possible_sarcasm_or_irony" in rel["review_reasons"]


@pytest.mark.unit
def test_calibration_metrics_and_leakage_guard():
    rng = np.random.default_rng(42)
    logits = rng.normal(0.0, 2.5, size=(120, 3))
    y_true = np.argmax(logits + rng.normal(0.0, 0.8, size=(120, 3)), axis=1)

    scaler = TemperatureScaler()
    with pytest.raises(ValueError, match="validation.csv"):
        scaler.fit(logits, y_true, split_name="validation.csv")
    with pytest.raises(ValueError, match="test.csv"):
        scaler.fit(logits, y_true, split_name="test.csv")

    t = scaler.fit(logits, y_true, split_name="independent_real_cal_v1")
    assert 0.1 < t < 15.0
    raw_probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    raw_probs /= raw_probs.sum(axis=1, keepdims=True)
    cal_probs = scaler.transform_probs(logits)

    raw_ece = compute_ece(raw_probs, y_true)
    cal_ece = compute_ece(cal_probs, y_true)
    assert 0.0 <= raw_ece["ece"] <= 1.0
    assert 0.0 <= cal_ece["brier_score"] <= 2.0
    assert compute_brier_score(cal_probs, y_true) == pytest.approx(cal_ece["brier_score"])


@pytest.mark.model
def test_api_ood_and_short_valid_handling():
    session_data.clear()
    r_ood = client.post("/predict", json={"text": "SELECT * FROM orders WHERE id = 42;"})
    assert r_ood.status_code == 200
    d_ood = r_ood.json()
    assert d_ood["sentiment"] == "out_of_domain"
    assert d_ood["is_out_of_domain"] is True
    assert d_ood["is_negative"] is False
    assert d_ood["needs_review"] is True
    assert d_ood["raw_sentiment"] in {"positive", "neutral", "negative"}
    assert d_ood["complaint_cluster"] is None
    assert d_ood["clustering_status"] == "skipped_out_of_domain"

    r_good = client.post("/predict", json={"text": "Good"})
    assert r_good.status_code == 200
    d_good = r_good.json()
    assert d_good["is_out_of_domain"] is False
    assert d_good["sentiment"] == "positive"

    r_ins = client.get("/insights")
    assert r_ins.status_code == 200
    ins = r_ins.json()
    assert ins["out_of_domain_count"] == 1
    assert ins["positive_count"] == 1
    assert ins["neutral_count"] == 0
