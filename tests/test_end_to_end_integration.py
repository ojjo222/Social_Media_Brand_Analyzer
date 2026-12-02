import pytest
from fastapi.testclient import TestClient

from src.api.app import app, session_data
from src.pipeline import Pipeline

client = TestClient(app)


def setup_function():
    session_data.clear()


@pytest.mark.integration
def test_end_to_end_core_and_edge_cases():
    info = client.get("/model/info").json()
    assert info["sentiment_model_loaded"] is True
    assert info["sentiment_model_type"] == "DistilBertSentimentAnalyzer"
    assert info["sentiment_model_version"] == "v2"
    assert info["clustering_model_loaded"] is True
    assert info["clustering_method"] == "embedding_kmeans"

    core_cases = [
        ("I absolutely love this product. The quality is excellent!", "positive", False),
        ("My order is delayed by five days and customer support is not responding.", "negative", True),
        ("What is the return policy for this product?", "neutral", False),
        ("Does anyone know how long standard delivery usually takes?", "neutral", False),
        ("Oh great, another broken delivery that showed up a week late, fantastic job!", "negative", True),
        ("Your @Amazon delivery driver threw my package in the rain", "negative", True),
        ("The mobile app keeps crashing on checkout with error 500", "negative", True),
    ]

    single_results = []
    for text, expected_sent, expected_neg in core_cases:
        resp = client.post("/predict", json={"text": text, "platform": "twitter", "brand": "Amazon"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["sentiment"] == expected_sent
        assert data["is_negative"] is expected_neg
        assert 0.5 <= data["sentiment_confidence"] <= 1.0
        assert data["sentiment_model"] == "DistilBertSentimentAnalyzer:v2"
        if expected_neg:
            assert data["complaint_cluster"] is not None
            assert data["complaint_category"] is not None
            assert data["clustering_method"] == "embedding_kmeans"
        else:
            assert data["complaint_cluster"] is None
            assert data["complaint_category"] is None
        single_results.append(data)

    # Verify technical bug lands in App & Technical Bugs
    assert single_results[-1]["complaint_category"] == "App & Technical Bugs"

    # Out-of-distribution input explicitly flagged and blocked from clustering while preserving raw prediction
    ood_resp = client.post("/predict", json={"text": "xyzabc qqq 98765"})
    assert ood_resp.status_code == 200
    ood_data = ood_resp.json()
    assert ood_data["sentiment"] == "out_of_domain"
    assert ood_data["is_out_of_domain"] is True
    assert ood_data["needs_review"] is True
    assert ood_data["raw_sentiment"] in {"positive", "neutral", "negative"}
    assert ood_data["complaint_cluster"] is None
    assert ood_data["clustering_status"] == "skipped_out_of_domain"

    # Batch prediction containing all three sentiment classes matches single predictions
    batch_payload = {
        "comments": [{"text": t, "platform": "twitter", "brand": "Amazon"} for t, _, _ in core_cases[:3]]
    }
    batch_resp = client.post("/predict/batch", json=batch_payload)
    assert batch_resp.status_code == 200
    bdata = batch_resp.json()
    assert bdata["summary"]["total"] == 3
    assert bdata["summary"]["positive"] == 1
    assert bdata["summary"]["negative"] == 1
    assert bdata["summary"]["neutral"] == 1
    assert bdata["summary"]["out_of_domain"] == 0
    for i in range(3):
        assert bdata["results"][i]["sentiment"] == single_results[i]["sentiment"]
        assert bdata["results"][i]["complaint_cluster"] == single_results[i]["complaint_cluster"]
        assert bdata["results"][i]["complaint_category"] == single_results[i]["complaint_category"]

    # Pipeline batch matches API results
    pipe = Pipeline()
    p_res = pipe.process_batch([{"text": t} for t, _, _ in core_cases[:3]])
    for i in range(3):
        assert p_res[i]["sentiment"] == single_results[i]["sentiment"]
        assert p_res[i]["complaint_cluster"] == single_results[i]["complaint_cluster"]
