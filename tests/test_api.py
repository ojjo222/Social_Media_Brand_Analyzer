import pytest
from fastapi.testclient import TestClient
import src.api.app as api_module
from src.api.app import app, session_data
from src.sentiment.analyzer import SentimentAnalyzer
from src.clustering.clusterer import ComplaintClusterer

client = TestClient(app)


def setup_function():
    session_data.clear()


@pytest.mark.unit
def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data
    assert "ml_ready" in data
    assert "sentiment_ready" in data
    assert "clustering_ready" in data


@pytest.mark.model
def test_ready_endpoint_and_unavailable_state(monkeypatch):
    r_ready = client.get("/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["status"] == "ready"

    unloaded = SentimentAnalyzer(model_dir="non_existent_sentiment_dir_999")
    monkeypatch.setattr(api_module, "sentiment_analyzer", unloaded)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["ml_ready"] is False
    r_not_ready = client.get("/ready")
    assert r_not_ready.status_code == 503


@pytest.mark.model
def test_model_info_endpoint():
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment_model_loaded"] is True
    assert data["clustering_model_loaded"] is True
    assert data["sentiment_model_type"] == "DistilBertSentimentAnalyzer"
    assert data["sentiment_model_version"] == "v2"
    assert data["sentiment_demo_only"] is False
    assert data["sentiment_artifacts_available"] is True
    assert data["clustering_artifacts_available"] is True
    assert data["clustering_method"] == "embedding_kmeans"
    assert data["ml_ready"] is True


@pytest.mark.model
def test_clusters_endpoint():
    response = client.get("/clusters")
    assert response.status_code == 200
    data = response.json()
    assert "clusters" in data
    assert isinstance(data["clusters"], list)
    assert len(data["clusters"]) > 0


@pytest.mark.model
def test_predict_single_positive():
    payload = {
        "text": "Amazing experience with @Swiggy, super fast delivery!",
        "platform": "twitter",
        "brand": "Swiggy"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "positive"
    assert data["sentiment_confidence"] > 0.33
    assert data["is_negative"] is False
    assert data["complaint_cluster"] is None
    assert data["complaint_category"] is None
    assert data["platform"] == "twitter"
    assert data["brand"] == "Swiggy"


@pytest.mark.model
def test_predict_single_negative():
    payload = {
        "text": "The app keeps crashing when I try to pay! Fix this @PhonePe",
        "platform": "reddit",
        "brand": "PhonePe"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "negative"
    assert data["sentiment_confidence"] > 0.33
    assert data["is_negative"] is True
    assert data["complaint_cluster"] is not None
    assert data["complaint_category"] is not None


@pytest.mark.unit
def test_predict_single_empty_text():
    response = client.post("/predict", json={"text": "   "})
    assert response.status_code == 400


@pytest.mark.unit
def test_predict_single_missing_text():
    response = client.post("/predict", json={"platform": "twitter"})
    assert response.status_code == 422


@pytest.mark.model
def test_predict_batch():
    payload = {
        "comments": [
            {"text": "Love using this service, always reliable and fast!", "platform": "twitter", "brand": "Amazon"},
            {"text": "Order was 4 days late and damaged.", "platform": "instagram", "brand": "Flipkart"},
            {"text": "Just downloaded the app today.", "platform": "facebook", "brand": "Amazon"}
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "results" in data
    assert len(data["results"]) == 3
    for item in data["results"]:
        assert item["sentiment_confidence"] > 0.0
    assert data["results"][0]["sentiment"] == "positive"
    assert data["results"][1]["sentiment"] == "negative"
    assert data["results"][1]["complaint_cluster"] is not None
    assert data["results"][2]["sentiment"] == "neutral"
    assert "summary" in data
    assert data["summary"]["total"] == 3


@pytest.mark.unit
def test_predict_batch_empty():
    response = client.post("/predict/batch", json={"comments": []})
    assert response.status_code == 400


@pytest.mark.model
def test_insights_endpoint():
    client.post("/predict", json={"text": "Awesome service and super fast delivery!", "platform": "twitter", "brand": "Amazon"})
    client.post("/predict", json={"text": "Overcharged twice on invoice!", "platform": "reddit", "brand": "Swiggy"})

    response = client.get("/insights")
    assert response.status_code == 200
    data = response.json()
    assert data["total_comments"] == 2
    assert data["positive_count"] >= 1
    assert data["negative_count"] >= 1
    assert "complaint_categories" in data
    assert "platform_distribution" in data
    assert "brand_distribution" in data


@pytest.mark.unit
def test_api_sentiment_unavailable_returns_503(monkeypatch):
    unloaded = SentimentAnalyzer(model_dir="non_existent_sentiment_dir_999")
    monkeypatch.setattr(api_module, "sentiment_analyzer", unloaded)

    r_single = client.post("/predict", json={"text": "Great product!"})
    assert r_single.status_code == 503
    assert "Sentiment model unavailable" in r_single.json()["detail"]

    r_batch = client.post("/predict/batch", json={"comments": [{"text": "Great product!"}]})
    assert r_batch.status_code == 503
    assert "Sentiment model unavailable" in r_batch.json()["detail"]

    r_info = client.get("/model/info")
    assert r_info.status_code == 200
    assert r_info.json()["sentiment_model_loaded"] is False
    assert r_info.json()["sentiment_artifacts_available"] is False


@pytest.mark.unit
def test_api_clustering_unavailable_returns_503(monkeypatch):
    unloaded_cl = ComplaintClusterer(model_dir="non_existent_clustering_dir_999")
    monkeypatch.setattr(api_module, "complaint_clusterer", unloaded_cl)

    r_clusters = client.get("/clusters")
    assert r_clusters.status_code == 503
    assert "Clustering model unavailable" in r_clusters.json()["detail"]

    r_neg = client.post("/predict", json={"text": "Terrible service, worst delivery ever!"})
    assert r_neg.status_code == 503
    assert "Clustering model unavailable" in r_neg.json()["detail"]

    r_batch = client.post("/predict/batch", json={"comments": [{"text": "Terrible service, worst delivery ever!"}]})
    assert r_batch.status_code == 503
    assert "Clustering model unavailable" in r_batch.json()["detail"]


@pytest.mark.unit
def test_api_sentiment_prediction_failure_returns_500(monkeypatch):
    class BrokenSentiment:
        def is_loaded(self):
            return True

        def predict(self, text):
            raise RuntimeError("corrupt weights")

    monkeypatch.setattr(api_module, "sentiment_analyzer", BrokenSentiment())

    r_single = client.post("/predict", json={"text": "Hello world"})
    assert r_single.status_code == 500
    assert "Sentiment prediction failed" in r_single.json()["detail"]

    r_batch = client.post("/predict/batch", json={"comments": [{"text": "Hello world"}]})
    assert r_batch.status_code == 500
    assert "Sentiment prediction failed" in r_batch.json()["detail"]


@pytest.mark.unit
def test_api_clustering_prediction_failure_returns_500(monkeypatch):
    class BrokenClusterer:
        def is_loaded(self):
            return True

        def predict(self, text):
            raise RuntimeError("vectorization exploded")

    monkeypatch.setattr(api_module, "complaint_clusterer", BrokenClusterer())

    r_neg = client.post("/predict", json={"text": "Terrible service, worst delivery ever!"})
    assert r_neg.status_code == 500
    assert "Clustering prediction failed" in r_neg.json()["detail"]

    r_batch = client.post("/predict/batch", json={"comments": [{"text": "Terrible service, worst delivery ever!"}]})
    assert r_batch.status_code == 500
    assert "Clustering prediction failed" in r_batch.json()["detail"]
