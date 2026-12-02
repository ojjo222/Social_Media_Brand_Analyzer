import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch
from src.clustering.clusterer import ComplaintClusterer, _clean_for_embedding, get_complaint_clusterer
from src.preprocessing.cleaner import clean_text_for_clustering
from scripts.export_clustered_complaints import export_clustered


TRAIN_TEXTS = [
    "My order never arrived",
    "Package delivery was delayed",
    "App crashes on login",
    "Login button does not respond",
    "Refund not processed",
    "Money not returned to account",
    "Customer support never replies",
    "No response from support team",
    "Charged extra fees",
    "Overcharged on my bill",
    "Tracking info not updated",
    "Billing error on invoice",
]


def _trained_tfidf_clusterer(n_clusters=3):
    clusterer = ComplaintClusterer(model_dir="__unloaded__")
    clusterer.train(TRAIN_TEXTS, n_clusters=n_clusters)
    return clusterer


@pytest.mark.unit
def test_clusterer_loaded():
    clusterer = _trained_tfidf_clusterer()
    assert clusterer.is_loaded() is True
    assert clusterer.method == "tfidf_kmeans"
    assert len(clusterer.get_cluster_labels()) > 0
    assert len(clusterer.get_cluster_themes()) > 0


@pytest.mark.unit
def test_clusterer_predict_single():
    clusterer = _trained_tfidf_clusterer()
    res = clusterer.predict("Still waiting for my refund after 2 weeks, where is my money?")
    assert "cluster_id" in res
    assert isinstance(res["cluster_id"], int)
    assert "cluster_label" in res
    assert "complaint_category" in res
    assert len(res["complaint_category"]) > 0


@pytest.mark.unit
def test_clusterer_predict_batch():
    clusterer = _trained_tfidf_clusterer()
    texts = [
        "Delivery was 5 days late!",
        "Charged twice on my credit card",
        "App keeps crashing on checkout page",
    ]
    results = clusterer.predict_batch(texts)
    assert len(results) == 3
    for r in results:
        assert "cluster_id" in r
        assert "complaint_category" in r
        assert isinstance(r["cluster_id"], int)


@pytest.mark.unit
def test_clusterer_edge_cases():
    clusterer = _trained_tfidf_clusterer()
    res_empty = clusterer.predict("")
    assert "cluster_id" in res_empty

    res_short = clusterer.predict("broken")
    assert "cluster_id" in res_short

    res_unknown = clusterer.predict("xyzabc random words 98765")
    assert "cluster_id" in res_unknown


@pytest.mark.unit
def test_clusterer_unloaded_error():
    clusterer = ComplaintClusterer(model_dir="non_existent_clustering_dir_123")
    assert clusterer.is_loaded() is False
    assert clusterer.artifacts_available() is False
    with pytest.raises(RuntimeError):
        clusterer.predict("Some complaint")
    with pytest.raises(RuntimeError):
        clusterer.predict_batch(["Some complaint"])


@pytest.mark.unit
def test_brand_independent_cleaning_features():
    t1 = "Check https://example.com @Amazon package arrived damaged on twitter"
    t2 = "Check https://other.org @Zomato package arrived damaged on reddit"
    assert clean_text_for_clustering(t1) == clean_text_for_clustering(t2)
    assert _clean_for_embedding(t1) == _clean_for_embedding(t2)

    clusterer = _trained_tfidf_clusterer(n_clusters=3)
    p1 = clusterer.predict("My order from @Amazon never arrived!")
    p2 = clusterer.predict("My order from @Flipkart never arrived!")
    assert p1["cluster_id"] == p2["cluster_id"]


@pytest.mark.unit
def test_tfidf_save_and_reload(tmp_path):
    clusterer = _trained_tfidf_clusterer(n_clusters=3)
    save_dir = str(tmp_path / "tfidf_model")
    clusterer.save(save_dir)

    reloaded = ComplaintClusterer(model_dir=save_dir)
    assert reloaded.is_loaded() is True
    assert reloaded.artifacts_available() is True
    assert reloaded.method == "tfidf_kmeans"
    assert reloaded.predict("Refund not processed") == clusterer.predict("Refund not processed")


FAKE_TEXTS = [
    "My order never arrived from Amazon",
    "Package delivery was delayed by Zomato",
    "App crashes on login in PhonePe",
    "Login button does not respond on Paytm",
    "Refund not processed by Flipkart",
    "Money not returned to account from Swiggy",
    "Customer support never replies at Amazon",
    "No response from support team at Zomato",
    "Charged extra fees by PhonePe",
    "Overcharged on my bill at Flipkart",
]


def _make_normalized_embeddings(n, dim=384, seed=42):
    rng = np.random.default_rng(seed)
    arr = rng.random((n, dim)).astype(np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


@pytest.mark.unit
@patch("src.clustering.clusterer.embedding_generator")
def test_embedding_save_reload_and_predict_batch(mock_gen, tmp_path):
    mock_gen.encode.return_value = _make_normalized_embeddings(len(FAKE_TEXTS))
    clusterer = ComplaintClusterer(model_dir="__unloaded__")
    clusterer.train_embeddings(FAKE_TEXTS, n_clusters=3)
    assert clusterer.vectorizer is None
    assert clusterer.method == "embedding_kmeans"

    # Verify brand stripping happened before encode()
    encoded_inputs = mock_gen.encode.call_args[0][0]
    for s in encoded_inputs:
        for brand in ["amazon", "zomato", "phonepe", "paytm", "flipkart", "swiggy"]:
            assert brand not in s.lower()

    save_dir = str(tmp_path / "emb_model")
    clusterer.save(save_dir)

    reloaded = ComplaintClusterer(model_dir=save_dir)
    assert reloaded.is_loaded() is True
    assert reloaded.vectorizer is None
    assert reloaded.method == "embedding_kmeans"

    mock_gen.encode.return_value = _make_normalized_embeddings(4, seed=99)
    batch_res = reloaded.predict_batch(FAKE_TEXTS[:4])
    assert len(batch_res) == 4
    for r in batch_res:
        assert "cluster_id" in r
        assert "complaint_category" in r


@pytest.mark.unit
@patch("src.clustering.clusterer.embedding_generator")
def test_train_embeddings_too_few_samples_raises(mock_gen):
    mock_gen.encode.return_value = _make_normalized_embeddings(2)
    clusterer = ComplaintClusterer(model_dir="__unloaded__")
    with pytest.raises(ValueError):
        clusterer.train_embeddings(["text1", "text2"], n_clusters=5)


@pytest.mark.unit
@patch("src.clustering.clusterer.embedding_generator")
def test_dbscan_prediction_and_reload(mock_gen, tmp_path):
    # Two clear tight clusters so DBSCAN finds core samples
    base_a = np.ones((5, 8), dtype=np.float32)
    base_a = base_a / np.linalg.norm(base_a, axis=1, keepdims=True)
    base_b = np.eye(5, 8, dtype=np.float32)
    base_b[:, 0] = -1.0
    base_b = base_b / np.linalg.norm(base_b, axis=1, keepdims=True)
    train_embs = np.vstack([base_a, base_b])

    mock_gen.encode.return_value = train_embs
    clusterer = ComplaintClusterer(model_dir="__unloaded__")
    clusterer.train_dbscan(FAKE_TEXTS, eps=0.3, min_samples=2)
    assert clusterer.method == "embedding_dbscan"
    assert clusterer.dbscan_core_embeddings is not None

    save_dir = str(tmp_path / "dbscan_model")
    clusterer.save(save_dir)
    reloaded = ComplaintClusterer(model_dir=save_dir)
    assert reloaded.is_loaded() is True
    assert reloaded.method == "embedding_dbscan"

    # Ensure fit_predict is NEVER called during inference
    with patch.object(reloaded.kmeans, "fit_predict", side_effect=AssertionError("fit_predict must not be called!")):
        mock_gen.encode.return_value = base_a[:1]
        res_in = reloaded.predict("Order never arrived")
        assert res_in["cluster_id"] >= 0

        # Far orthogonal vector should be classified as noise (-1)
        outlier = np.zeros((1, 8), dtype=np.float32)
        outlier[0, -1] = 1.0
        mock_gen.encode.return_value = outlier
        res_out = reloaded.predict("Completely unrelated vector")
        assert res_out["cluster_id"] == -1
        assert res_out["complaint_category"] == "Outlier / Uncategorized"

        mock_gen.encode.return_value = np.vstack([base_a[:1], outlier])
        batch_res = reloaded.predict_batch(["Order never arrived", "Completely unrelated"])
        assert len(batch_res) == 2
        assert batch_res[0]["cluster_id"] >= 0
        assert batch_res[1]["cluster_id"] == -1


@pytest.mark.unit
@patch("src.clustering.clusterer.embedding_generator")
def test_train_dbscan_empty_raises(mock_gen):
    clusterer = ComplaintClusterer(model_dir="__unloaded__")
    with pytest.raises(ValueError):
        clusterer.train_dbscan([], eps=0.5, min_samples=5)


@pytest.mark.unit
def test_export_clustered_filters_negative_only(tmp_path):
    in_csv = tmp_path / "mixed.csv"
    out_csv = tmp_path / "clustered.csv"
    df = pd.DataFrame({
        "platform": ["twitter"] * 8,
        "brand": ["Amazon", "Flipkart", "Swiggy", "Zomato", "PhonePe", "Paytm", "Amazon", "Flipkart"],
        "text": [
            "Love this service!",
            "What time does delivery start?",
            "My order is 3 days late",
            "Package never arrived",
            "App keeps crashing on pay",
            "Login error on app",
            "Refund not processed yet",
            "Money not returned to bank",
        ],
        "sentiment": [
            "positive", "neutral",
            "negative", "negative", "negative", "negative", "negative", "negative",
        ],
    })
    df.to_csv(in_csv, index=False)

    exported = export_clustered(str(in_csv), str(out_csv), method="tfidf", n_clusters=3)
    assert len(exported) == 6
    assert (exported["sentiment"].str.lower() == "negative").all()
    assert "complaint_cluster" in exported.columns
    assert "complaint_category" in exported.columns


@pytest.mark.model
def test_saved_clustering_model_loads_and_predicts():
    clusterer = ComplaintClusterer(model_dir="models/clustering")
    assert clusterer.is_loaded() is True
    assert clusterer.artifacts_available() is True

    p_amazon = clusterer.predict("App keeps crashing constantly when I try to pay on Amazon")
    p_zomato = clusterer.predict("App keeps crashing constantly when I try to pay on Zomato")
    assert p_amazon["cluster_id"] == p_zomato["cluster_id"]
    assert p_amazon["complaint_category"] == "App & Technical Bugs"

    batch = clusterer.predict_batch([
        "Still waiting for my pending refund after 3 weeks",
        "Customer support representative closed my ticket without resolving",
        "xyzabc random words 98765",
    ])
    assert len(batch) == 3
    assert batch[0]["complaint_category"] == "Refund Issues"
    assert batch[1]["complaint_category"] == "Customer Support"
    assert batch[2]["cluster_id"] == -1
    assert batch[2]["uncertain"] is True
    assert batch[2]["complaint_category"] == "Uncategorized / Low Confidence"


@pytest.mark.model
def test_modular_clustering_methods_load_via_factory():
    for method in ["embedding_kmeans", "tfidf_kmeans", "embedding_dbscan"]:
        cl = get_complaint_clusterer(method=method)
        assert cl.is_loaded() is True
        assert cl.method == method
        res = cl.predict("Charged twice on my credit card and invoice is wrong")
        assert "cluster_id" in res
        assert "complaint_category" in res


@pytest.mark.integration
def test_integration_real_model_end_to_end(tmp_path):
    texts = [
        "My order from Amazon is 5 days late",
        "Package from Zomato never arrived",
        "PhonePe app crashes on checkout",
        "Login button does not respond on Paytm",
        "Refund not processed yet by Flipkart",
        "Money not returned by Swiggy",
        "Customer support silent at Amazon",
        "No agent replied to my ticket at Zomato",
        "Charged extra fees by PhonePe",
        "Overcharged on bill by Flipkart",
    ]
    clusterer = ComplaintClusterer(model_dir="__unloaded__")
    clusterer.train_embeddings(texts, n_clusters=3)
    save_dir = str(tmp_path / "real_emb")
    clusterer.save(save_dir)

    reloaded = ComplaintClusterer(model_dir=save_dir)
    assert reloaded.is_loaded() is True
    r1 = reloaded.predict("My order from Amazon is 5 days late")
    r2 = reloaded.predict("My order from Paytm is 5 days late")
    assert r1["cluster_id"] == r2["cluster_id"]
    assert isinstance(r1["cluster_id"], int)
    assert "complaint_category" in r1

