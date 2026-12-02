import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from src.dashboard.app import (
    analyze_batch,
    analyze_single,
    build_batch_payload,
    extract_api_error,
    filter_negative_complaints,
    normalize_results_df,
)


@pytest.mark.unit
def test_build_batch_payload_handles_missing_platform_and_brand():
    df = pd.DataFrame({
        "text": ["Great service", "   ", "Order delayed", None],
        "platform": ["twitter", "reddit", np.nan, "facebook"],
        "brand": [np.nan, "Amazon", "Swiggy", "Paytm"],
    })
    payload = build_batch_payload(df)
    assert len(payload) == 2
    assert payload[0] == {"text": "Great service", "platform": "twitter"}
    assert payload[1] == {"text": "Order delayed", "brand": "Swiggy"}


@pytest.mark.unit
def test_filter_negative_complaints_excludes_positive_and_neutral():
    df = pd.DataFrame({
        "original_text": ["Love it", "What time?", "App crashed", "Damaged item"],
        "sentiment": ["positive", "neutral", "negative", "negative"],
        "complaint_category": ["Delivery Problems", "None", "App & Technical Bugs", None],
        "complaint_cluster": [1, None, 4, None],
    })
    complaints = filter_negative_complaints(df)
    assert len(complaints) == 1
    assert complaints.iloc[0]["original_text"] == "App crashed"


@pytest.mark.unit
def test_normalize_results_df_supports_legacy_cluster_column():
    df = pd.DataFrame({
        "comment": ["Late delivery", "Awesome"],
        "sentiment": ["Negative", "Positive"],
        "cluster": ["Delivery Problems", None],
    })
    norm = normalize_results_df(df)
    assert norm["original_text"].tolist() == ["Late delivery", "Awesome"]
    assert norm["complaint_category"].iloc[0] == "Delivery Problems"
    assert pd.isna(norm["complaint_category"].iloc[1])
    assert norm["is_negative"].tolist() == [True, False]


@pytest.mark.unit
def test_extract_api_error_parses_fastapi_detail():
    resp = MagicMock()
    resp.status_code = 503
    resp.json.return_value = {"detail": "Sentiment model unavailable"}
    assert extract_api_error(resp) == "HTTP 503: Sentiment model unavailable"


@pytest.mark.unit
@patch("src.dashboard.app.requests.post")
def test_dashboard_surfaces_backend_errors_without_false_success(mock_post):
    resp = MagicMock()
    resp.status_code = 503
    resp.json.return_value = {"detail": "Sentiment model unavailable: missing weights"}
    mock_post.return_value = resp

    res, err = analyze_single("Great product!")
    assert res is None
    assert "503" in err
    assert "Sentiment model unavailable" in err

    df = pd.DataFrame({"text": ["Great product!"]})
    batch_res, batch_err = analyze_batch(df)
    assert batch_res == []
    assert "503" in batch_err
    assert "Sentiment model unavailable" in batch_err


@pytest.mark.unit
def test_dashboard_normalizes_ood_and_needs_review_separation():
    df = pd.DataFrame({
        "original_text": ["Good service", "Ok", "xyzabc qqq", "App crashed"],
        "sentiment": ["positive", "neutral", "out_of_domain", "negative"],
        "is_out_of_domain": [False, False, True, False],
        "needs_review": [False, False, True, False],
        "complaint_category": [None, None, "ShouldBeIgnored", "App & Technical Bugs"],
        "complaint_cluster": [None, None, -1, 1],
    })
    norm = normalize_results_df(df)
    assert norm["input_status"].tolist() == ["valid", "valid", "out_of_domain", "valid"]
    complaints = filter_negative_complaints(norm)
    assert len(complaints) == 1
    assert complaints.iloc[0]["original_text"] == "App crashed"
