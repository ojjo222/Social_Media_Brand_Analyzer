from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class CommentInput(BaseModel):
    text: str
    platform: Optional[str] = None
    brand: Optional[str] = None

class CommentResult(BaseModel):
    original_text: str
    cleaned_text: str
    sentiment: str
    sentiment_confidence: float
    raw_sentiment: Optional[str] = None
    raw_confidence: Optional[float] = None
    confidence_margin: Optional[float] = None
    is_negative: bool
    input_status: str = "valid"
    is_out_of_domain: bool = False
    needs_review: bool = False
    review_reasons: List[str] = Field(default_factory=list)
    domain_similarity: Optional[float] = None
    complaint_cluster: Optional[int] = None
    complaint_category: Optional[str] = None
    cluster_similarity: Optional[float] = None
    clustering_status: Optional[str] = None
    platform: Optional[str] = None
    brand: Optional[str] = None
    sentiment_model: Optional[str] = None
    clustering_method: Optional[str] = None

class BatchInput(BaseModel):
    comments: List[CommentInput]

class BatchResult(BaseModel):
    results: List[CommentResult]
    summary: Dict[str, Any]

class InsightsSummary(BaseModel):
    total_comments: int
    positive_count: int
    negative_count: int
    neutral_count: int
    out_of_domain_count: int = 0
    needs_review_count: int = 0
    negative_percentage: float
    complaint_categories: Dict[str, int]
    platform_distribution: Dict[str, int]
    brand_distribution: Dict[str, int]

class ModelInfo(BaseModel):
    sentiment_model_loaded: bool
    clustering_model_loaded: bool
    sentiment_model_type: str
    clustering_model_type: str
    sentiment_model_version: Optional[str] = None
    sentiment_artifacts_available: bool = False
    sentiment_artifact_path: Optional[str] = None
    sentiment_demo_only: bool = False
    clustering_artifacts_available: bool = False
    clustering_artifact_path: Optional[str] = None
    clustering_method: Optional[str] = None
    ood_detector_loaded: bool = False
    ood_reference_available: bool = False
    calibration_status: str = "uncalibrated"
    ml_ready: bool = False

class HealthResponse(BaseModel):
    status: str
    version: str
    ml_ready: bool = False
    sentiment_ready: bool = False
    clustering_ready: bool = False
