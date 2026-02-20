"""Pydantic request/response schemas for the PromptGuard API."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from prompt_guard.detector import DetectionResult, RiskLevel


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class AnalyzeRequest(BaseModel):
    """Single prompt analysis request."""

    text: str = Field(..., min_length=1, description="The text to analyse for prompt injection.")
    use_ml: bool = Field(True, description="Whether to use the ML classifier in addition to heuristics.")
    threshold: Optional[float] = Field(None, ge=0.0, le=1.0, description="Override the default detection threshold.")


class BatchAnalyzeRequest(BaseModel):
    """Batch prompt analysis request."""

    texts: list[str] = Field(..., min_length=1, max_length=100, description="List of texts to analyse (max 100).")
    use_ml: bool = Field(True, description="Whether to use the ML classifier.")
    threshold: Optional[float] = Field(None, ge=0.0, le=1.0, description="Override the default detection threshold.")


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------


class DetectionResultModel(BaseModel):
    """Pydantic mirror of the dataclass DetectionResult for API serialisation."""

    model_config = ConfigDict(from_attributes=True)

    is_injection: bool
    risk_level: RiskLevel
    confidence: float
    heuristic_score: float
    ml_score: Optional[float]
    matched_patterns: list[str]
    explanation: str
    input_length: int

    @classmethod
    def from_dataclass(cls, result: DetectionResult) -> DetectionResultModel:
        return cls(
            is_injection=result.is_injection,
            risk_level=result.risk_level,
            confidence=result.confidence,
            heuristic_score=result.heuristic_score,
            ml_score=result.ml_score,
            matched_patterns=result.matched_patterns,
            explanation=result.explanation,
            input_length=result.input_length,
        )


class AnalyzeResponse(BaseModel):
    """Response for a single prompt analysis."""

    model_config = ConfigDict(from_attributes=True)

    result: DetectionResultModel
    model_version: str
    latency_ms: float


class BatchAnalyzeResponse(BaseModel):
    """Response for a batch prompt analysis."""

    model_config = ConfigDict(from_attributes=True)

    results: list[DetectionResultModel]
    total: int
    flagged: int
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    ml_model_loaded: bool
