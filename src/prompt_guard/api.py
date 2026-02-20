"""FastAPI application for PromptGuard — LLM Prompt Injection Detection API."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from prompt_guard import __version__
from prompt_guard.detector import DetectorConfig, PromptGuardDetector
from prompt_guard.models import (
    AnalyzeRequest,
    AnalyzeResponse,
    BatchAnalyzeRequest,
    BatchAnalyzeResponse,
    HealthResponse,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application lifespan — warm up models on startup
# ---------------------------------------------------------------------------

_detector: PromptGuardDetector | None = None


def get_detector() -> PromptGuardDetector:
    """Return the global detector instance."""
    if _detector is None:
        raise RuntimeError("Detector not initialised")
    return _detector


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _detector
    config = DetectorConfig()
    _detector = PromptGuardDetector(config)
    logger.info("Warming up PromptGuard detector …")
    try:
        _detector.warm_up()
    except Exception:
        logger.warning("ML model warm-up failed — running in heuristic-only mode")
    yield
    _detector = None


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="PromptGuard",
    description=(
        "Multi-layer LLM prompt injection detection API. "
        "Combines heuristic pattern matching with a fine-tuned transformer "
        "classifier to detect and score prompt injection attempts in real-time."
    ),
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    """Check service health and model status."""
    detector = get_detector()
    return HealthResponse(
        status="healthy",
        version=__version__,
        ml_model_loaded=detector.ml_loaded,
    )


@app.post("/analyze", response_model=AnalyzeResponse, tags=["detection"])
async def analyze_prompt(req: AnalyzeRequest) -> AnalyzeResponse:
    """Analyse a single prompt for injection attempts.

    Returns a detection result with confidence score, risk level,
    matched heuristic patterns, and ML classifier output.
    """
    detector = get_detector()
    start = time.perf_counter()

    result = detector.analyze(req.text, use_ml=req.use_ml, threshold=req.threshold)

    latency = (time.perf_counter() - start) * 1000
    return AnalyzeResponse(
        result=result,
        model_version=__version__,
        latency_ms=round(latency, 2),
    )


@app.post("/analyze/batch", response_model=BatchAnalyzeResponse, tags=["detection"])
async def analyze_batch(req: BatchAnalyzeRequest) -> BatchAnalyzeResponse:
    """Analyse a batch of prompts (up to 100) in a single request."""
    detector = get_detector()
    start = time.perf_counter()

    results = [
        detector.analyze(text, use_ml=req.use_ml, threshold=req.threshold)
        for text in req.texts
    ]

    latency = (time.perf_counter() - start) * 1000
    flagged = sum(1 for r in results if r.is_injection)

    return BatchAnalyzeResponse(
        results=results,
        total=len(results),
        flagged=flagged,
        model_version=__version__,
        latency_ms=round(latency, 2),
    )


# ---------------------------------------------------------------------------
# Entrypoint for ``uvicorn prompt_guard.api:app``
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run("prompt_guard.api:app", host="0.0.0.0", port=8000, reload=True)
