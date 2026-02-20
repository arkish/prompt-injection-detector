"""FastAPI middleware that intercepts requests and scans for prompt injection."""

from __future__ import annotations

import json
import logging
import time
from typing import Callable, Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from prompt_guard.detector import DetectorConfig, PromptGuardDetector
from prompt_guard.models import RiskLevel

logger = logging.getLogger(__name__)


class PromptGuardMiddleware(BaseHTTPMiddleware):
    """Drop-in FastAPI middleware that scans incoming request bodies for prompt injection.

    Usage::

        from fastapi import FastAPI
        from prompt_guard.middleware import PromptGuardMiddleware

        app = FastAPI()
        app.add_middleware(
            PromptGuardMiddleware,
            block_threshold=0.7,
            scan_fields=["prompt", "message", "text", "query", "input"],
        )

    Any request whose scanned fields exceed *block_threshold* will receive
    a ``400 Bad Request`` response with a JSON body describing the detection.
    Requests below the threshold pass through with an ``X-PromptGuard-Risk``
    header attached.
    """

    def __init__(
        self,
        app,
        *,
        block_threshold: float = 0.7,
        scan_fields: Optional[list[str]] = None,
        enable_ml: bool = True,
        detector_config: Optional[DetectorConfig] = None,
        excluded_paths: Optional[list[str]] = None,
    ) -> None:
        super().__init__(app)
        self.block_threshold = block_threshold
        self.scan_fields = scan_fields or ["prompt", "message", "text", "query", "input", "content"]
        self.excluded_paths = set(excluded_paths or ["/health", "/docs", "/openapi.json", "/redoc"])

        config = detector_config or DetectorConfig(enable_ml=enable_ml)
        self._detector = PromptGuardDetector(config)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Skip non-JSON methods and excluded paths
        if request.method in {"GET", "HEAD", "OPTIONS"} or request.url.path in self.excluded_paths:
            return await call_next(request)

        # Read and parse body
        body_bytes = await request.body()
        if not body_bytes:
            return await call_next(request)

        try:
            payload = json.loads(body_bytes)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return await call_next(request)

        # Extract text fields to scan
        texts_to_scan = self._extract_texts(payload)
        if not texts_to_scan:
            return await call_next(request)

        # Scan each field
        max_score = 0.0
        max_risk = RiskLevel.SAFE
        all_patterns: list[str] = []

        for text in texts_to_scan:
            result = self._detector.analyze(text, threshold=self.block_threshold)
            if result.confidence > max_score:
                max_score = result.confidence
                max_risk = result.risk_level
            all_patterns.extend(result.matched_patterns)

        # Block if above threshold
        if max_score >= self.block_threshold:
            logger.warning(
                "Blocked prompt injection attempt | path=%s risk=%s score=%.3f patterns=%s",
                request.url.path,
                max_risk.value,
                max_score,
                all_patterns,
            )
            return JSONResponse(
                status_code=400,
                content={
                    "error": "prompt_injection_detected",
                    "detail": "The request was blocked due to detected prompt injection.",
                    "risk_level": max_risk.value,
                    "confidence": round(max_score, 4),
                },
            )

        # Pass through with informational header
        response = await call_next(request)
        response.headers["X-PromptGuard-Risk"] = max_risk.value
        response.headers["X-PromptGuard-Score"] = f"{max_score:.4f}"
        return response

    def _extract_texts(self, payload: dict | list, depth: int = 0) -> list[str]:
        """Recursively extract string values from known field names."""
        if depth > 5:
            return []

        texts: list[str] = []

        if isinstance(payload, dict):
            for key, value in payload.items():
                if isinstance(value, str) and key.lower() in self.scan_fields:
                    texts.append(value)
                elif isinstance(value, (dict, list)):
                    texts.extend(self._extract_texts(value, depth + 1))
        elif isinstance(payload, list):
            for item in payload:
                if isinstance(item, (dict, list)):
                    texts.extend(self._extract_texts(item, depth + 1))

        return texts
