"""PromptGuard — Multi-layer LLM prompt injection detection."""

__version__ = "0.1.0"

from prompt_guard.detector import DetectorConfig, DetectionResult, PromptGuardDetector, RiskLevel
from prompt_guard.middleware import PromptGuardMiddleware

__all__ = [
    "DetectorConfig",
    "DetectionResult",
    "PromptGuardDetector",
    "PromptGuardMiddleware",
    "RiskLevel",
    "__version__",
]
