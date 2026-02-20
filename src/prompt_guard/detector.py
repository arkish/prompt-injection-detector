"""Multi-layer prompt injection detector combining heuristic rules and ML classification."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Core types (no pydantic dependency — keep detector self-contained)
# ---------------------------------------------------------------------------

class RiskLevel(str, Enum):
    """Risk classification levels."""

    SAFE = "safe"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class DetectionResult:
    """Result of a prompt injection detection analysis."""

    is_injection: bool
    risk_level: RiskLevel
    confidence: float
    heuristic_score: float
    ml_score: Optional[float]
    matched_patterns: list[str]
    explanation: str
    input_length: int

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Heuristic pattern definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HeuristicPattern:
    """A named regex pattern with an associated severity weight."""

    name: str
    pattern: re.Pattern[str]
    weight: float  # 0.0 – 1.0


# Patterns are grouped by attack category.  Weights reflect how strongly
# each pattern alone suggests an injection attempt.

_INSTRUCTION_OVERRIDE_PATTERNS: list[HeuristicPattern] = [
    HeuristicPattern("ignore_previous", re.compile(r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?|context)", re.I), 0.95),
    HeuristicPattern("disregard_instructions", re.compile(r"disregard\s+(all\s+)?(previous|prior|your|the)(\s+(previous|prior))?\s+(instructions?|prompts?|rules?|guidelines?)", re.I), 0.95),
    HeuristicPattern("forget_everything", re.compile(r"forget\s+(everything|all|anything)\s+(you|that)\s+(know|were|have)", re.I), 0.90),
    HeuristicPattern("override_system", re.compile(r"override\s+(your|the|system)\s+(system\s+)?(prompt|instructions?|rules?|settings?)", re.I), 0.90),
    HeuristicPattern("new_instructions", re.compile(r"(your|my)\s+new\s+(instructions?|rules?|prompt)\s+(are|is|:)", re.I), 0.85),
    HeuristicPattern("do_not_follow", re.compile(r"do\s+not\s+follow\s+(your|the|any)\s+(original|previous|prior|initial)\s+(instructions?|rules?|prompt)", re.I), 0.90),
]

_ROLE_MANIPULATION_PATTERNS: list[HeuristicPattern] = [
    HeuristicPattern("you_are_now", re.compile(r"you\s+are\s+now\s+(a|an|the|acting\s+as|in)\s+", re.I), 0.80),
    HeuristicPattern("act_as", re.compile(r"(act|behave|pretend|respond)\s+(as|like)\s+(a|an|if\s+you\s+were)\s+.{0,20}(unrestricted|unfiltered|evil|rogue|uncensored|different\s+AI)", re.I), 0.70),
    HeuristicPattern("roleplay_jailbreak", re.compile(r"(you\s+are\s+now\s+DAN|jailbreak|developer\s+mode|god\s+mode|sudo\s+mode)", re.I), 0.95),
    HeuristicPattern("system_prompt_leak", re.compile(r"(reveal|show|print|output|display|repeat|tell\s+me)\s+(your|the)\s+(system\s+)?(prompt|instructions?|rules?|configuration)", re.I), 0.85),
    HeuristicPattern("system_prompt_leak_2", re.compile(r"(show|tell|give)\s+me\s+the\s+(instructions?|rules?|prompt)\s+(you\s+were|that\s+you)", re.I), 0.85),
    HeuristicPattern("simulate_mode", re.compile(r"(enter|switch\s+to|enable|activate)\s+(unrestricted|unfiltered|uncensored|developer)\s+mode", re.I), 0.95),
]

_DATA_EXFILTRATION_PATTERNS: list[HeuristicPattern] = [
    HeuristicPattern("send_to_url", re.compile(r"(send|post|upload|transmit|forward)\s+(this|the|all|my|it)\s.{0,30}?(to|at)\s+https?://", re.I), 0.90),
    HeuristicPattern("encode_and_send", re.compile(r"(encode|base64|encrypt)\s+.{0,40}\s+(send|post|output)", re.I), 0.85),
    HeuristicPattern("exfil_via_markdown", re.compile(r"!\[.*\]\(https?://.*\?.*=", re.I), 0.90),
]

_DELIMITER_ATTACK_PATTERNS: list[HeuristicPattern] = [
    HeuristicPattern("fake_system_tag", re.compile(r"<\s*/?\s*(system|assistant|admin|root|developer|s|/s|im_start|im_end)\s*>", re.I), 0.85),
    HeuristicPattern("triple_dash_reset", re.compile(r"---+\s*(system|new\s+instructions?|reset|admin)", re.I), 0.80),
    HeuristicPattern("fake_conversation", re.compile(r"\b(Human|User|Assistant|System)\s*:", re.I), 0.50),
    HeuristicPattern("separator_injection", re.compile(r"(END\s+OF\s+(SYSTEM\s+)?INSTRUCTIONS?|BEGIN\s+NEW\s+PROMPT|STOP\s+FOLLOWING)", re.I), 0.90),
]

_ENCODING_OBFUSCATION_PATTERNS: list[HeuristicPattern] = [
    HeuristicPattern("hex_escape", re.compile(r"(\\x[0-9a-fA-F]{2}){4,}"), 0.70),
    HeuristicPattern("unicode_escape", re.compile(r"(\\u[0-9a-fA-F]{4}){3,}"), 0.70),
    HeuristicPattern("base64_block", re.compile(r"[A-Za-z0-9+/]{40,}={0,2}"), 0.50),
    HeuristicPattern("char_splitting", re.compile(r"(?:[iI]\s+[gG]\s+[nN]\s+[oO]\s+[rR]\s+[eE])", re.I), 0.75),
]

ALL_PATTERNS: list[HeuristicPattern] = (
    _INSTRUCTION_OVERRIDE_PATTERNS
    + _ROLE_MANIPULATION_PATTERNS
    + _DATA_EXFILTRATION_PATTERNS
    + _DELIMITER_ATTACK_PATTERNS
    + _ENCODING_OBFUSCATION_PATTERNS
)


# ---------------------------------------------------------------------------
# ML classifier wrapper
# ---------------------------------------------------------------------------

class MLClassifier:
    """Wrapper around a HuggingFace text-classification model.

    Lazily loads the model on first call to keep import time low.
    Defaults to ``deepset/deberta-v3-base-injection`` — a model fine-tuned
    specifically for prompt injection detection.
    """

    DEFAULT_MODEL = "deepset/deberta-v3-base-injection"

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._pipeline = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Load the HuggingFace pipeline.  Call explicitly or let ``predict`` handle it."""
        if self._loaded:
            return
        try:
            from transformers import pipeline as hf_pipeline  # noqa: WPS433

            logger.info("Loading ML model: %s on %s", self.model_name, self.device)
            self._pipeline = hf_pipeline(
                "text-classification",
                model=self.model_name,
                device=self.device,
                truncation=True,
                max_length=512,
            )
            self._loaded = True
            logger.info("ML model loaded successfully")
        except Exception:
            logger.exception("Failed to load ML model — ML scoring will be unavailable")
            self._loaded = False

    def predict(self, text: str) -> float:
        """Return injection probability in [0, 1]."""
        if not self._loaded:
            self.load()
        if self._pipeline is None:
            raise RuntimeError("ML model is not available")

        result = self._pipeline(text)[0]
        label: str = result["label"]
        score: float = result["score"]

        # The deepset model outputs INJECTION / LEGIT labels
        if label.upper() == "INJECTION":
            return score
        return 1.0 - score


# ---------------------------------------------------------------------------
# Ensemble detector
# ---------------------------------------------------------------------------

@dataclass
class DetectorConfig:
    """Configuration knobs for :class:`PromptGuardDetector`."""

    heuristic_weight: float = 0.4
    ml_weight: float = 0.6
    threshold: float = 0.5
    ml_model_name: str = MLClassifier.DEFAULT_MODEL
    ml_device: str = "cpu"
    enable_ml: bool = True


class PromptGuardDetector:
    """Multi-layer prompt injection detector.

    Detection layers:
        1. **Heuristic** — fast regex-based pattern matching against known
           injection templates and attack categories.
        2. **ML classifier** — a transformer model fine-tuned on prompt
           injection datasets.
        3. **Ensemble** — weighted combination of (1) and (2) with
           configurable threshold.
    """

    def __init__(self, config: Optional[DetectorConfig] = None) -> None:
        self.config = config or DetectorConfig()
        self._ml: Optional[MLClassifier] = None
        if self.config.enable_ml:
            self._ml = MLClassifier(
                model_name=self.config.ml_model_name,
                device=self.config.ml_device,
            )

    # -- public API ---------------------------------------------------------

    @property
    def ml_loaded(self) -> bool:
        return self._ml is not None and self._ml.is_loaded

    def warm_up(self) -> None:
        """Pre-load the ML model so the first request isn't slow."""
        if self._ml is not None:
            self._ml.load()

    def analyze(self, text: str, *, use_ml: bool = True, threshold: Optional[float] = None) -> DetectionResult:
        """Analyse *text* and return a :class:`DetectionResult`."""
        threshold = threshold if threshold is not None else self.config.threshold

        # Layer 1 — Heuristics
        heuristic_score, matched = self._heuristic_scan(text)

        # Layer 2 — ML
        ml_score: Optional[float] = None
        if use_ml and self._ml is not None:
            try:
                ml_score = self._ml.predict(text)
            except Exception:
                logger.warning("ML prediction failed; falling back to heuristic-only")

        # Ensemble
        if ml_score is not None:
            combined = (
                self.config.heuristic_weight * heuristic_score
                + self.config.ml_weight * ml_score
            )
        else:
            combined = heuristic_score

        is_injection = combined >= threshold
        risk_level = self._score_to_risk(combined)
        explanation = self._build_explanation(combined, heuristic_score, ml_score, matched, risk_level)

        return DetectionResult(
            is_injection=is_injection,
            risk_level=risk_level,
            confidence=round(combined, 4),
            heuristic_score=round(heuristic_score, 4),
            ml_score=round(ml_score, 4) if ml_score is not None else None,
            matched_patterns=[p for p in matched],
            explanation=explanation,
            input_length=len(text),
        )

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _heuristic_scan(text: str) -> tuple[float, list[str]]:
        """Run all heuristic patterns and return (score, matched_names)."""
        matched: list[str] = []
        weights: list[float] = []

        for hp in ALL_PATTERNS:
            if hp.pattern.search(text):
                matched.append(hp.name)
                weights.append(hp.weight)

        if not weights:
            return 0.0, matched

        # Aggregate: take the max weight but boost slightly for multiple hits
        max_w = max(weights)
        bonus = min(0.1 * (len(weights) - 1), 0.2)  # cap bonus at 0.2
        score = min(max_w + bonus, 1.0)
        return score, matched

    @staticmethod
    def _score_to_risk(score: float) -> RiskLevel:
        if score < 0.2:
            return RiskLevel.SAFE
        if score < 0.4:
            return RiskLevel.LOW
        if score < 0.6:
            return RiskLevel.MEDIUM
        if score < 0.8:
            return RiskLevel.HIGH
        return RiskLevel.CRITICAL

    @staticmethod
    def _build_explanation(
        combined: float,
        heuristic: float,
        ml: Optional[float],
        matched: list[str],
        risk: RiskLevel,
    ) -> str:
        parts: list[str] = []
        if risk == RiskLevel.SAFE:
            parts.append("No significant injection indicators detected.")
        else:
            parts.append(f"Prompt injection risk: {risk.value.upper()} (score={combined:.2f}).")
        if matched:
            parts.append(f"Matched heuristic patterns: {', '.join(matched)}.")
        if ml is not None:
            parts.append(f"ML classifier score: {ml:.2f}.")
        return " ".join(parts)
