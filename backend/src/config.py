from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]
# This local app treats the project .env as authoritative, including after restarts
# from terminals or editor tasks that still carry older environment values.
load_dotenv(BASE_DIR / ".env", override=True)


def _get_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    return int(value)


def _get_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    return float(value)


def _get_json(name: str, default: Any) -> Any:
    value = os.getenv(name)
    if value is None:
        return default
    return json.loads(value)


CANDIDATE_LLM_CONFIDENCE_WEIGHT = _get_float("CANDIDATE_LLM_CONFIDENCE_WEIGHT", 0.6)
CANDIDATE_LOGPROB_CONFIDENCE_WEIGHT = _get_float("CANDIDATE_LOGPROB_CONFIDENCE_WEIGHT", 0.4)
CANDIDATE_BACKTRACK_PENALTY = _get_int("CANDIDATE_BACKTRACK_PENALTY", 25)
CANDIDATE_VERIFICATION_PENALTY = _get_int("CANDIDATE_VERIFICATION_PENALTY", 5)
CANDIDATE_MIN_SELECTABLE_CONFIDENCE = _get_int("CANDIDATE_MIN_SELECTABLE_CONFIDENCE", 25)

HEURISTICS_SELECTION_CONFIDENCE_WEIGHT = _get_float("HEURISTICS_SELECTION_CONFIDENCE_WEIGHT", 0.25)
HEURISTICS_SELECTION_LENGTH_WEIGHT = _get_float("HEURISTICS_SELECTION_LENGTH_WEIGHT", 0.2)
HEURISTICS_SELECTION_COMPLETENESS_WEIGHT = _get_float("HEURISTICS_SELECTION_COMPLETENESS_WEIGHT", 0.35)
HEURISTICS_SELECTION_CONSTRAINT_WEIGHT = _get_float("HEURISTICS_SELECTION_CONSTRAINT_WEIGHT", 0.2)
HEURISTICS_FALLBACK_COMPLETENESS_WEIGHT = _get_float("HEURISTICS_FALLBACK_COMPLETENESS_WEIGHT", 0.5)
HEURISTICS_FALLBACK_CONFIDENCE_WEIGHT = _get_float("HEURISTICS_FALLBACK_CONFIDENCE_WEIGHT", 0.3)
HEURISTICS_FALLBACK_BACKTRACKS_WEIGHT = _get_float("HEURISTICS_FALLBACK_BACKTRACKS_WEIGHT", 0.2)

LLM_PROVIDER_NAME = _get_str("LLM_PROVIDER", "ollama").lower()
LLM_MAX_SEARCH_LEVEL = _get_int("LLM_MAX_SEARCH_LEVEL", 2)
LLM_DEFAULT_CONFIDENCE = _get_float("LLM_DEFAULT_CONFIDENCE", 30.0)
LLM_MAX_CANDIDATES = _get_json("LLM_MAX_CANDIDATES", [7, 12, 15])

# Shared request limits; adapters translate these into their native API fields.
# Output budgets include reasoning tokens on models that use them.
LLM_TIMEOUT_SECONDS = _get_int("LLM_TIMEOUT_SECONDS", 120)
LLM_MAX_OUTPUT_TOKENS = _get_int("LLM_MAX_OUTPUT_TOKENS", 8192)
LLM_VERIFY_MAX_OUTPUT_TOKENS = _get_int("LLM_VERIFY_MAX_OUTPUT_TOKENS", 4096)
LLM_MAX_RETRIES = 0

OLLAMA_KEEP_ALIVE = _get_str("OLLAMA_KEEP_ALIVE", "30m")
OLLAMA_TOP_LOGPROBS = _get_int("OLLAMA_TOP_LOGPROBS", 5)

CHROMA_HOST = _get_str("CHROMA_HOST", "localhost")
CHROMA_PORT = _get_int("CHROMA_PORT", 8001)
CHROMA_COLLECTION_NAME = _get_str("CHROMA_COLLECTION_NAME", "crossword_1")
CHROMA_EXECUTION_PROVIDER = _get_str("CHROMA_EXECUTION_PROVIDER", "CUDAExecutionProvider")

SOLVER_MAX_BACKTRACKS_BEFORE_FALLBACK = _get_int("SOLVER_MAX_BACKTRACKS_BEFORE_FALLBACK", 3)

RECORDINGS_DIR = Path(_get_str("RECORDINGS_DIR", str(BASE_DIR / "backend" / "recordings")))
CHECKPOINTS_DIR = Path(_get_str("CHECKPOINTS_DIR", str(BASE_DIR / "backend" / "checkpoints")))
FRONTEND_DIR = Path(_get_str("FRONTEND_DIR", str(BASE_DIR / "frontend")))
SERVER_PLAY_INTERVAL_SECONDS = _get_float("SERVER_PLAY_INTERVAL_SECONDS", 0)
