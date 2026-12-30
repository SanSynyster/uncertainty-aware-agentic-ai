"""Per-session defaults and non-destructive result clearing."""

from __future__ import annotations

from typing import Any

DEFAULT_SESSION: dict[str, Any] = {
    "studio_question": "",
    "comparison_question_value": "",
    "diagnostic_question_value": "",
    "comparison_question_initialized": False,
    "diagnostic_question_initialized": False,
    "studio_strategy": "entity_conditioned",
    "studio_corpus_source": "Public fictional corpus",
    "demo_preset": "Custom",
    "studio_model": "qwen3:8b",
    "studio_endpoint": "http://127.0.0.1:11434/api/chat",
    "studio_initial_passages": 8,
    "studio_additional_passages": 3,
    "studio_context_records": 24,
    "studio_context_bytes": 12_000,
    "studio_output_tokens": 384,
    "studio_max_calls": 1,
    "studio_max_operations": 8,
    "studio_max_tokens": 12_000,
    "studio_max_seconds": 180.0,
    "diagnostic_max_calls": 5,
    "diagnostic_max_operations": 12,
    "diagnostic_max_tokens": 24_000,
    "diagnostic_max_seconds": 600.0,
    "comparison_question": "",
    "diagnostic_question": "",
}


def initialize_session(session_state: Any) -> None:
    for key, value in DEFAULT_SESSION.items():
        session_state.setdefault(key, value)
    session_state.setdefault("comparison_history", [])
    session_state.setdefault("selected_run_id", None)


def clear_results(session_state: Any) -> None:
    for key in ("last_investigation", "last_investigation_error", "comparison_history",
                "diagnostic_result", "diagnostic_error"):
        session_state.pop(key, None)
    session_state["comparison_history"] = []
