"""Supported application configuration and safe corpus selection."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from packages.agent_core import Investigator, load_corpus
from packages.agent_core.contracts import EvidenceReference, ResourceBudget
from packages.agent_core.entity_conditioned import canonical_passage_id

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "examples" / "public_investigation_corpus.json"
STRATEGIES = ("initial_only", "ordinary_continuation", "entity_conditioned")


def is_local_endpoint(endpoint: str) -> bool:
    try:
        return urlsplit(endpoint).hostname in {"localhost", "127.0.0.1", "::1"}
    except ValueError:
        return False

PRESETS: dict[str, dict[str, str]] = {
    "Direct answer": {"question": "Who founded Ardent Observatory?", "strategy": "initial_only"},
    "Entity-conditioned multi-hop": {
        "question": "Which building did the cartographer of the Veyra route found?",
        "strategy": "entity_conditioned",
    },
    "Ordinary fallback": {
        "question": "What evidence concerns Ivo Renn on 14 March?",
        "strategy": "entity_conditioned",
    },
    "Insufficient evidence": {
        "question": "What battery diagnostic was recorded for sensor W-3?",
        "strategy": "initial_only",
    },
    "Citation inspection": {
        "question": "When was valve V-7 replaced?",
        "strategy": "initial_only",
    },
}


@dataclass(frozen=True)
class StudioConfig:
    corpus_sha256: str
    corpus_path: str
    model: str
    endpoint: str
    strategy: str
    initial_passages: int
    additional_passages: int
    continuation_passages: int
    context_records: int
    context_bytes: int
    output_tokens: int
    max_calls: int
    max_operations: int
    max_tokens: int
    max_seconds: float

    def investigator_key(self) -> tuple[str, str, str, int, int]:
        return (self.corpus_sha256, self.model, self.endpoint, self.context_records, self.context_bytes)

    def budget(self) -> ResourceBudget:
        return ResourceBudget(max_tool_calls=self.max_operations, max_tokens=self.max_tokens,
                              max_seconds=self.max_seconds, max_retries=0, max_cost=0.0)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("corpus_path", None)
        return value


def validate_config(config: StudioConfig) -> None:
    if not config.corpus_sha256:
        raise ValueError("Choose a valid corpus before running an investigation.")
    if config.strategy not in STRATEGIES:
        raise ValueError("Choose one of the three supported direct-reader strategies.")
    if not config.model.strip():
        raise ValueError("Reader model name must not be empty.")
    if not config.endpoint.startswith(("http://", "https://")):
        raise ValueError("Provider endpoint must start with http:// or https://.")
    if not 1 <= config.initial_passages <= 64:
        raise ValueError("Initial passage limit must be between 1 and 64.")
    if not 0 <= config.additional_passages <= 3 or not 0 <= config.continuation_passages <= 3:
        raise ValueError("Additional passage limit must be between 0 and 3.")
    if config.strategy == "initial_only" and config.additional_passages != 0:
        raise ValueError("Initial-only strategy requires zero additional passages.")
    if not 1 <= config.context_records <= 128 or not 1 <= config.context_bytes <= 1_000_000:
        raise ValueError("Context limits are outside the supported application range.")
    if not 1 <= config.output_tokens <= 384 or not 1 <= config.max_calls <= 16:
        raise ValueError("Generation limit or reader-call budget is outside the supported range.")
    if not 0 <= config.max_operations <= 64 or not 0 <= config.max_tokens <= 100_000:
        raise ValueError("Operation or token budget is outside the supported application range.")
    if not 0 <= config.max_seconds <= 3600:
        raise ValueError("Time budget must be between zero and 3600 seconds.")


def validate_corpus_bytes(payload: bytes) -> tuple[list[dict[str, Any]], str]:
    if not payload:
        raise ValueError("Uploaded corpus is empty.")
    digest = hashlib.sha256(payload).hexdigest()
    with tempfile.TemporaryDirectory(prefix="uaai-corpus-check-") as folder:
        path = Path(folder) / "corpus.json"
        path.write_bytes(payload)
        rows, loaded_digest = load_corpus(path)
    if loaded_digest != digest:
        raise ValueError("Uploaded corpus identity changed while validating it.")
    for row in rows:
        if row.get("canonical_passage_id") is not None:
            reference = EvidenceReference(source="corpus", record_key=str(row["id"]),
                field="text", dataset_version=digest, snapshot=0)
            canonical_passage_id(reference, row)
    return rows, digest


def store_uploaded_corpus(session_state: Any, payload: bytes) -> tuple[Path, str]:
    """Store one validated upload in a session-owned temporary directory."""
    rows, digest = validate_corpus_bytes(payload)
    current = session_state.get("_studio_upload_digest")
    if current != digest:
        old_dir = session_state.get("_studio_upload_dir")
        if isinstance(old_dir, str):
            shutil.rmtree(old_dir, ignore_errors=True)
            session_state.pop("_studio_investigator", None)
            session_state.pop("_studio_investigator_key", None)
        folder = tempfile.mkdtemp(prefix="uaai-studio-")
        path = Path(folder) / "uploaded-corpus.json"
        path.write_bytes(payload)
        session_state["_studio_upload_dir"] = folder
        session_state["_studio_upload_path"] = str(path)
        session_state["_studio_upload_digest"] = digest
        session_state["_studio_upload_record_count"] = len(rows)
    return Path(str(session_state["_studio_upload_path"])), digest


def cleanup_uploaded_corpus(session_state: Any) -> None:
    folder = session_state.get("_studio_upload_dir")
    if isinstance(folder, str):
        shutil.rmtree(folder, ignore_errors=True)
        session_state.pop("_studio_investigator", None)
        session_state.pop("_studio_investigator_key", None)
    for key in ("_studio_upload_dir", "_studio_upload_path", "_studio_upload_digest",
                "_studio_upload_record_count"):
        session_state.pop(key, None)


def get_investigator(session_state: Any, config: StudioConfig,
                     provider_override: Any = None) -> Investigator:
    """Reuse a session-local Investigator while its corpus/provider settings match."""
    key: tuple[Any, ...] = config.investigator_key()
    if provider_override is not None:
        key = (*key, id(provider_override))
    if session_state.get("_studio_investigator_key") != key:
        session_state["_studio_investigator"] = Investigator(
            Path(config.corpus_path), provider=provider_override, model=config.model,
            endpoint=config.endpoint, max_context_records=config.context_records,
            max_context_bytes=config.context_bytes,
        )
        session_state["_studio_investigator_key"] = key
    return session_state["_studio_investigator"]


def execute_investigation(session_state: Any, config: StudioConfig, question: str,
                          *, strategy: str | None = None,
                          provider_override: Any = None) -> dict[str, Any]:
    selected_strategy = strategy or config.strategy
    effective = config if selected_strategy == config.strategy else StudioConfig(
        **{**asdict(config), "strategy": selected_strategy,
        "additional_passages": 0 if selected_strategy == "initial_only" else config.continuation_passages},
    )
    validate_config(effective)
    if not question.strip():
        raise ValueError("Enter a question before starting the investigation.")
    investigator = get_investigator(session_state, effective, provider_override)
    result = investigator.investigate(
        question.strip(), strategy=selected_strategy,
        initial_passages=effective.initial_passages,
        additional_passages=effective.additional_passages,
        budget=effective.budget(), max_reasoning_calls=effective.max_calls,
        max_output_tokens=effective.output_tokens,
    )
    return result.to_dict()


def execute_uncertainty_diagnostic(session_state: Any, config: StudioConfig, question: str,
                                   *, provider_override: Any = None,
                                   max_calls: int = 5, max_operations: int = 12,
                                   max_tokens: int = 24_000, max_seconds: float = 600.0) -> dict[str, Any]:
    """Run the existing separate requirement-guided diagnostic, with its historical context cap."""
    if not question.strip():
        raise ValueError("Enter a question before starting the diagnostic.")
    if max_calls < 3 or max_operations < 4:
        raise ValueError("The diagnostic needs at least 3 model calls and 4 operations for answer, decomposition and coverage.")
    diagnostic_config = StudioConfig(**{**asdict(config), "context_records": 24, "context_bytes": 12_000,
        "max_calls": max_calls, "max_operations": max_operations,
        "max_tokens": max_tokens, "max_seconds": max_seconds})
    validate_config(diagnostic_config)
    investigator = get_investigator(session_state, diagnostic_config, provider_override)
    return investigator.investigate_adaptive(
        question.strip(), initial_retrieval_size=min(diagnostic_config.initial_passages, 64),
        max_follow_up_passages=min(diagnostic_config.continuation_passages, 3),
        budget=diagnostic_config.budget(), max_output_tokens=diagnostic_config.output_tokens,
        max_model_calls=diagnostic_config.max_calls,
    ).to_dict()


def diagnostic_snapshot(config: StudioConfig, question: str, *, max_calls: int,
                        max_operations: int, max_tokens: int, max_seconds: float) -> dict[str, Any]:
    """Describe effective diagnostic settings without copying direct-reader controls."""
    return {
        "diagnostic_type": "adaptive_requirement_guided",
        "question": question.strip(),
        "corpus_sha256": config.corpus_sha256,
        "model": config.model,
        "initial_retrieval_size": config.initial_passages,
        "maximum_follow_up_passages": config.continuation_passages,
        "maximum_follow_up_rounds": 1,
        "context_records": 24,
        "context_bytes": 12_000,
        "generation_limit": config.output_tokens,
        "resource_budget": {"model_calls": max_calls, "operations": max_operations,
                             "tokens": max_tokens, "seconds": max_seconds},
    }
