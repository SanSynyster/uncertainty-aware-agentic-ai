"""Question-only information decomposition and visible-evidence coverage signals."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .providers import LLMProvider, OllamaProvider, ProviderRequest
from .retrieval_bm25 import tokenize


def _load_optional_modeling_stack() -> tuple[Any, ...]:
    """Load dependencies used only by offline development model analyses."""
    try:
        import numpy as np_runtime
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        from .support_modeling import _union_groups
    except ImportError as exc:
        raise RuntimeError(
            "Offline requirement-support models need the optional research dependencies; "
            "install them with `uv sync --locked --group baseline`."
        ) from exc
    return (np_runtime, SimpleImputer, LogisticRegression, StratifiedGroupKFold,
            make_pipeline, StandardScaler, _union_groups)

DECOMPOSITION_PROMPT_VERSION = "ua003d-question-requirements-v1"
COVERAGE_PROMPT_VERSION = "ua003d-visible-requirement-coverage-v1"
REQUIREMENT_SCHEMA_VERSION = "ua003d-requirements-schema-v1"
COVERAGE_SCHEMA_VERSION = "ua003d-coverage-schema-v1"
STRUCTURED_FEATURE_VERSION = "ua003d-requirement-features-v1"
SIMPLIFIED_DECOMPOSITION_PROMPT_VERSION = "ua003e-question-requirements-simple-v1"
SIMPLIFIED_COVERAGE_PROMPT_VERSION = "ua003e-visible-coverage-simple-v1"
SIMPLIFIED_REQUIREMENT_SCHEMA_VERSION = "ua003e-requirements-simple-schema-v1"
SIMPLIFIED_COVERAGE_SCHEMA_VERSION = "ua003e-coverage-simple-schema-v1"
SIMPLIFIED_FEATURE_VERSION = "ua003e-requirement-features-simple-v1"

DECOMPOSITION_PROMPT = (
    "List the distinct information requirements needed to answer this question. Receive and use only the "
    "question. Do not answer it and do not provide hidden reasoning. A simple question may have one requirement. "
    "For multi-hop questions, use dependencies when one information need must be resolved before another. "
    "Keep each information need concise, name its type, and include relevant entities or properties when useful."
)
COVERAGE_PROMPT = (
    "Assess each supplied information requirement against only the visible evidence. Do not use outside knowledge, "
    "reference answers, gold labels, or retrieve more evidence. For each requirement report supported, "
    "partially_supported, unsupported, or unclear, and cite only visible evidence identifiers. If a prerequisite "
    "requirement is unresolved, identify it in blocked_by and do not claim downstream support. This is a model "
    "assessment, not an independently validated semantic judgment. Do not provide hidden reasoning."
)
DECOMPOSITION_SCHEMA = json.dumps({"type": "object", "properties": {"requirements": {"type": "array", "items": {
    "type": "object", "properties": {"requirement_id": {"type": "string"}, "information_need": {"type": "string"},
        "requirement_type": {"type": "string"}, "depends_on": {"type": "array", "items": {"type": "string"}},
        "entities_or_properties": {"type": "array", "items": {"type": "string"}}},
    "required": ["requirement_id", "information_need", "requirement_type", "depends_on", "entities_or_properties"],
    "additionalProperties": False}}}, "required": ["requirements"], "additionalProperties": False}, separators=(",", ":"))
COVERAGE_SCHEMA = json.dumps({"type": "object", "properties": {"assessments": {"type": "array", "items": {
    "type": "object", "properties": {"requirement_id": {"type": "string"},
        "status": {"type": "string", "enum": ["supported", "partially_supported", "unsupported", "unclear"]},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
        "blocked_by": {"type": "array", "items": {"type": "string"}}, "note": {"type": "string"}},
    "required": ["requirement_id", "status", "evidence_ids", "blocked_by", "note"],
    "additionalProperties": False}}}, "required": ["assessments"], "additionalProperties": False}, separators=(",", ":"))
SIMPLIFIED_DECOMPOSITION_PROMPT = (
    "List at most four complete information requirements needed to answer the question. Use only the question; "
    "do not answer it and do not give hidden reasoning. Each requirement must state a complete fact or information "
    "need, not a fragment. Keep requirements distinct. For comparison questions preserve both alternatives and the "
    "property to compare. For multi-hop questions include essential intermediate information needs. A simple question "
    "may have one requirement. Use concise wording."
)
SIMPLIFIED_COVERAGE_PROMPT = (
    "For every requirement, assess only the supplied visible evidence. Return supported, partially_supported, "
    "unsupported, or unclear and cite visible aliases only. Supported requires cited evidence that states the needed "
    "information; a related passage or matching entity name alone is insufficient. Do not use outside knowledge, "
    "reference answers, labels, or further retrieval. Do not provide hidden reasoning or long explanations."
)
SIMPLIFIED_DECOMPOSITION_SCHEMA = json.dumps({"type": "object", "properties": {"requirements": {
    "type": "array", "maxItems": 4, "items": {"type": "object", "properties": {
        "requirement_id": {"type": "string"}, "information_need": {"type": "string"}},
        "required": ["requirement_id", "information_need"], "additionalProperties": False}}},
    "required": ["requirements"], "additionalProperties": False}, separators=(",", ":"))
SIMPLIFIED_COVERAGE_SCHEMA = json.dumps({"type": "object", "properties": {"assessments": {
    "type": "array", "items": {"type": "object", "properties": {
        "requirement_id": {"type": "string"},
        "status": {"type": "string", "enum": ["supported", "partially_supported", "unsupported", "unclear"]},
        "evidence_aliases": {"type": "array", "items": {"type": "string"}}},
        "required": ["requirement_id", "status", "evidence_aliases"], "additionalProperties": False}}},
    "required": ["assessments"], "additionalProperties": False}, separators=(",", ":"))


@dataclass(frozen=True)
class InformationRequirement:
    requirement_id: str
    information_need: str
    requirement_type: str
    depends_on: tuple[str, ...]
    entities_or_properties: tuple[str, ...]


@dataclass(frozen=True)
class RequirementDecomposition:
    status: str
    requirements: tuple[InformationRequirement, ...]
    error: str | None = None


@dataclass(frozen=True)
class RequirementCoverage:
    requirement_id: str
    status: str
    evidence_ids: tuple[str, ...]
    blocked_by: tuple[str, ...]
    note: str


@dataclass(frozen=True)
class SimpleRequirement:
    requirement_id: str
    information_need: str


@dataclass(frozen=True)
class SimpleDecomposition:
    status: str
    requirements: tuple[SimpleRequirement, ...]
    error: str | None = None


@dataclass(frozen=True)
class SimpleRequirementCoverage:
    requirement_id: str
    status: str
    evidence_ids: tuple[str, ...]


def validate_simple_decomposition(value: Mapping[str, Any]) -> SimpleDecomposition:
    raw = value.get("requirements")
    if not isinstance(raw, (list, tuple)) or not 1 <= len(raw) <= 4:
        raise ValueError("simplified decomposition requires one to four requirements")
    requirements: list[SimpleRequirement] = []
    seen_ids: set[str] = set()
    seen_needs: set[str] = set()
    for row in raw:
        if not isinstance(row, Mapping) or set(row) != {"requirement_id", "information_need"}:
            raise ValueError("simplified requirement has unexpected or missing fields")
        identifier, need = row.get("requirement_id"), row.get("information_need")
        if (not isinstance(identifier, str) or not identifier.strip() or identifier in seen_ids
                or not isinstance(need, str) or not need.strip()):
            raise ValueError("malformed or duplicate simplified requirement")
        normalised = " ".join(tokenize(need))
        if not normalised or normalised in seen_needs:
            raise ValueError("duplicate or empty simplified information need")
        seen_ids.add(identifier)
        seen_needs.add(normalised)
        requirements.append(SimpleRequirement(identifier, need.strip()))
    return SimpleDecomposition("valid", tuple(requirements))


def canonicalize_simple_decomposition(value: Mapping[str, Any]) -> SimpleDecomposition:
    """Assign stable application-owned IDs to valid requirement text.

    The historical response schema still asks for an ID, but model-supplied IDs
    are not used as identities because duplicate or malformed IDs can make the
    subsequent coverage mapping ambiguous.
    """
    raw = value.get("requirements")
    if not isinstance(raw, (list, tuple)) or not 1 <= len(raw) <= 4:
        raise ValueError("simplified decomposition requires one to four requirements")
    requirements: list[SimpleRequirement] = []
    seen_needs: set[str] = set()
    for index, row in enumerate(raw, start=1):
        if not isinstance(row, Mapping):
            raise ValueError("simplified requirement must be an object")
        need = row.get("information_need")
        if not isinstance(need, str) or not need.strip():
            raise ValueError("simplified requirement needs nonempty information text")
        normalized = " ".join(tokenize(need))
        if not normalized or normalized in seen_needs:
            raise ValueError("duplicate or empty simplified information need")
        seen_needs.add(normalized)
        requirements.append(SimpleRequirement(f"r{index}", need.strip()))
    return SimpleDecomposition("valid", tuple(requirements))


def validate_simple_coverage(value: Mapping[str, Any], decomposition: SimpleDecomposition,
                             alias_to_evidence_id: Mapping[str, str]) -> tuple[SimpleRequirementCoverage, ...]:
    assessments = value.get("assessments")
    if not isinstance(assessments, list):
        raise ValueError("simplified coverage requires assessments")
    expected = {item.requirement_id for item in decomposition.requirements}
    found: dict[str, SimpleRequirementCoverage] = {}
    for item in assessments:
        if not isinstance(item, Mapping):
            raise ValueError("coverage assessment must be an object")
        identifier, status, aliases = item.get("requirement_id"), item.get("status"), item.get("evidence_aliases")
        if (identifier not in expected or identifier in found
                or status not in {"supported", "partially_supported", "unsupported", "unclear"}
                or not isinstance(aliases, list) or any(not isinstance(alias, str) for alias in aliases)):
            raise ValueError("malformed, duplicate, or unknown simplified coverage assessment")
        if any(alias not in alias_to_evidence_id for alias in aliases):
            raise ValueError("coverage cites an unknown or non-visible evidence alias")
        if status == "supported" and not aliases:
            raise ValueError("supported judgment must cite visible evidence")
        found[identifier] = SimpleRequirementCoverage(identifier, status,
            tuple(alias_to_evidence_id[alias] for alias in aliases))
    if set(found) != expected:
        raise ValueError("coverage response omitted a requirement")
    return tuple(found[item.requirement_id] for item in decomposition.requirements)


def validate_decomposition(value: Mapping[str, Any]) -> RequirementDecomposition:
    raw = value.get("requirements")
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("decomposition requires at least one requirement")
    requirements: list[InformationRequirement] = []
    ids: set[str] = set()
    needs: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("requirement must be an object")
        identifier, need, kind = item.get("requirement_id"), item.get("information_need"), item.get("requirement_type")
        dependencies, entities = item.get("depends_on"), item.get("entities_or_properties")
        if (not isinstance(identifier, str) or not identifier.strip() or identifier in ids
                or not isinstance(need, str) or not need.strip() or not isinstance(kind, str) or not kind.strip()
                or not isinstance(dependencies, (list, tuple)) or any(not isinstance(x, str) for x in dependencies)
                or not isinstance(entities, (list, tuple)) or any(not isinstance(x, str) for x in entities)):
            raise ValueError("malformed or duplicate requirement fields")
        normalized_need = " ".join(tokenize(need))
        if not normalized_need or normalized_need in needs:
            raise ValueError("duplicate or empty information need")
        ids.add(identifier)
        needs.add(normalized_need)
        requirements.append(InformationRequirement(identifier, need.strip(), kind.strip(),
            tuple(dependencies), tuple(value.strip() for value in entities if value.strip())))
    by_id = {requirement.requirement_id: requirement for requirement in requirements}
    for requirement in requirements:
        if requirement.requirement_id in requirement.depends_on or len(set(requirement.depends_on)) != len(requirement.depends_on):
            raise ValueError("self or duplicate requirement dependency")
        if any(dep not in by_id for dep in requirement.depends_on):
            raise ValueError("dependency references an unknown requirement")
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(identifier: str) -> None:
        if identifier in visiting:
            raise ValueError("requirement dependencies contain a cycle")
        if identifier in visited:
            return
        visiting.add(identifier)
        for dependency in by_id[identifier].depends_on:
            visit(dependency)
        visiting.remove(identifier)
        visited.add(identifier)

    for identifier in by_id:
        visit(identifier)
    return RequirementDecomposition("valid", tuple(requirements))


def validate_coverage(value: Mapping[str, Any], decomposition: RequirementDecomposition,
                      visible_evidence_ids: set[str]) -> tuple[RequirementCoverage, ...]:
    raw = value.get("assessments")
    if not isinstance(raw, (list, tuple)):
        raise ValueError("coverage response requires an assessments array")
    expected = {item.requirement_id for item in decomposition.requirements}
    by_id: dict[str, RequirementCoverage] = {}
    for row in raw:
        if not isinstance(row, dict):
            raise ValueError("coverage assessment must be an object")
        identifier, status, evidence, blocked, note = (row.get("requirement_id"), row.get("status"),
            row.get("evidence_ids"), row.get("blocked_by"), row.get("note"))
        if (identifier not in expected or identifier in by_id
                or status not in {"supported", "partially_supported", "unsupported", "unclear"}
                or not isinstance(evidence, (list, tuple)) or any(not isinstance(x, str) for x in evidence)
                or not isinstance(blocked, (list, tuple)) or any(not isinstance(x, str) for x in blocked)
                or not isinstance(note, str)):
            raise ValueError("malformed, duplicate, or unknown coverage assessment")
        if any(identifier not in visible_evidence_ids for identifier in evidence):
            raise ValueError("coverage cites evidence that was not visible")
        requirement = next(item for item in decomposition.requirements if item.requirement_id == identifier)
        if any(item not in requirement.depends_on for item in blocked):
            raise ValueError("blocked_by must identify a declared prerequisite")
        by_id[identifier] = RequirementCoverage(identifier, status, tuple(evidence), tuple(blocked), note)
    if set(by_id) != expected:
        raise ValueError("coverage response omitted a requirement")
    return tuple(by_id[item.requirement_id] for item in decomposition.requirements)


def lexical_requirement_coverage(requirements: Sequence[InformationRequirement], evidence: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Cheap token-presence diagnostics, explicitly not semantic support."""
    text = " ".join(str(row.get("text", "")) for row in evidence)
    evidence_terms = set(tokenize(text))
    values = []
    for requirement in requirements:
        terms = set(tokenize(requirement.information_need))
        values.append(len(terms & evidence_terms) / len(terms) if terms else None)
    available = [float(item) for item in values if item is not None]
    return {"per_requirement": values, "mean": statistics.fmean(available) if available else None,
        "minimum": min(available) if available else None,
        "dispersion": statistics.pstdev(available) if len(available) > 1 else None,
        "method": "unique-token-presence-fraction-v1; lexical proxy, not semantic support"}


def structured_feature_row(decomposition: RequirementDecomposition,
                           coverage: Sequence[RequirementCoverage] | None,
                           evidence: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if decomposition.status != "valid":
        return {"feature_version": STRUCTURED_FEATURE_VERSION, "decomposition_available": None,
                "requirement_count": None, "dependent_requirement_count": None,
                "lexical_requirement_coverage": None, "model_requirement_coverage": None}
    lexical = lexical_requirement_coverage(decomposition.requirements, evidence)
    dependency_count = sum(bool(item.depends_on) for item in decomposition.requirements)
    model_features: dict[str, Any] = {"assessment_available": coverage is not None}
    if coverage:
        count = len(coverage)
        model_features.update({
            "supported_fraction": sum(item.status == "supported" for item in coverage) / count,
            "partial_fraction": sum(item.status == "partially_supported" for item in coverage) / count,
            "unsupported_or_unclear_fraction": sum(item.status in {"unsupported", "unclear"} for item in coverage) / count,
            "unresolved_dependency_fraction": sum(bool(item.blocked_by) for item in coverage) / count,
            "cited_visible_evidence_fraction": sum(bool(item.evidence_ids) for item in coverage) / count,
        })
    else:
        model_features.update({key: None for key in ("supported_fraction", "partial_fraction",
            "unsupported_or_unclear_fraction", "unresolved_dependency_fraction", "cited_visible_evidence_fraction")})
    return {"feature_version": STRUCTURED_FEATURE_VERSION, "decomposition_available": True,
        "requirement_count": len(decomposition.requirements), "dependent_requirement_count": dependency_count,
        "dependency_fraction": dependency_count / len(decomposition.requirements),
        "lexical_requirement_coverage": {key: value for key, value in lexical.items() if key != "per_requirement"},
        "model_requirement_coverage": model_features}


def _provider_call(provider: LLMProvider, prompt: str, payload: Mapping[str, Any], schema: str,
                   output_tokens: int = 384) -> dict[str, Any]:
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))}]
    rendered = json.dumps({"messages": messages, "schema": schema}, sort_keys=True, separators=(",", ":"))
    started = time.perf_counter()
    failure: Exception | None = None
    try:
        response = provider.generate(ProviderRequest("UA-003D structured requirements", "", {
            "messages": messages, "native_tools": False}, schema, output_tokens,
            float(getattr(provider, "timeout_seconds", 120.0))))
        structured = dict(response.structured)
        status = "provider_response_received"
        error = None
    except Exception as exc:
        response = None
        failure = exc
        structured = {}
        stage = str(getattr(exc, "stage", "provider"))
        status = "generation_limit_truncation" if stage == "generation_limit" else "transport_failure" if stage in {
            "request", "response", "transport"
        } else "provider_failure"
        error = f"{type(exc).__name__}: {exc}"[:400]
    metadata = response.metadata if response is not None else getattr(failure, "metadata", {})
    input_tokens = _count(metadata.get("prompt_eval_count")) if isinstance(metadata, Mapping) else None
    reported_output_tokens = _count(metadata.get("eval_count")) if isinstance(metadata, Mapping) else None
    total_tokens = (response.tokens if response is not None and response.tokens > 0 else
                    input_tokens + reported_output_tokens
                    if input_tokens is not None and reported_output_tokens is not None else None)
    provider_response_received = (response is not None
        or status == "generation_limit_truncation"
        or bool(getattr(failure, "provider_response_received", False)))
    return {"status": status, "error": error, "structured": structured,
        "raw_model_output": response.raw_output if response is not None else getattr(failure, "raw_output", ""),
        "input_tokens": input_tokens, "output_tokens": reported_output_tokens, "total_tokens": total_tokens,
        "token_usage_known": total_tokens is not None,
        "latency_seconds": time.perf_counter() - started,
        "rendered_request_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
        "provider_invocations": 1, "provider_response_received": provider_response_received,
        "successful_provider_responses": int(provider_response_received),
        "provider_failure": status in {"transport_failure", "provider_failure"}}


def _count(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None


def _classify_saved_call(call: Mapping[str, Any]) -> dict[str, Any]:
    """Version a derived call classification while preserving raw provider bytes as text."""
    result = dict(call)
    raw = result.get("raw_model_output")
    envelope: Mapping[str, Any] = {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            envelope = parsed if isinstance(parsed, Mapping) else {}
        except json.JSONDecodeError:
            envelope = {}
    metadata = envelope
    message = envelope.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if isinstance(content, str):
        try:
            inner = json.loads(content)
            if isinstance(inner, Mapping):
                result["structured"] = dict(inner)
        except json.JSONDecodeError:
            pass
    done_reason = envelope.get("done_reason")
    if done_reason == "length":
        result.update({"status": "generation_limit_truncation", "provider_response_received": True,
            "successful_provider_responses": 1, "provider_failure": False,
            "input_tokens": _count(metadata.get("prompt_eval_count")),
            "output_tokens": _count(metadata.get("eval_count"))})
        input_tokens, output_tokens = result["input_tokens"], result["output_tokens"]
        result["total_tokens"] = (input_tokens + output_tokens
            if isinstance(input_tokens, int) and isinstance(output_tokens, int) else None)
        result["token_usage_known"] = result["total_tokens"] is not None
        result["acquisition_status"] = "generation_limit_truncation"
    elif done_reason is not None:
        result["status"] = "provider_response_received"
        result["provider_response_received"] = True
        result["successful_provider_responses"] = 1
        result["provider_failure"] = False
        result["acquisition_status"] = "provider_response_received"
    return result


def recover_requirement_acquisition(primary_ledger: Path, original_dir: Path,
                                    derived_dir: Path) -> dict[str, Any]:
    """Create an offline, provenance-bearing derived copy; never edits original ledgers."""
    primary_rows = [json.loads(line) for line in primary_ledger.read_text(encoding="utf-8").splitlines() if line]
    primary = {str(row["question_id"]): row for row in primary_rows}
    decompositions = _jsonl(original_dir / "decomposition.jsonl")
    coverages = _jsonl(original_dir / "coverage.jsonl")
    derived_dir.mkdir(parents=True, exist_ok=True)
    recovered_count = 0
    derived_coverage: list[dict[str, Any]] = []
    for row in coverages:
        item = dict(row)
        call = _classify_saved_call(row.get("call", {}))
        item["call"] = call
        item["acquisition_status"] = call.get("status", "unavailable")
        if (row.get("validation_error") == "blocked_by must identify a declared prerequisite"
                and isinstance(call.get("structured"), Mapping)):
            source_decomposition = next((record.get("decomposition") for record in decompositions
                if str(record.get("question_id")) == str(row.get("question_id"))), None)
            if isinstance(source_decomposition, Mapping):
                decomposition = validate_decomposition(source_decomposition)
                raw = dict(call["structured"])
                assessments = raw.get("assessments")
                if isinstance(assessments, list):
                    declared = {requirement.requirement_id: set(requirement.depends_on)
                                for requirement in decomposition.requirements}
                    cleaned = []
                    for assessment in assessments:
                        if isinstance(assessment, Mapping):
                            value = dict(assessment)
                            blocked = value.get("blocked_by")
                            if isinstance(blocked, list) and isinstance(value.get("requirement_id"), str):
                                allowed = declared.get(value["requirement_id"], set())
                                value["blocked_by"] = [entry for entry in blocked if entry in allowed]
                            cleaned.append(value)
                    raw["assessments"] = cleaned
                    try:
                        valid = validate_coverage(raw, decomposition, set(row.get("visible_evidence_ids", [])))
                    except ValueError:
                        valid = ()
                    if valid:
                        item["coverage"] = [asdict(entry) for entry in valid]
                        item["validation_error"] = None
                        item["acquisition_status"] = "recovered_dependency_metadata_v1"
                        item["recovery"] = {"version": "ua003d-coverage-recovery-v1",
                            "original_validation_error": row.get("validation_error"),
                            "operation": "remove blocked_by entries not declared as prerequisites; preserve all judgments and citations",
                            "original_response_sha256": hashlib.sha256(str(call.get("raw_model_output", "")).encode()).hexdigest(),
                            "recovered_fields": ["coverage.assessments"],
                            "limitations": "model judgments remain unverified; recovery changes only invalid dependency metadata"}
                        recovered_count += 1
        derived_coverage.append(item)
    derived_decomposition = []
    for row in decompositions:
        item = dict(row)
        item["call"] = _classify_saved_call(row.get("call", {}))
        item["acquisition_status"] = item["call"].get("status", "unavailable")
        derived_decomposition.append(item)
    for name, records in (("decomposition-derived-v2.jsonl", derived_decomposition),
                          ("coverage-derived-v2.jsonl", derived_coverage)):
        (derived_dir / name).write_text("".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            for record in records), encoding="utf-8")
    features = []
    by_d = {str(row["question_id"]): row for row in derived_decomposition}
    by_c = {str(row["question_id"]): row for row in derived_coverage}
    for qid, row in sorted(primary.items()):
        if row.get("partition") != "development":
            continue
        drow, crow = by_d.get(qid, {}), by_c.get(qid, {})
        result = row.get("investigation_result", {})
        evidence = [{"text": entry.get("content", "")} for entry in result.get("evidence", [])
                    if 1 in entry.get("model_visible_in_calls", [])]
        decomposition = (validate_decomposition(drow["decomposition"]) if drow.get("decomposition")
                         else RequirementDecomposition("unavailable", ()))
        coverage = tuple(RequirementCoverage(**entry) for entry in crow["coverage"]) if crow.get("coverage") else None
        features.append({"question_id": qid, "partition": "development",
            "feature": structured_feature_row(decomposition, coverage, evidence),
            "decomposition_status": drow.get("acquisition_status", "unavailable"),
            "coverage_status": crow.get("acquisition_status", "unavailable")})
    (derived_dir / "structured-features-derived-v2.jsonl").write_text("".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in features), encoding="utf-8")
    summary = {"schema_version": "ua003d-offline-derived-acquisition-v2", "inference_performed": False,
        "raw_ledgers_modified": False, "decomposition_rows": len(derived_decomposition),
        "coverage_rows": len(derived_coverage), "recovered_coverage_rows": recovered_count,
        "generation_limit_truncations": sum(row.get("call", {}).get("status") == "generation_limit_truncation"
                                             for row in derived_decomposition + derived_coverage),
        "known_tokens": sum(row.get("call", {}).get("total_tokens", 0) or 0
                             for row in derived_decomposition + derived_coverage),
        "usage_known_calls": sum(isinstance(row.get("call", {}).get("total_tokens"), int)
                                  for row in derived_decomposition + derived_coverage),
        "decomposition_original_failures": sum(row.get("decomposition") is None for row in derived_decomposition),
        "coverage_valid_after_recovery": sum(row.get("coverage") is not None for row in derived_coverage),
        "recovery_limitations": "no malformed evidence alias was normalized because exact identifier identity was not established"}
    (derived_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def run_requirement_acquisition(primary_ledger: Path, output_dir: Path, *, model: str = "qwen3:4b",
                                endpoint: str = "http://127.0.0.1:11434/api/chat", limit: int | None = None,
                                resume: bool = False,
                                provider_factory: Callable[[], LLMProvider] | None = None) -> dict[str, Any]:
    """Collect question-only decompositions and model coverage against saved visible evidence."""
    rows = [json.loads(line) for line in primary_ledger.read_text(encoding="utf-8").splitlines() if line]
    dev_rows = [row for row in rows if row.get("partition") == "development"
                and row.get("assignment_status") == "completed"]
    dev_rows.sort(key=lambda row: str(row["question_id"]))
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        dev_rows = sorted(dev_rows, key=lambda row: hashlib.sha256(
            f"ua003d-requirements-smoke-v1|{row['question_id']}".encode()).hexdigest())[:limit]
    provider = provider_factory() if provider_factory else OllamaProvider(model, endpoint=endpoint,
        num_ctx=8192, num_predict=384, temperature=0, timeout_seconds=120, keep_alive="30m", seed=17)
    runtime: Mapping[str, Any] = {}
    if isinstance(provider, OllamaProvider):
        runtime = provider.verify_model_metadata()
    output_dir.mkdir(parents=True, exist_ok=True)
    decomposition_path, coverage_path = output_dir / "decomposition.jsonl", output_dir / "coverage.jsonl"
    manifest_path = output_dir / "manifest.json"
    config = {"schema_version": "ua003d-requirements-acquisition-v1", "dataset": "HotpotQA distractor development",
        "primary_ledger_sha256": hashlib.sha256(primary_ledger.read_bytes()).hexdigest(),
        "question_ids": [row["question_id"] for row in dev_rows], "model": model,
        "model_digest": runtime.get("digest") if isinstance(runtime, Mapping) else None,
        "runtime_version": runtime.get("ollama_server_version") if isinstance(runtime, Mapping) else None,
        "generation": {"temperature": 0, "seed": 17, "num_ctx": 8192, "num_predict": 384},
        "decomposition_prompt": {"version": DECOMPOSITION_PROMPT_VERSION,
            "sha256": hashlib.sha256(DECOMPOSITION_PROMPT.encode()).hexdigest(),
            "schema_sha256": hashlib.sha256(DECOMPOSITION_SCHEMA.encode()).hexdigest()},
        "coverage_prompt": {"version": COVERAGE_PROMPT_VERSION,
            "sha256": hashlib.sha256(COVERAGE_PROMPT.encode()).hexdigest(),
            "schema_sha256": hashlib.sha256(COVERAGE_SCHEMA.encode()).hexdigest()},
        "acquisition_scope": "visible fixed-retrieval evidence only; no gold labels in either request"}
    config["execution_identity_sha256"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not resume:
            raise ValueError("Requirement output exists; use resume")
        if previous.get("execution_identity_sha256") != config["execution_identity_sha256"]:
            raise ValueError("Requirement resume configuration or evidence identity differs")
    elif resume and (decomposition_path.exists() or coverage_path.exists()):
        raise ValueError("Cannot resume requirement ledgers without a manifest")
    else:
        manifest_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    decompositions = {row["question_id"]: row for row in _jsonl(decomposition_path)}
    coverages = {row["question_id"]: row for row in _jsonl(coverage_path)}
    for index, row in enumerate(dev_rows, 1):
        qid = str(row["question_id"])
        decomposition_row = decompositions.get(qid)
        if decomposition_row is None:
            call = _provider_call(provider, DECOMPOSITION_PROMPT, {"question": row["question"]}, DECOMPOSITION_SCHEMA)
            try:
                validated = validate_decomposition(call["structured"]) if call.get("provider_response_received") else None
                error = None
            except ValueError as exc:
                validated, error = None, str(exc)
            call["acquisition_status"] = ("validated" if validated is not None else
                "generation_limit_truncation" if call.get("status") == "generation_limit_truncation" else
                "schema_validation_rejection" if call.get("provider_response_received") else call["status"])
            decomposition_row = {"question_id": qid, "question": row["question"],
                "source_question_id": row.get("source_question_id"), "partition": row["partition"],
                "case_type": row.get("case_type"), "decomposition": asdict(validated) if validated else None,
                "validation_error": error, "call": call}
            _append_jsonl(decomposition_path, decomposition_row)
            decompositions[qid] = decomposition_row
        if qid in coverages or decomposition_row.get("decomposition") is None:
            continue
        decomposition = validate_decomposition(decomposition_row["decomposition"])
        result = row["investigation_result"]
        evidence = [item for item in result.get("evidence", [])
                    if 1 in item.get("model_visible_in_calls", [])]
        visible_evidence_ids = {str(item.get("evidence_id")) for item in evidence}
        evidence_payload = [{"evidence_id": item.get("evidence_id"), "text": item.get("content", "")}
                            for item in evidence]
        call = _provider_call(provider, COVERAGE_PROMPT, {"question": row["question"],
            "requirements": [asdict(item) for item in decomposition.requirements],
            "visible_evidence": evidence_payload}, COVERAGE_SCHEMA)
        try:
            validated_coverage = (validate_coverage(call["structured"], decomposition, visible_evidence_ids)
                                  if call.get("provider_response_received") else None)
            error = None
        except ValueError as exc:
            validated_coverage, error = None, str(exc)
        call["acquisition_status"] = ("validated" if validated_coverage is not None else
            "generation_limit_truncation" if call.get("status") == "generation_limit_truncation" else
            "schema_validation_rejection" if call.get("provider_response_received") else call["status"])
        coverage_row = {"question_id": qid, "partition": row["partition"], "case_type": row.get("case_type"),
            "evidence_snapshot_sha256": hashlib.sha256(json.dumps(evidence, sort_keys=True,
                separators=(",", ":")).encode()).hexdigest(),
            "visible_evidence_ids": sorted(visible_evidence_ids),
            "coverage": [asdict(item) for item in validated_coverage] if validated_coverage else None,
            "validation_error": error, "call": call}
        _append_jsonl(coverage_path, coverage_row)
        coverages[qid] = coverage_row
        print(f"[{index}/{len(dev_rows)}] {qid}: decomposition valid; coverage {call['status']}", flush=True)
    by_decomposition = _jsonl(decomposition_path)
    by_coverage = {row["question_id"]: row for row in _jsonl(coverage_path)}
    feature_path = output_dir / "structured_features.jsonl"
    feature_rows = []
    for row in dev_rows:
        qid = str(row["question_id"])
        drow = decompositions.get(qid, {})
        crow = by_coverage.get(qid, {})
        result = row["investigation_result"]
        evidence = [{"text": item.get("content", "")} for item in result.get("evidence", [])
                    if 1 in item.get("model_visible_in_calls", [])]
        decomposition = (validate_decomposition(drow["decomposition"])
                         if drow.get("decomposition") else RequirementDecomposition("unavailable", ()))
        coverage = (tuple(RequirementCoverage(**item) for item in crow["coverage"])
                    if crow.get("coverage") else None)
        feature_rows.append({"question_id": qid, "partition": row["partition"], "case_type": row.get("case_type"),
            "feature": structured_feature_row(decomposition, coverage, evidence),
            "decomposition_status": drow.get("call", {}).get("status", "not_run"),
            "coverage_status": crow.get("call", {}).get("acquisition_status",
                                                           crow.get("call", {}).get("status", "not_run"))})
    feature_path.write_text("".join(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n" for item in feature_rows))
    summary = {"question_count": len(dev_rows), "decompositions_valid": sum(row.get("decomposition") is not None for row in by_decomposition),
        "coverage_valid": sum(row.get("coverage") is not None for row in by_coverage.values()),
        "decomposition_failures": sum(row.get("decomposition") is None for row in by_decomposition),
        "coverage_failures": sum(row.get("coverage") is None for row in by_coverage.values()),
        "decomposition_calls": len(by_decomposition), "coverage_calls": len(by_coverage),
        "provider_invocations": len(by_decomposition) + len(by_coverage),
        "successful_provider_responses": sum(row.get("call", {}).get("provider_response_received",
            row.get("call", {}).get("status") == "completed") for row in by_decomposition)
            + sum(row.get("call", {}).get("provider_response_received",
            row.get("call", {}).get("status") == "completed") for row in by_coverage.values()),
        "transport_failures": sum(row.get("call", {}).get("status") == "transport_failure" for row in by_decomposition)
            + sum(row.get("call", {}).get("status") == "transport_failure" for row in by_coverage.values()),
        "generation_limit_truncations": sum(row.get("call", {}).get("status") == "generation_limit_truncation" for row in by_decomposition)
            + sum(row.get("call", {}).get("status") == "generation_limit_truncation" for row in by_coverage.values()),
        "provider_failures": sum(row.get("call", {}).get("status") == "provider_failure" for row in by_decomposition)
            + sum(row.get("call", {}).get("status") == "provider_failure" for row in by_coverage.values()),
        "schema_validation_rejections": sum(row.get("call", {}).get("acquisition_status") == "schema_validation_rejection" for row in by_decomposition)
            + sum(row.get("call", {}).get("acquisition_status") == "schema_validation_rejection" for row in by_coverage.values()),
        "validated_acquisitions": sum(row.get("call", {}).get("acquisition_status") == "validated" for row in by_decomposition)
            + sum(row.get("call", {}).get("acquisition_status") == "validated" for row in by_coverage.values()),
        "known_token_sum": sum(int(row["call"]["total_tokens"]) for row in by_decomposition
            if isinstance(row.get("call", {}).get("total_tokens"), int))
            + sum(int(row["call"]["total_tokens"]) for row in by_coverage.values()
                if isinstance(row.get("call", {}).get("total_tokens"), int)),
        "known_token_count": sum(isinstance(row.get("call", {}).get("total_tokens"), int) for row in by_decomposition)
            + sum(isinstance(row.get("call", {}).get("total_tokens"), int) for row in by_coverage.values()),
        "token_measurement_coverage": (
            (sum(isinstance(row.get("call", {}).get("total_tokens"), int) for row in by_decomposition)
             + sum(isinstance(row.get("call", {}).get("total_tokens"), int) for row in by_coverage.values()))
            / max(1, len(by_decomposition) + len(by_coverage))),
        "measured_latency_seconds": sum(float(row["call"].get("latency_seconds", 0.0)) for row in by_decomposition)
            + sum(float(row["call"].get("latency_seconds", 0.0)) for row in by_coverage.values()),
        "model": model, "model_digest": config["model_digest"], "feature_version": STRUCTURED_FEATURE_VERSION}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    records: list[dict[str, Any]] = []
    for index, line in enumerate(lines, 1):
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            trailing = index == len(lines) and not text.endswith("\n")
            kind = "truncated trailing JSONL record" if trailing else "invalid JSONL record"
            raise ValueError(f"{kind} in {path} at line {index}; complete prior records were preserved") from exc
        if not isinstance(value, dict):
            raise ValueError(f"JSONL record in {path} at line {index} is not an object")
        records.append(value)
    return records


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


def export_requirement_review(primary_ledger: Path, decomposition_ledger: Path, output_path: Path,
                              key_path: Path, *, sample_size: int = 20,
                              seed: str = "ua003d-decomposition-review-v1") -> int:
    """Write a deterministic, unlabelled development-only decomposition review packet."""
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    primary = {str(row["question_id"]): row for row in
               (json.loads(line) for line in primary_ledger.read_text(encoding="utf-8").splitlines() if line)}
    eligible: list[dict[str, Any]] = []
    for row in _jsonl(decomposition_ledger):
        source = primary.get(str(row.get("question_id")))
        decomposition = row.get("decomposition")
        if (source is not None and source.get("partition") == "development"
                and isinstance(decomposition, dict) and isinstance(decomposition.get("requirements"), list)):
            eligible.append({"question_id": str(row["question_id"]), "question": source["question"],
                             "requirements": decomposition["requirements"],
                             "case_type": str(source.get("case_type", "unknown"))})
    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        strata[row["case_type"].split("/", 1)[0]].append(row)
    selected: list[dict[str, Any]] = []
    stratum_names = sorted(strata)
    base, remainder = divmod(sample_size, max(len(stratum_names), 1))
    for index, category in enumerate(stratum_names):
        quota = base + int(index < remainder)
        ordered = sorted(strata[category], key=lambda row: hashlib.sha256(
            f"{seed}|{row['question_id']}".encode()).hexdigest())
        selected.extend(ordered[:quota])
    if len(selected) < sample_size:
        used = {row["question_id"] for row in selected}
        rest = sorted((row for row in eligible if row["question_id"] not in used),
            key=lambda row: hashlib.sha256(f"{seed}|{row['question_id']}".encode()).hexdigest())
        selected.extend(rest[:sample_size - len(selected)])
    packet: list[dict[str, Any]] = []
    key: dict[str, str] = {}
    for row in selected[:sample_size]:
        review_id = "requirement-review-" + hashlib.sha256(
            f"{seed}|{row['question_id']}".encode()).hexdigest()[:12]
        key[review_id] = row["question_id"]
        packet.append({"review_id": review_id, "question": row["question"],
            "generated_requirements": row["requirements"],
            "assessment": {"addresses_question": None, "distinct_information_needs": None,
                "comparison_properties_preserved": None, "dependencies_appropriate": None,
                "unsupported_assumptions": None, "important_omissions": None, "explanation": ""}})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in packet))
    key_path.write_text(json.dumps({"seed": seed, "review_ids_to_question_ids": key}, indent=2, sort_keys=True) + "\n")
    return len(packet)


def run_requirement_support_models(observations_path: Path, requirement_features_path: Path,
                                   corpus_dir: Path, output_dir: Path, *, random_state: int = 37,
                                   bootstrap_resamples: int = 1000) -> dict[str, Any]:
    """Grouped development-only OOF comparison; never loads calibration/test partitions."""
    np, SimpleImputer, LogisticRegression, StratifiedGroupKFold, make_pipeline, StandardScaler, _union_groups = (
        _load_optional_modeling_stack())
    from .uncertainty import FEATURE_ALLOWLIST

    observations = json.loads(observations_path.read_text(encoding="utf-8"))["observations"]
    rows = [row for row in observations if row.get("partition") == "development"]
    if len(rows) != 138 or sum(bool(row["evidence_support"].get("complete_support_visible")) for row in rows) != 57:
        raise ValueError("Expected UA-003A development labels: 138 questions and 57 complete-support positives")
    feature_rows = {row["question_id"]: row["feature"] for row in _jsonl(requirement_features_path)}
    if set(feature_rows) != {row["question_id"] for row in rows}:
        raise ValueError("Requirement feature identities do not match all development questions")
    groups_by_id = _union_groups(rows, corpus_dir)
    groups = np.asarray([groups_by_id[str(row["question_id"])] for row in rows])
    y = np.asarray([int(bool(row["evidence_support"]["complete_support_visible"])) for row in rows])
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state).split(
        np.zeros((len(y), 1)), y, groups))
    retrieval_names = tuple(name for name in FEATURE_ALLOWLIST["A_retrieval_only"]
                            if name != "retrieved_passage_count")
    lexical_names = ("requirement_count", "dependent_requirement_count", "dependency_fraction",
                     "lexical_mean", "lexical_minimum", "lexical_dispersion")
    model_names = lexical_names + ("model_supported_fraction", "model_partial_fraction",
        "model_unresolved_fraction", "model_unresolved_dependency_fraction", "model_cited_fraction")
    configurations: dict[str, tuple[str, ...]] = {
        "retrieval_only": retrieval_names,
        "requirements_lexical": lexical_names,
        "requirements_model_coverage": model_names,
        "retrieval_plus_lexical_requirements": retrieval_names + lexical_names,
        "retrieval_plus_model_coverage": retrieval_names + model_names,
    }

    def value_for(row: Mapping[str, Any], name: str) -> float:
        retrieval = row["inference_features"]["A_retrieval_only"]
        feature = feature_rows[str(row["question_id"])]
        lexical = feature.get("lexical_requirement_coverage") or {}
        model = feature.get("model_requirement_coverage") or {}
        mapping = {"requirement_count": feature.get("requirement_count"),
            "dependent_requirement_count": feature.get("dependent_requirement_count"),
            "dependency_fraction": feature.get("dependency_fraction"),
            "lexical_mean": lexical.get("mean"), "lexical_minimum": lexical.get("minimum"),
            "lexical_dispersion": lexical.get("dispersion"),
            "model_supported_fraction": model.get("supported_fraction"),
            "model_partial_fraction": model.get("partial_fraction"),
            "model_unresolved_fraction": model.get("unsupported_or_unclear_fraction"),
            "model_unresolved_dependency_fraction": model.get("unresolved_dependency_fraction"),
            "model_cited_fraction": model.get("cited_visible_evidence_fraction")}
        value = retrieval.get(name) if name in retrieval_names else mapping.get(name)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) else float("nan")

    matrices = {label: np.asarray([[value_for(row, name) for name in names] for row in rows], dtype=float)
                for label, names in configurations.items()}
    folds_by_row = np.full(len(rows), -1, dtype=int)
    for fold_no, (_, test_index) in enumerate(folds):
        folds_by_row[test_index] = fold_no
    predictions: dict[str, Any] = {name: np.full(len(rows), np.nan) for name in configurations}
    predictions["constant_prevalence"] = np.full(len(rows), np.nan)
    coefficients: list[dict[str, Any]] = []
    fold_summaries: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fold_no, (train, test) in enumerate(folds):
        constant = float(y[train].mean())
        predictions["constant_prevalence"][test] = constant
        fold_summaries["constant_prevalence"].append({"fold": fold_no, "n": len(test),
            **_binary_metrics(y[test], np.full(len(test), constant))})
        for metric in configurations:
            estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=random_state))
            estimator.fit(matrices[metric][train], y[train])
            predictions[metric][test] = estimator.predict_proba(matrices[metric][test])[:, 1]
            probability = predictions[metric][test]
            fold_summaries[metric].append({"fold": fold_no, "n": len(test),
                **_binary_metrics(y[test], probability)})
            if metric in {"requirements_lexical", "requirements_model_coverage",
                          "retrieval_plus_lexical_requirements", "retrieval_plus_model_coverage"}:
                classifier = estimator.steps[-1][1]
                names = estimator[:-1].get_feature_names_out(list(configurations[metric]))
                coefficients.extend({"model": metric, "fold": fold_no, "feature": str(name),
                    "standardized_coefficient": float(coef)}
                    for name, coef in zip(names, classifier.coef_[0], strict=True))
    metrics_by_model: dict[str, Any] = {}
    for name, probability in predictions.items():
        pooled = _binary_metrics(y, probability)
        by_category: dict[str, Any] = {}
        for category in ("bridge", "comparison"):
            indexes = np.asarray([i for i, row in enumerate(rows)
                if str(row.get("case_category", row.get("case_type", ""))).split("/", 1)[0] == category],
                dtype=int)
            by_category[category] = {"n": len(indexes), "positives": int(y[indexes].sum()),
                "metrics": _binary_metrics(y[indexes], probability[indexes])
                if len(np.unique(y[indexes])) == 2 else None}
            if name == "constant_prevalence" and len(indexes):
                by_category[category]["theoretical_constant_score_discrimination"] = {
                    "auroc": 0.5, "average_precision": float(y[indexes].mean())}
        metrics_by_model[name] = {"pooled_oof": pooled, "folds": fold_summaries.get(name, []),
                                  "by_question_type": by_category}
        if name == "constant_prevalence":
            metrics_by_model[name]["theoretical_constant_score_discrimination"] = {
                "n": len(y), "prevalence": float(y.mean()), "auroc": 0.5,
                "average_precision": float(y.mean()),
                "interpretation": "constant score has no ranking variation; pooled_oof retains fold-specific training prevalences"}
    group_indices = {group: np.flatnonzero(groups == group) for group in sorted(set(groups.tolist()))}
    rng = np.random.default_rng(random_state)
    comparison_names = ("requirements_lexical", "requirements_model_coverage",
                        "retrieval_plus_lexical_requirements", "retrieval_plus_model_coverage")
    bootstrap: dict[str, dict[str, list[float]]] = {name: defaultdict(list) for name in comparison_names}
    for _ in range(bootstrap_resamples):
        sampled = rng.choice(list(group_indices), size=len(group_indices), replace=True)
        indexes = np.concatenate([group_indices[group] for group in sampled])
        if len(np.unique(y[indexes])) < 2:
            continue
        retrieval = _binary_metrics(y[indexes], predictions["retrieval_only"][indexes])
        for name in comparison_names:
            candidate = _binary_metrics(y[indexes], predictions[name][indexes])
            other = retrieval
            for metric in ("auroc", "average_precision", "brier_score", "log_loss"):
                bootstrap[name][metric].append(candidate[metric] - other[metric])
    paired = {}
    for name in comparison_names:
        baseline_name = "retrieval_only"
        baseline = metrics_by_model[baseline_name]["pooled_oof"]
        candidate = metrics_by_model[name]["pooled_oof"]
        paired[name + "-minus-" + baseline_name] = {metric: {
            "difference": candidate[metric] - baseline[metric],
            "group_bootstrap_95pct": [float(np.quantile(bootstrap[name][metric], .025)),
                                      float(np.quantile(bootstrap[name][metric], .975))],
            "valid_resamples": len(bootstrap[name][metric])}
            for metric in ("auroc", "average_precision", "brier_score", "log_loss")}

    complete_case_indexes = np.asarray([
        index for index, row in enumerate(rows)
        if isinstance(feature_rows[str(row["question_id"])].get("model_requirement_coverage"), dict)
        and feature_rows[str(row["question_id"])]["model_requirement_coverage"].get("assessment_available") is True
    ], dtype=int)
    complete_y = y[complete_case_indexes]
    complete_groups = groups[complete_case_indexes]
    complete_folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state).split(
        np.zeros((len(complete_y), 1)), complete_y, complete_groups))
    complete_predictions = {"retrieval_only": np.full(len(complete_y), np.nan),
                            "retrieval_plus_model_coverage": np.full(len(complete_y), np.nan)}
    complete_fold_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fold_no, (train, test) in enumerate(complete_folds):
        for model_name in complete_predictions:
            matrix = matrices[model_name][complete_case_indexes]
            estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=random_state))
            estimator.fit(matrix[train], complete_y[train])
            probability = estimator.predict_proba(matrix[test])[:, 1]
            complete_predictions[model_name][test] = probability
            complete_fold_rows[model_name].append({"fold": fold_no, "n": len(test),
                **_binary_metrics(complete_y[test], probability)})
    complete_metrics = {name: _binary_metrics(complete_y, probability)
                        for name, probability in complete_predictions.items()}
    complete_group_indices = {group: np.flatnonzero(complete_groups == group)
                              for group in sorted(set(complete_groups.tolist()))}
    complete_rng = np.random.default_rng(random_state + 1)
    complete_differences: dict[str, list[float]] = defaultdict(list)
    for _ in range(bootstrap_resamples):
        sampled_groups = complete_rng.choice(list(complete_group_indices), size=len(complete_group_indices), replace=True)
        indexes = np.concatenate([complete_group_indices[group] for group in sampled_groups])
        if len(np.unique(complete_y[indexes])) < 2:
            continue
        baseline = _binary_metrics(complete_y[indexes], complete_predictions["retrieval_only"][indexes])
        candidate = _binary_metrics(complete_y[indexes],
                                    complete_predictions["retrieval_plus_model_coverage"][indexes])
        for metric in ("auroc", "average_precision", "brier_score", "log_loss"):
            complete_differences[metric].append(candidate[metric] - baseline[metric])
    complete_case_comparison = {"n": len(complete_case_indexes), "positives": int(complete_y.sum()),
        "groups": len(complete_group_indices), "cv": "5-fold StratifiedGroupKFold, seed 37; coverage-valid cases only",
        "models": {name: {"pooled_oof": complete_metrics[name], "folds": complete_fold_rows[name]}
                   for name in complete_predictions},
        "retrieval_plus_model_coverage_minus_retrieval_only": {
            metric: {"difference": complete_metrics["retrieval_plus_model_coverage"][metric]
                             - complete_metrics["retrieval_only"][metric],
                "group_bootstrap_95pct": [float(np.quantile(complete_differences[metric], .025)),
                                          float(np.quantile(complete_differences[metric], .975))],
                "valid_resamples": len(complete_differences[metric])}
            for metric in ("auroc", "average_precision", "brier_score", "log_loss")}}
    summary = {"schema_version": "ua003d-requirement-support-models-v1", "target": "complete annotated support visible",
        "target_is_not": ["semantic sufficiency", "answer correctness", "expected value of further retrieval"],
        "partition": "development only", "n": len(rows), "positives": int(y.sum()),
        "groups": len(group_indices), "cv": {"method": "StratifiedGroupKFold", "folds": 5,
            "random_state": random_state, "shared_with": "UA-003B grouped retrieval-only model comparison"},
        "feature_configurations": {name: list(names) for name, names in configurations.items()},
        "feature_missingness": {name: int(np.isnan(matrix).sum()) for name, matrix in matrices.items()},
        "models": metrics_by_model, "paired_group_bootstrap": {"seed": random_state,
            "resamples_requested": bootstrap_resamples, "unit": "connected source-document group",
            "comparisons": paired, "limitation": "conditional on these OOF predictions; omits training-set uncertainty"},
        "model_coverage_complete_case_analysis": complete_case_comparison,
        "logistic_coefficients": coefficients,
        "calibration_or_internal_test_used": False,
        "interpretation": "Exploratory development-only associations; not causal and not external generalization."}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    prediction_rows = [{"question_id": str(row["question_id"]), "fold": int(folds_by_row[index]),
        "target": int(y[index]), "model": model_name, "probability": float(probability[index])}
        for model_name, probability in predictions.items() for index, row in enumerate(rows)]
    (output_dir / "oof_predictions.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in prediction_rows))
    (output_dir / "logistic_coefficients.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in coefficients))
    return summary


def _proper_metrics(labels: Any, probabilities: Any) -> dict[str, float]:
    import numpy as np
    from sklearn.metrics import brier_score_loss, log_loss

    clipped = np.clip(probabilities, 1e-7, 1 - 1e-7)
    return {"brier_score": float(brier_score_loss(labels, probabilities)),
            "log_loss": float(log_loss(labels, clipped, labels=[0, 1]))}


def _binary_metrics(labels: Any, probabilities: Any) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    return {"auroc": float(roc_auc_score(labels, probabilities)),
            "average_precision": float(average_precision_score(labels, probabilities)),
            **_proper_metrics(labels, probabilities)}


def select_simplified_requirement_diagnostic(rows: Sequence[Mapping[str, Any]], *,
                                             seed: str = "ua003e-simple-requirement-diagnostic-v1"
                                             ) -> list[Mapping[str, Any]]:
    """Select six questions in each bridge/comparison × support-complete stratum."""
    strata: dict[tuple[str, bool], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("partition") != "development":
            continue
        category = str(row.get("case_type", "")).split("/", 1)[0]
        complete = row.get("evaluation_labels", {}).get("complete_support_acquired")
        if category in {"bridge", "comparison"} and isinstance(complete, bool):
            strata[(category, complete)].append(row)
    selected: list[Mapping[str, Any]] = []
    for category, complete in (("bridge", True), ("bridge", False), ("comparison", True), ("comparison", False)):
        ordered = sorted(strata[(category, complete)], key=lambda row: hashlib.sha256(
            f"{seed}|{row['question_id']}".encode()).hexdigest())
        if len(ordered) < 6:
            raise ValueError(f"Cannot meet simplified requirement stratum {(category, complete)}: {len(ordered)} available")
        selected.extend(ordered[:6])
    return selected


def _simple_visible_context(primary_row: Mapping[str, Any]):
    from .contracts import EvidenceReference
    from .evidence_context import build_evidence_context
    result = primary_row["investigation_result"]
    evidence = result.get("evidence", [])
    references, records = [], []
    for item in evidence:
        raw = item["reference"]
        references.append(EvidenceReference(str(raw["source"]), str(raw["record_key"]), str(raw["field"]),
            str(raw["dataset_version"]), raw.get("snapshot"), raw.get("as_of"), tuple(raw.get("lineage", ()))))
        records.append({"id": str(raw["record_key"]), "text": str(item.get("content", ""))})
    version = references[0].dataset_version if references else "empty"
    snapshot = max((reference.snapshot or 0 for reference in references), default=0)
    context = build_evidence_context(references, records, snapshot=snapshot, dataset_version=version,
        tool_calls=1, max_records=24, max_bytes=12_000)
    payload = context.as_prompt_payload()
    raw_evidence = payload.get("evidence")
    alias_to_evidence: dict[str, str] = {}
    if isinstance(raw_evidence, list):
        for item in raw_evidence:
            if isinstance(item, Mapping) and all(isinstance(item.get(key), str)
                    for key in ("alias", "source", "record_key", "field")):
                alias_to_evidence[str(item["alias"])] = (
                    f"{item['source']}:{item['record_key']}:{item['field']}:snapshot:{item.get('snapshot')}")
    return context, alias_to_evidence


def _simple_feature_row(decomposition: SimpleDecomposition | None,
                        coverage: Sequence[SimpleRequirementCoverage] | None,
                        visible_evidence: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if decomposition is None:
        return {"feature_version": SIMPLIFIED_FEATURE_VERSION, "decomposition_available": False,
            "coverage_available": False, "requirement_count": None, "supported_fraction": None,
            "partially_supported_fraction": None, "unsupported_fraction": None, "unclear_fraction": None,
            "lexical_minimum": None, "lexical_mean": None, "lexical_dispersion": None}
    evidence_tokens = set(tokenize(" ".join(str(item.get("content", item.get("text", "")))
                                         for item in visible_evidence)))
    coverages = [len(set(tokenize(requirement.information_need)) & evidence_tokens)
                 / max(1, len(set(tokenize(requirement.information_need))))
                 for requirement in decomposition.requirements]
    model = {item.requirement_id: item.status for item in coverage or ()}
    count = len(decomposition.requirements)
    return {"feature_version": SIMPLIFIED_FEATURE_VERSION, "decomposition_available": True,
        "coverage_available": coverage is not None, "requirement_count": count,
        "supported_fraction": sum(value == "supported" for value in model.values()) / count if coverage is not None else None,
        "partially_supported_fraction": sum(value == "partially_supported" for value in model.values()) / count if coverage is not None else None,
        "unsupported_fraction": sum(value == "unsupported" for value in model.values()) / count if coverage is not None else None,
        "unclear_fraction": sum(value == "unclear" for value in model.values()) / count if coverage is not None else None,
        "lexical_minimum": min(coverages) if coverages else None,
        "lexical_mean": statistics.fmean(coverages) if coverages else None,
        "lexical_dispersion": statistics.pstdev(coverages) if len(coverages) > 1 else None}


def simple_requirement_acquisition_identity(rows: Sequence[Mapping[str, Any]], *,
        selected_ids: Sequence[str], model: str, runtime: Mapping[str, Any], partition: str,
        dataset_label: str) -> dict[str, Any]:
    """Return the exact execution identity without creating or changing artifacts."""
    by_id = {str(row["question_id"]): row for row in rows}
    evidence_hashes = {qid: hashlib.sha256(json.dumps(_simple_visible_context(by_id[qid])[0].as_prompt_payload(),
        sort_keys=True, separators=(",", ":")).encode()).hexdigest() for qid in selected_ids}
    body: dict[str, Any] = {"schema_version": "ua003e-simple-requirements-acquisition-v1",
        "dataset": dataset_label, "model": model, "model_digest": runtime.get("digest"),
        "runtime_version": runtime.get("ollama_server_version"),
        "generation": {"temperature": 0, "seed": 17, "num_ctx": 8192, "num_predict": 384,
                       "timeout_seconds": 120, "keep_alive": "30m"},
        "question_ids": list(selected_ids), "evidence_snapshot_sha256": evidence_hashes,
        "decomposition_prompt": {"version": SIMPLIFIED_DECOMPOSITION_PROMPT_VERSION,
            "sha256": hashlib.sha256(SIMPLIFIED_DECOMPOSITION_PROMPT.encode()).hexdigest(),
            "schema_sha256": hashlib.sha256(SIMPLIFIED_DECOMPOSITION_SCHEMA.encode()).hexdigest()},
        "coverage_prompt": {"version": SIMPLIFIED_COVERAGE_PROMPT_VERSION,
            "sha256": hashlib.sha256(SIMPLIFIED_COVERAGE_PROMPT.encode()).hexdigest(),
            "schema_sha256": hashlib.sha256(SIMPLIFIED_COVERAGE_SCHEMA.encode()).hexdigest()},
        "max_requirements": 4, "gold_labels_in_prompts": False}
    if partition != "development":
        body["partition"] = partition
    body["execution_identity_sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def run_simplified_requirement_acquisition(primary_ledger: Path, output_dir: Path, *,
        question_ids: Sequence[str] | None = None, limit: int | None = None,
        model: str = "qwen3:4b", endpoint: str = "http://127.0.0.1:11434/api/chat",
        resume: bool = False, seed_from: Path | None = None,
        provider_factory: Callable[[], LLMProvider] | None = None,
        partition: str = "development", dataset_label: str = "HotpotQA distractor development") -> dict[str, Any]:
    """Acquire versioned simplified requirements and model coverage on saved evidence only."""
    rows = [json.loads(line) for line in primary_ledger.read_text(encoding="utf-8").splitlines() if line]
    by_id = {str(row["question_id"]): row for row in rows}
    if partition not in {"development", "replication"}:
        raise ValueError("Simplified acquisition partition must be development or replication")
    eligible_rows = {qid: row for qid, row in by_id.items()
                     if row.get("partition") == partition and row.get("assignment_status") == "completed"}
    selected_ids = list(question_ids) if question_ids is not None else sorted(eligible_rows)
    if len(set(selected_ids)) != len(selected_ids) or any(qid not in eligible_rows for qid in selected_ids):
        raise ValueError(f"Simplified acquisition question IDs must be unique completed {partition} cases")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    selected = [eligible_rows[qid] for qid in selected_ids]
    provider = provider_factory() if provider_factory else OllamaProvider(model, endpoint=endpoint,
        num_ctx=8192, num_predict=384, temperature=0, timeout_seconds=120, keep_alive="30m", seed=17)
    runtime = provider.verify_model_metadata() if isinstance(provider, OllamaProvider) else {}
    identity_body = simple_requirement_acquisition_identity(selected, selected_ids=selected_ids,
        model=model, runtime=runtime, partition=partition, dataset_label=dataset_label)
    evidence_hashes = identity_body["evidence_snapshot_sha256"]
    seed_records: dict[str, list[dict[str, Any]]] = {"decomposition.jsonl": [], "coverage.jsonl": []}
    seed_identity: str | None = None
    if seed_from is not None:
        source_manifest_path = seed_from / "manifest.json"
        if not source_manifest_path.is_file():
            raise ValueError("Cannot seed simplified acquisition without a source manifest")
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        for field in ("model", "model_digest", "generation", "decomposition_prompt", "coverage_prompt",
                      "max_requirements"):
            if source_manifest.get(field) != identity_body.get(field):
                raise ValueError(f"Cannot seed simplified acquisition: incompatible {field}")
        seed_identity = str(source_manifest.get("execution_identity_sha256", "unavailable"))
        selected_set = set(selected_ids)
        for name in seed_records:
            for record in _jsonl(seed_from / name):
                qid = str(record.get("question_id"))
                if qid not in eligible_rows or qid not in selected_set:
                    continue
                if name == "decomposition.jsonl" and record.get("question") != eligible_rows[qid].get("question"):
                    raise ValueError("Cannot seed simplified acquisition: question text differs")
                if record.get("evidence_snapshot_sha256") not in {None, evidence_hashes[qid]}:
                    raise ValueError("Cannot seed simplified acquisition: evidence snapshot differs")
                seed_records[name].append(record)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    decomp_path, coverage_path = output_dir / "decomposition.jsonl", output_dir / "coverage.jsonl"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not resume or existing.get("execution_identity_sha256") != identity_body["execution_identity_sha256"]:
            raise ValueError("Simplified requirement acquisition resume identity is incompatible")
    elif resume and (decomp_path.exists() or coverage_path.exists()):
        raise ValueError("Cannot resume simplified requirement ledgers without manifest")
    else:
        manifest_path.write_text(json.dumps(identity_body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    decompositions = {str(row["question_id"]): row for row in _jsonl(decomp_path)}
    coverages = {str(row["question_id"]): row for row in _jsonl(coverage_path)}
    for name, destination, memory in (("decomposition.jsonl", decomp_path, decompositions),
                                      ("coverage.jsonl", coverage_path, coverages)):
        for record in seed_records[name]:
            qid = str(record.get("question_id"))
            if qid not in memory:
                reused = {**record, "acquisition_reused_from": str(seed_from),
                    "source_execution_identity_sha256": seed_identity}
                with destination.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(reused, ensure_ascii=False, sort_keys=True) + "\n")
                memory[qid] = reused
    new_calls = 0
    for index, row in enumerate(selected, 1):
        qid = str(row["question_id"])
        if qid not in decompositions:
            call = _provider_call(provider, SIMPLIFIED_DECOMPOSITION_PROMPT, {"question": row["question"]},
                                  SIMPLIFIED_DECOMPOSITION_SCHEMA)
            try:
                decomposition = validate_simple_decomposition(call["structured"]) if call.get("provider_response_received") else None
                error = None
            except ValueError as exc:
                decomposition, error = None, str(exc)
            call["acquisition_status"] = ("validated" if decomposition else
                "generation_limit_truncation" if call.get("status") == "generation_limit_truncation" else
                "schema_validation_rejection" if call.get("provider_response_received") else call["status"])
            record = {"question_id": qid, "partition": partition, "case_type": row.get("case_type"),
                "question": row["question"], "decomposition": asdict(decomposition) if decomposition else None,
                "validation_error": error or (call.get("error") if decomposition is None else None), "call": call}
            with decomp_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            decompositions[qid] = record
            new_calls += 1
            if limit is not None and new_calls >= limit:
                break
        if qid in coverages or decompositions[qid].get("decomposition") is None:
            continue
        if limit is not None and new_calls >= limit:
            break
        context, alias_to_evidence = _simple_visible_context(row)
        visible_payload = context.as_prompt_payload()["evidence"]
        decomposition = validate_simple_decomposition(decompositions[qid]["decomposition"])
        call = _provider_call(provider, SIMPLIFIED_COVERAGE_PROMPT, {"question": row["question"],
            "requirements": [asdict(item) for item in decomposition.requirements],
            "visible_evidence": [{"alias": item["alias"], "text": item["record"].get("text", "")}
                                 for item in visible_payload]}, SIMPLIFIED_COVERAGE_SCHEMA)
        try:
            coverage = validate_simple_coverage(call["structured"], decomposition, alias_to_evidence) \
                if call.get("provider_response_received") else None
            error = None
        except ValueError as exc:
            coverage, error = None, str(exc)
        call["acquisition_status"] = ("validated" if coverage else
            "generation_limit_truncation" if call.get("status") == "generation_limit_truncation" else
            "schema_validation_rejection" if call.get("provider_response_received") else call["status"])
        record = {"question_id": qid, "partition": partition, "case_type": row.get("case_type"),
            "evidence_snapshot_sha256": evidence_hashes[qid], "visible_evidence_ids": sorted(alias_to_evidence.values()),
            "coverage": [asdict(item) for item in coverage] if coverage else None,
            "validation_error": error or (call.get("error") if coverage is None else None), "call": call}
        with coverage_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        coverages[qid] = record
        new_calls += 1
        print(f"[{index}/{len(selected)}] {qid}: decomposition={decompositions[qid].get('call', {}).get('acquisition_status')} coverage={call['acquisition_status']}", flush=True)
        if limit is not None and new_calls >= limit:
            break
    features = []
    for row in selected:
        qid = str(row["question_id"])
        drow, crow = decompositions.get(qid, {}), coverages.get(qid, {})
        dvalue = validate_simple_decomposition(drow["decomposition"]) if drow.get("decomposition") else None
        cvalue = tuple(SimpleRequirementCoverage(**item) for item in crow["coverage"]) if crow.get("coverage") else None
        visible = [item for item in row["investigation_result"].get("evidence", [])
                   if 1 in item.get("model_visible_in_calls", [])]
        features.append({"question_id": qid, "partition": partition,
            "feature": _simple_feature_row(dvalue, cvalue, visible),
            "decomposition_status": drow.get("call", {}).get("acquisition_status", "not_run"),
            "coverage_status": crow.get("call", {}).get("acquisition_status", "not_run")})
    (output_dir / "features.jsonl").write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in features))
    all_calls = [record.get("call", {}) for record in list(decompositions.values()) + list(coverages.values())]
    summary = {"schema_version": "ua003e-simple-requirements-summary-v1", "assigned_questions": len(selected),
        "decomposition_calls": len(decompositions), "coverage_calls": len(coverages),
        "valid_decompositions": sum(record.get("decomposition") is not None for record in decompositions.values()),
        "valid_coverage": sum(record.get("coverage") is not None for record in coverages.values()),
        "provider_invocations": len(all_calls),
        "successful_provider_responses": sum(call.get("provider_response_received") is True for call in all_calls),
        "generation_limit_truncations": sum(call.get("status") == "generation_limit_truncation" for call in all_calls),
        "schema_validation_rejections": sum(call.get("acquisition_status") == "schema_validation_rejection" for call in all_calls),
        "reused_decomposition_assignments": sum(bool(record.get("acquisition_reused_from"))
            for record in decompositions.values()),
        "reused_coverage_assignments": sum(bool(record.get("acquisition_reused_from"))
            for record in coverages.values()),
        "reused_question_ids": sorted({qid for qid, record in list(decompositions.items()) + list(coverages.items())
            if record.get("acquisition_reused_from")}),
        "execution_call_limit": limit,
        "known_tokens": sum(int(call.get("total_tokens") or 0) for call in all_calls),
        "usage_known_calls": sum(isinstance(call.get("total_tokens"), int) for call in all_calls),
        "latency_seconds": sum(float(call.get("latency_seconds", 0)) for call in all_calls),
        "model": model, "model_digest": runtime.get("digest"), "feature_version": SIMPLIFIED_FEATURE_VERSION,
        "inference_uses_gold_labels": False}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def run_simplified_support_models(observations_path: Path, primary_ledger: Path,
        original_features_path: Path, recovered_features_path: Path, simplified_features_path: Path,
        corpus_dir: Path, output_dir: Path, *, bootstrap_resamples: int = 1000,
        bootstrap_seed: int = 37003) -> dict[str, Any]:
    """Compare old and simplified structured signals on the shared development folds."""
    np, SimpleImputer, LogisticRegression, StratifiedGroupKFold, make_pipeline, StandardScaler, _union_groups = (
        _load_optional_modeling_stack())
    from .uncertainty import FEATURE_ALLOWLIST
    observations = json.loads(observations_path.read_text(encoding="utf-8"))["observations"]
    rows = [row for row in observations if row.get("partition") == "development"]
    if len(rows) != 138 or sum(bool(row["evidence_support"].get("complete_support_visible")) for row in rows) != 57:
        raise ValueError("Expected the 138-question development support target")
    primary = {str(row["question_id"]): row for row in _jsonl(primary_ledger)}
    if any(qid not in primary or primary[qid].get("assignment_status") != "completed"
            for qid in (str(item["question_id"]) for item in rows)):
        raise ValueError("Primary ledger does not match the development questions")
    old_by = {str(row["question_id"]): row["feature"] for row in _jsonl(original_features_path)}
    recovered_by = {str(row["question_id"]): row["feature"] for row in _jsonl(recovered_features_path)}
    simple_by = {str(row["question_id"]): row["feature"] for row in _jsonl(simplified_features_path)}
    qids = [str(row["question_id"]) for row in rows]
    if any(set(values) != set(qids) for values in (old_by, recovered_by, simple_by)):
        raise ValueError("Structured feature records do not align with all development questions")
    groups_map = _union_groups(rows, corpus_dir)
    groups = np.asarray([groups_map[qid] for qid in qids])
    y = np.asarray([int(bool(row["evidence_support"].get("complete_support_visible"))) for row in rows])
    retrieval_names = tuple(name for name in FEATURE_ALLOWLIST["A_retrieval_only"]
                            if name != "retrieved_passage_count")
    old_names = ("requirement_count", "dependent_requirement_count", "dependency_fraction", "lexical_mean",
        "lexical_minimum", "lexical_dispersion", "model_supported_fraction", "model_partial_fraction",
        "model_unresolved_fraction", "model_unresolved_dependency_fraction", "model_cited_fraction")
    simple_counts = ("requirement_count",)
    simple_lexical = ("lexical_minimum", "lexical_mean", "lexical_dispersion")
    simple_model = ("supported_fraction", "partially_supported_fraction", "unsupported_fraction", "unclear_fraction")
    simple_all = simple_counts + simple_lexical + simple_model
    success_names = ("decomposition_available", "coverage_available")
    configurations = {
        "retrieval_only": ("retrieval", retrieval_names),
        "original_structured": ("original", old_names),
        "recovered_structured": ("recovered", old_names),
        "simplified_requirement_counts": ("simple", simple_counts),
        "simplified_lexical_coverage": ("simple", simple_lexical),
        "simplified_model_coverage": ("simple", simple_model),
        "simplified_supported_fraction_only": ("simple", ("supported_fraction",)),
        "simplified_model_plus_indicators": ("simple", simple_model + success_names),
        "simplified_all_structured": ("simple", simple_all + success_names),
        "simplified_all_no_indicators": ("simple", simple_all),
        "retrieval_plus_simplified": ("combined", retrieval_names + simple_all + success_names),
        "success_indicators_only": ("simple", success_names),
    }

    def number(value: object) -> float:
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) \
            and math.isfinite(float(value)) else float("nan")

    def old_value(feature: Mapping[str, Any], name: str) -> float:
        lexical = feature.get("lexical_requirement_coverage") or {}
        model = feature.get("model_requirement_coverage") or {}
        values = {"requirement_count": feature.get("requirement_count"),
            "dependent_requirement_count": feature.get("dependent_requirement_count"),
            "dependency_fraction": feature.get("dependency_fraction"), "lexical_mean": lexical.get("mean"),
            "lexical_minimum": lexical.get("minimum"), "lexical_dispersion": lexical.get("dispersion"),
            "model_supported_fraction": model.get("supported_fraction"),
            "model_partial_fraction": model.get("partial_fraction"),
            "model_unresolved_fraction": model.get("unsupported_or_unclear_fraction"),
            "model_unresolved_dependency_fraction": model.get("unresolved_dependency_fraction"),
            "model_cited_fraction": model.get("cited_visible_evidence_fraction")}
        return number(values.get(name))

    def simple_value(feature: Mapping[str, Any], name: str) -> float:
        if name == "decomposition_available":
            return float(feature.get(name) is True)
        if name == "coverage_available":
            return float(feature.get(name) is True)
        return number(feature.get(name))

    matrices: dict[str, Any] = {}
    names_by_config: dict[str, tuple[str, ...]] = {}
    for config_name, (source, names) in configurations.items():
        names_by_config[config_name] = names
        matrix_rows = []
        for qid, observation in zip(qids, rows, strict=True):
            if source == "retrieval":
                values = observation["inference_features"]["A_retrieval_only"]
                matrix_rows.append([number(values.get(name)) for name in names])
            elif source == "original":
                matrix_rows.append([old_value(old_by[qid], name) for name in names])
            elif source == "recovered":
                matrix_rows.append([old_value(recovered_by[qid], name) for name in names])
            else:
                feature = simple_by[qid]
                simple = [simple_value(feature, name) for name in names if name not in retrieval_names]
                if source == "combined":
                    retrieval = observation["inference_features"]["A_retrieval_only"]
                    simple = [number(retrieval.get(name)) for name in retrieval_names] + simple
                matrix_rows.append(simple)
        matrices[config_name] = np.asarray(matrix_rows, dtype=float)
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=37).split(
        np.zeros((len(y), 1)), y, groups))
    predictions: dict[str, Any] = {name: np.full(len(y), np.nan) for name in configurations}
    predictions["constant_baseline"] = np.full(len(y), np.nan)
    fold_ids = np.full(len(y), -1, dtype=int)
    fold_results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fold_index, (train, test) in enumerate(folds):
        fold_ids[test] = fold_index
        constant = float(y[train].mean())
        predictions["constant_baseline"][test] = constant
        fold_results["constant_baseline"].append({"fold": fold_index, "n": len(test),
            **_binary_metrics(y[test], np.full(len(test), constant))})
        for name, matrix in matrices.items():
            estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=37))
            estimator.fit(matrix[train], y[train])
            probability = estimator.predict_proba(matrix[test])[:, 1]
            predictions[name][test] = probability
            fold_results[name].append({"fold": fold_index, "n": len(test), **_binary_metrics(y[test], probability)})
    models: dict[str, dict[str, Any]] = {
        name: {"pooled_oof": _binary_metrics(y, probability), "folds": fold_results[name]}
        for name, probability in predictions.items()}
    paired_names = ("success_indicators_only", "original_structured", "recovered_structured",
        "simplified_model_coverage", "simplified_supported_fraction_only",
        "simplified_model_plus_indicators", "simplified_all_structured", "simplified_all_no_indicators",
        "retrieval_plus_simplified")
    group_indexes = {group: np.flatnonzero(groups == group) for group in sorted(set(groups.tolist()))}
    rng = np.random.default_rng(bootstrap_seed)
    paired: dict[str, Any] = {}
    for candidate_name in (*paired_names, "simplified_model_plus_indicators"):
        diffs: dict[str, list[float]] = defaultdict(list)
        for _ in range(bootstrap_resamples):
            chosen_groups = rng.choice(list(group_indexes), size=len(group_indexes), replace=True)
            indexes = np.concatenate([group_indexes[group] for group in chosen_groups])
            if len(np.unique(y[indexes])) < 2:
                continue
            candidate = _binary_metrics(y[indexes], predictions[candidate_name][indexes])
            baseline = _binary_metrics(y[indexes], predictions["retrieval_only"][indexes])
            for metric in ("auroc", "average_precision", "brier_score", "log_loss"):
                diffs[metric].append(candidate[metric] - baseline[metric])
        paired[candidate_name + "-minus-retrieval_only"] = {metric: {
            "difference": models[candidate_name]["pooled_oof"][metric] - models["retrieval_only"]["pooled_oof"][metric],
            "group_bootstrap_95pct": [float(np.quantile(diffs[metric], .025)),
                                      float(np.quantile(diffs[metric], .975))],
            "valid_resamples": len(diffs[metric])} for metric in
            ("auroc", "average_precision", "brier_score", "log_loss")}
        if candidate_name == "simplified_model_plus_indicators":
            indicator_differences: dict[str, list[float]] = defaultdict(list)
            for _ in range(bootstrap_resamples):
                chosen_groups = rng.choice(list(group_indexes), size=len(group_indexes), replace=True)
                indexes = np.concatenate([group_indexes[group] for group in chosen_groups])
                if len(np.unique(y[indexes])) < 2:
                    continue
                candidate = _binary_metrics(y[indexes], predictions[candidate_name][indexes])
                baseline = _binary_metrics(y[indexes], predictions["success_indicators_only"][indexes])
                for metric in ("auroc", "average_precision", "brier_score", "log_loss"):
                    indicator_differences[metric].append(candidate[metric] - baseline[metric])
            paired[candidate_name + "-minus-success_indicators_only"] = {metric: {
                "difference": models[candidate_name]["pooled_oof"][metric]
                    - models["success_indicators_only"]["pooled_oof"][metric],
                "group_bootstrap_95pct": [float(np.quantile(indicator_differences[metric], .025)),
                                          float(np.quantile(indicator_differences[metric], .975))],
                "valid_resamples": len(indicator_differences[metric])}
                for metric in ("auroc", "average_precision", "brier_score", "log_loss")}
    complete_indexes = np.asarray([index for index, qid in enumerate(qids)
        if simple_by[qid].get("coverage_available") is True], dtype=int)
    complete_rows: dict[str, Any] = {"n": len(complete_indexes),
        "complete_support_positives": int(y[complete_indexes].sum()), "refits": {},
        "subsets_of_full_oof": {name: _binary_metrics(y[complete_indexes], predictions[name][complete_indexes])
            for name in ("simplified_supported_fraction_only", "simplified_all_no_indicators")}}
    for name in ("simplified_supported_fraction_only", "simplified_all_no_indicators"):
        matrix = matrices[name][complete_indexes]
        labels = y[complete_indexes]
        case_groups = groups[complete_indexes]
        refit_oof = np.full(len(complete_indexes), np.nan)
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=37)
        for train, test in splitter.split(matrix, labels, case_groups):
            estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                keep_empty_features=True), StandardScaler(), LogisticRegression(C=1.0,
                max_iter=2000, random_state=37))
            estimator.fit(matrix[train], labels[train])
            refit_oof[test] = estimator.predict_proba(matrix[test])[:, 1]
        complete_rows["refits"][name] = _binary_metrics(labels, refit_oof)
    robustness: dict[str, Any] = {"seed_values": list(range(20)), "models": {}}
    for name in ("simplified_supported_fraction_only", "simplified_all_no_indicators"):
        seed_metrics = []
        for seed_value in range(20):
            fold_oof = np.full(len(rows), np.nan)
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed_value)
            for train, test in splitter.split(matrices[name], y, groups):
                estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                    keep_empty_features=True), StandardScaler(), LogisticRegression(C=1.0,
                    max_iter=2000, random_state=37))
                estimator.fit(matrices[name][train], y[train])
                fold_oof[test] = estimator.predict_proba(matrices[name][test])[:, 1]
            seed_metrics.append(_binary_metrics(y, fold_oof))
        robustness["models"][name] = {metric: {"mean": float(np.mean([item[metric] for item in seed_metrics])),
            "sd": float(np.std([item[metric] for item in seed_metrics], ddof=1))}
            for metric in ("auroc", "average_precision", "brier_score", "log_loss")}
    rng_shuffle = np.random.default_rng(37003)
    coverage_matrix = matrices["simplified_model_coverage"].copy()
    valid_coverage = np.asarray([simple_by[qid].get("coverage_available") is True for qid in qids])
    shuffled_metrics: list[dict[str, float]] = []
    for _ in range(20):
        shuffled = coverage_matrix.copy()
        order = rng_shuffle.permutation(np.flatnonzero(valid_coverage))
        shuffled[valid_coverage] = coverage_matrix[order]
        fold_oof = np.full(len(rows), np.nan)
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=37)
        for train, test in splitter.split(shuffled, y, groups):
            estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                keep_empty_features=True), StandardScaler(), LogisticRegression(C=1.0,
                max_iter=2000, random_state=37))
            estimator.fit(shuffled[train], y[train])
            fold_oof[test] = estimator.predict_proba(shuffled[test])[:, 1]
        shuffled_metrics.append(_binary_metrics(y, fold_oof))
    coverage_shuffle = {metric: {"mean": float(np.mean([item[metric] for item in shuffled_metrics])),
        "sd": float(np.std([item[metric] for item in shuffled_metrics], ddof=1))}
        for metric in ("auroc", "average_precision", "brier_score", "log_loss")}
    by_type: dict[str, Any] = {}
    for model_name, probability in predictions.items():
        by_type[model_name] = {}
        for case_type in ("bridge", "comparison"):
            indexes = np.asarray([index for index, row in enumerate(rows)
                if str(row.get("case_category", row.get("case_type", ""))).split("/", 1)[0] == case_type], dtype=int)
            by_type[model_name][case_type] = {"n": len(indexes), "positives": int(y[indexes].sum()),
                "metrics": _binary_metrics(y[indexes], probability[indexes])
                    if len(np.unique(y[indexes])) == 2 else None}
    summary = {"schema_version": "ua003e-simple-support-models-v1", "target": "complete model-visible annotated support",
        "target_is_not": ["semantic sufficiency", "answer correctness", "expected value of further retrieval"],
        "partition": "development only", "n": len(rows), "positives": int(y.sum()),
        "groups": len(group_indexes), "cv": {"method": "StratifiedGroupKFold", "folds": 5, "random_state": 37,
            "same_grouping_and_fold_seed_as_prior_support_models": True},
        "features": {name: list(names_by_config.get(name, ())) for name in configurations},
        "feature_availability": {"simple_decomposition": sum(simple_by[qid].get("decomposition_available") is True for qid in qids),
            "simple_coverage": sum(simple_by[qid].get("coverage_available") is True for qid in qids),
            "original_coverage": sum((old_by[qid].get("model_requirement_coverage") or {}).get("assessment_available") is True for qid in qids),
            "recovered_coverage": sum((recovered_by[qid].get("model_requirement_coverage") or {}).get("assessment_available") is True for qid in qids)},
        "models": models, "by_question_type": by_type,
        "complete_case_analysis": complete_rows, "twenty_seed_robustness": robustness,
        "coverage_value_shuffling": {"valid_rows_only": int(valid_coverage.sum()),
            "missingness_pattern_preserved": True, "joint_status_rows_permuted": True,
            "permutations": len(shuffled_metrics), "seed": 37003, "metrics": coverage_shuffle},
        "paired_group_bootstrap": {"seed": bootstrap_seed, "resamples_requested": bootstrap_resamples,
            "unit": "connected source-document group", "comparisons": paired,
            "limitation": "conditions on OOF predictions and omits model-training uncertainty"},
        "calibration_or_internal_test_used": False,
        "interpretation": "development-only exploratory signal comparison; not semantic support or generalization"}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    oof = [{"question_id": qid, "fold": int(fold_ids[index]), "target": int(y[index]),
        "model": name, "probability": float(probability[index])}
        for name, probability in predictions.items() for index, qid in enumerate(qids)]
    (output_dir / "oof_predictions.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in oof))
    return summary


def run_missingness_ablation(observations_path: Path, requirement_features_path: Path,
                             corpus_dir: Path, output_path: Path, *,
                             seeds: Sequence[int] = (37, *range(19)),
                             bootstrap_resamples: int = 1000) -> dict[str, Any]:
    """Offline grouped development ablation of structured signals and missingness."""
    np, SimpleImputer, LogisticRegression, StratifiedGroupKFold, make_pipeline, StandardScaler, _union_groups = (
        _load_optional_modeling_stack())
    observations = json.loads(observations_path.read_text(encoding="utf-8"))["observations"]
    rows = [row for row in observations if row.get("partition") == "development"]
    feature_rows = {str(row["question_id"]): row["feature"] for row in _jsonl(requirement_features_path)}
    if len(rows) != 138 or len(feature_rows) != 138:
        raise ValueError("UA-003D ablation requires all 138 development cases")
    groups_by_id = _union_groups(rows, corpus_dir)
    groups = np.asarray([groups_by_id[str(row["question_id"])] for row in rows])
    y = np.asarray([int(bool(row["evidence_support"].get("complete_support_visible"))) for row in rows])
    retrieval_names = tuple(name for name in __import__(
        "packages.agent_core.uncertainty", fromlist=["FEATURE_ALLOWLIST"]).FEATURE_ALLOWLIST[
            "A_retrieval_only"] if name != "retrieved_passage_count")
    count_names = ("requirement_count", "dependent_requirement_count")
    lexical_names = ("lexical_mean", "lexical_minimum", "lexical_dispersion")
    model_names = ("model_supported_fraction", "model_partial_fraction", "model_unresolved_fraction",
                   "model_unresolved_dependency_fraction", "model_cited_fraction")
    structured_names = count_names + lexical_names + model_names

    def values(row: Mapping[str, Any]) -> dict[str, float]:
        feature = feature_rows[str(row["question_id"])]
        lexical = feature.get("lexical_requirement_coverage") or {}
        model = feature.get("model_requirement_coverage") or {}
        retrieval = row["inference_features"]["A_retrieval_only"]
        raw = {"requirement_count": feature.get("requirement_count"),
            "dependent_requirement_count": feature.get("dependent_requirement_count"),
            "lexical_mean": lexical.get("mean"), "lexical_minimum": lexical.get("minimum"),
            "lexical_dispersion": lexical.get("dispersion"),
            "model_supported_fraction": model.get("supported_fraction"),
            "model_partial_fraction": model.get("partial_fraction"),
            "model_unresolved_fraction": model.get("unsupported_or_unclear_fraction"),
            "model_unresolved_dependency_fraction": model.get("unresolved_dependency_fraction"),
            "model_cited_fraction": model.get("cited_visible_evidence_fraction")}
        result = {name: (float(value) if isinstance(value, (int, float)) and not isinstance(value, bool)
                         and math.isfinite(float(value)) else float("nan")) for name, value in raw.items()}
        result.update({name: (float(retrieval[name]) if isinstance(retrieval.get(name), (int, float))
                              and math.isfinite(float(retrieval[name])) else float("nan"))
                       for name in retrieval_names})
        result["decomposition_available"] = float(feature.get("decomposition_available") is True)
        result["coverage_available"] = float(model.get("assessment_available") is True)
        return result

    value_rows = [values(row) for row in rows]
    missing_names = structured_names
    configurations: dict[str, tuple[str, ...]] = {
        "all_missingness_indicators": tuple(f"missing_{name}" for name in missing_names),
        "decomposition_coverage_success_indicators": ("decomposition_available", "coverage_available"),
        "requirement_dependency_counts": count_names,
        "lexical_requirement_coverage": lexical_names,
        "model_coverage": model_names,
        "model_coverage_plus_indicators": model_names + ("decomposition_available", "coverage_available")
            + tuple(f"missing_{name}" for name in model_names),
        "all_structured_plus_indicators": structured_names + ("decomposition_available", "coverage_available")
            + tuple(f"missing_{name}" for name in missing_names),
        "all_structured_without_explicit_indicators": structured_names,
    }
    matrices: dict[str, Any] = {}
    for label, names in configurations.items():
        matrix_rows = []
        for row_values in value_rows:
            matrix_rows.append([
                float(not isinstance(row_values.get(name[8:]), float)
                      or math.isnan(row_values[name[8:]])) if name.startswith("missing_")
                else row_values.get(name, float("nan")) for name in names
            ])
        matrices[label] = np.asarray(matrix_rows, dtype=float)
    matrices["single_bm25_score"] = np.asarray([[row_values.get("bm25_top_score", float("nan"))]
                                                 for row_values in value_rows])
    matrices["constant_baseline"] = np.zeros((len(rows), 1))
    matrices["retrieval_only"] = np.asarray([[row_values.get(name, float("nan")) for name in retrieval_names]
                                               for row_values in value_rows])
    model_labels = ["constant_baseline", "single_bm25_score", "retrieval_only", *configurations]
    seed_results: dict[str, list[dict[str, float]]] = {name: [] for name in model_labels}
    reference_oof: dict[str, Any] = {}
    reference_folds: Any | None = None
    for seed in seeds:
        folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=int(seed)).split(
            np.zeros((len(y), 1)), y, groups))
        fold_ids = np.full(len(y), -1, dtype=int)
        for fold_no, (_, test) in enumerate(folds):
            fold_ids[test] = fold_no
        if int(seed) == 37 or reference_folds is None:
            reference_folds = fold_ids.copy()
        for name in model_labels:
            probabilities = np.full(len(y), np.nan)
            for train, test in folds:
                if name == "constant_baseline":
                    probabilities[test] = float(y[train].mean())
                else:
                    estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                        keep_empty_features=True), StandardScaler(), LogisticRegression(C=1.0,
                        max_iter=2000, random_state=int(seed)))
                    estimator.fit(matrices[name][train], y[train])
                    probabilities[test] = estimator.predict_proba(matrices[name][test])[:, 1]
            seed_results[name].append(_binary_metrics(y, probabilities))
            if int(seed) == 37 or (int(seed) == seeds[0] and name not in reference_oof):
                reference_oof[name] = probabilities.copy()
    models: dict[str, Any] = {}
    for name, outcomes in seed_results.items():
        metrics = outcomes[0]
        models[name] = {"metrics_first_seed": metrics,
            "seed_mean": {metric: float(np.mean([row[metric] for row in outcomes])) for metric in metrics},
            "seed_sd": {metric: float(np.std([row[metric] for row in outcomes], ddof=1)) for metric in metrics},
            "seed_count": len(outcomes), "seed_metrics": outcomes}
    groups_to_indexes = {group: np.flatnonzero(groups == group) for group in sorted(set(groups.tolist()))}
    paired_differences: dict[str, Any] = {}
    if 37 not in seeds or not reference_oof:
        raise ValueError("robustness seed set must include the existing grouped-CV seed 37")
    primary_comparisons = {
        "all_missingness_indicators-minus-constant_baseline": ("all_missingness_indicators", "constant_baseline"),
        "decomposition_coverage_success_indicators-minus-constant_baseline":
            ("decomposition_coverage_success_indicators", "constant_baseline"),
        "model_coverage_plus_indicators-minus-decomposition_coverage_success_indicators":
            ("model_coverage_plus_indicators", "decomposition_coverage_success_indicators"),
        "all_structured_plus_indicators-minus-decomposition_coverage_success_indicators":
            ("all_structured_plus_indicators", "decomposition_coverage_success_indicators"),
        "all_structured_without_explicit_indicators-minus-decomposition_coverage_success_indicators":
            ("all_structured_without_explicit_indicators", "decomposition_coverage_success_indicators"),
    }
    paired_rng = np.random.default_rng(37003)
    for label, (candidate_name, baseline_name) in primary_comparisons.items():
        differences: dict[str, list[float]] = defaultdict(list)
        for _ in range(bootstrap_resamples):
            sampled_groups = paired_rng.choice(list(groups_to_indexes), size=len(groups_to_indexes), replace=True)
            indexes = np.concatenate([groups_to_indexes[group] for group in sampled_groups])
            if len(np.unique(y[indexes])) < 2:
                continue
            candidate = _binary_metrics(y[indexes], reference_oof[candidate_name][indexes])
            baseline = _binary_metrics(y[indexes], reference_oof[baseline_name][indexes])
            for metric in ("auroc", "average_precision", "brier_score", "log_loss"):
                differences[metric].append(candidate[metric] - baseline[metric])
        paired_differences[label] = {metric: {
            "difference": _binary_metrics(y, reference_oof[candidate_name])[metric]
                - _binary_metrics(y, reference_oof[baseline_name])[metric],
            "group_bootstrap_95pct": [float(np.quantile(differences[metric], .025)),
                                      float(np.quantile(differences[metric], .975))],
            "valid_resamples": len(differences[metric])}
            for metric in ("auroc", "average_precision", "brier_score", "log_loss")}
    rng = np.random.default_rng(37003)
    groups_to_indexes = {group: np.flatnonzero(groups == group) for group in sorted(set(groups.tolist()))}
    shuffled_predictions: list[Any] = []
    shuffled_matrix = matrices["model_coverage_plus_indicators"].copy()
    coverage_columns = [model_names.index(name) for name in model_names]
    valid = np.asarray([not np.isnan(row_values[model_names[0]]) for row_values in value_rows])
    for iteration in range(20):
        permutation = rng.permutation(np.flatnonzero(valid))
        shuffled_matrix[:, coverage_columns] = matrices["model_coverage_plus_indicators"][:, coverage_columns]
        shuffled_matrix[np.flatnonzero(valid)[:, None], coverage_columns] = matrices[
            "model_coverage_plus_indicators"][permutation[:, None], coverage_columns]
        folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=37003 + iteration).split(
            np.zeros((len(y), 1)), y, groups))
        probability = np.full(len(y), np.nan)
        for train, test in folds:
            estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                keep_empty_features=True), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            estimator.fit(shuffled_matrix[train], y[train])
            probability[test] = estimator.predict_proba(shuffled_matrix[test])[:, 1]
        shuffled_predictions.append(probability)
    shuffled_metrics = [_binary_metrics(y, prediction) for prediction in shuffled_predictions]
    summary = {"schema_version": "ua003d-missingness-ablation-v1", "n": len(rows),
        "positives": int(y.sum()), "groups": len(groups_to_indexes), "folds": 5,
        "seed_values": list(seeds), "primary_seed": 37 if 37 in seeds else seeds[0],
        "reviewer_configuration_exactly_reproduced": False,
        "reviewer_configuration_note": "Reviewer script settings were not fully recoverable; this reuses the repository grouped pipeline with C=1.0, fold-local median imputation, explicit indicators, scaling, and logistic regression.",
        "configurations": {name: list(names) for name, names in configurations.items()},
        "models": models,
        "seed37_paired_group_bootstrap": {"seed": 37003, "resamples_requested": bootstrap_resamples,
            "unit": "connected source-document group", "comparisons": paired_differences,
            "limitation": "intervals condition on seed-37 OOF predictions and omit training-set uncertainty"},
        "coverage_value_shuffle": {"iterations": len(shuffled_metrics), "preserved_validity_mask": True,
            "metrics_mean": {metric: float(np.mean([row[metric] for row in shuffled_metrics]))
                             for metric in shuffled_metrics[0]},
            "metrics_sd": {metric: float(np.std([row[metric] for row in shuffled_metrics], ddof=1))
                           for metric in shuffled_metrics[0]},
            "interpretation": "diagnostic permutation conditional on the chosen features and CV pipeline; not a causal decomposition"},
        "missingness_counts": {"decomposition_and_coverage_missing": sum(not row_values["coverage_available"]
            for row_values in value_rows), "decomposition_available_coverage_missing": sum(
            bool(row_values["decomposition_available"] and not row_values["coverage_available"])
            for row_values in value_rows)},
        "calibration_or_internal_test_used": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary
