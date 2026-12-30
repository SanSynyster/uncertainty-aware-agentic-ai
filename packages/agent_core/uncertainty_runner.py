"""Resumable UA-003A uncertainty-signal acquisition over the shared investigator."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .contracts import EvidenceReference, ResourceBudget
from .evaluation_runner import (
    SCORING_VERSION,
    EvaluationCase,
    _read_assignment_ledger,
    load_hotpot_cases,
    score_case,
)
from .evidence_context import build_evidence_context
from .investigator import InvestigationResult, Investigator
from .providers import LLMProvider, OllamaProvider
from .reasoning import (
    MINIMAL_CANDIDATE_PROMPT_VERSION,
    PROVISIONAL_CANDIDATE_PROMPT_VERSION,
    UNCERTAINTY_ACQUISITION_PROMPT_VERSION,
    EvidenceGroundedReasoner,
    reasoning_provider_schema,
    reasoning_system_prompt,
)
from .uncertainty import (
    FAILURE_CLASSIFICATION_VERSION,
    FEATURE_ALLOWLIST,
    SELF_CONFIDENCE_FIELD,
    UNCERTAINTY_FEATURE_VERSION,
    UNCERTAINTY_OBSERVATION_SCHEMA_VERSION,
    CorrectnessAssessment,
    EvidenceSupportAssessment,
    UncertaintyObservation,
    extract_inference_features,
    is_structural_candidate,
    validate_reported_confidence,
)
from .validation import SemanticSupport, ValidatedClaim

DEFAULT_SELECTION_VERSION = "UA-003A-HOTPOT-240-v1"
DEFAULT_PARTITION_VERSION = "UA-003A-GROUPED-SPLIT-v1"


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows, _ = _read_assignment_ledger(path)
    return rows


def _write_json_atomic(path: Path, value: object) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(_json_safe(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def historical_hotpot_exclusions(repository_root: Path) -> dict[str, list[str]]:
    """Return identifiable source IDs from prior DEV-011 and UA-002 selections."""
    run_root = repository_root / "evaluations" / "local_llm_runs"
    sources: dict[str, set[str]] = defaultdict(set)
    for relative in (
        "dev011a_private/sample_selection.json",
        "dev011b_private/sample_selection.json",
    ):
        path = run_root / relative
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for kind, records in data.get("selected", {}).items():
            if isinstance(records, list):
                sources[f"{relative}:{kind}"].update(
                    str(item["source_id"]) for item in records
                    if isinstance(item, dict) and isinstance(item.get("source_id"), str)
                )
    for relative in (
        "ua002/hotpotqa_qwen3_4b/experiment.json",
        "ua002/hotpotqa_qwen3_4b_corrected/experiment.json",
    ):
        path = run_root / relative
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for kind, ids in data.get("dataset", {}).get("selection_source_ids", {}).items():
            if isinstance(ids, list):
                sources[f"{relative}:{kind}"].update(str(value) for value in ids if isinstance(value, str))
    return {name: sorted(values) for name, values in sorted(sources.items())}


def _document_group_key(case: EvaluationCase) -> tuple[str, ...]:
    titles: set[str] = set()
    for document in case.documents:
        identifier = str(document.get("id", ""))
        title = identifier.split("::sentence:", 1)[0]
        if title:
            titles.add(title.casefold().strip())
    return tuple(sorted(titles))


def grouped_partitions(
    cases: list[EvaluationCase], *, seed: str = DEFAULT_PARTITION_VERSION,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Assign document-overlap components together to stable 60/20/20 partitions."""
    parent = list(range(len(cases)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    first_for_title: dict[str, int] = {}
    for index, case in enumerate(cases):
        for title in _document_group_key(case):
            if title in first_for_title:
                union(index, first_for_title[title])
            else:
                first_for_title[title] = index
    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(cases)):
        components[find(index)].append(index)
    groups_by_type: dict[str, list[list[int]]] = defaultdict(list)
    for indexes in components.values():
        types = {cases[index].category.split("/", 1)[0] for index in indexes}
        group_type = "+".join(sorted(types))
        groups_by_type[group_type].append(indexes)
    assignment: dict[str, str] = {}
    group_manifest: list[dict[str, Any]] = []
    for group_type, groups in sorted(groups_by_type.items()):
        for group in groups:
            group_ids = sorted(cases[index].case_id for index in group)
            raw = hashlib.sha256(f"{seed}|{'|'.join(group_ids)}".encode()).digest()
            bucket = int.from_bytes(raw[:8], "big") / 2**64
            partition = "development" if bucket < 0.60 else "calibration" if bucket < 0.80 else "internal_test"
            for case_id in group_ids:
                assignment[case_id] = partition
            group_manifest.append({"case_ids": group_ids, "type_group": group_type,
                                   "partition": partition, "group_size": len(group_ids)})
    counts = Counter(assignment.values())
    type_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for case in cases:
        type_counts[case.category.split("/", 1)[0]][assignment[case.case_id]] += 1
    manifest = {
        "partition_version": seed,
        "procedure": "union questions sharing any supplied source-document title; SHA256(seed|sorted case IDs) bucket at 60/80 percent",
        "question_group_count": len(components),
        "overlap_components": sum(len(group) > 1 for group in components.values()),
        "partition_counts": {key: counts.get(key, 0) for key in ("development", "calibration", "internal_test")},
        "type_partition_counts": {kind: dict(counts_by_partition) for kind, counts_by_partition in type_counts.items()},
        "groups": group_manifest,
    }
    return assignment, manifest


def _canonical_evidence_id(reference: Mapping[str, Any]) -> str:
    return (f"{reference.get('source')}:{reference.get('record_key')}:{reference.get('field')}"
            f":snapshot:{reference.get('snapshot')}")


def _claims_from_serialized(rows: Iterable[Mapping[str, Any]]) -> tuple[ValidatedClaim, ...]:
    claims: list[ValidatedClaim] = []
    for item in rows:
        references = tuple(EvidenceReference(
            source=str(ref["source"]), record_key=str(ref["record_key"]), field=str(ref["field"]),
            dataset_version=str(ref["dataset_version"]), snapshot=ref.get("snapshot"),
            as_of=ref.get("as_of"), lineage=tuple(ref.get("lineage", ())),
        ) for ref in item.get("references", []) if isinstance(ref, Mapping))
        try:
            semantic = SemanticSupport(str(item.get("semantic_support", "not_assessed")))
        except ValueError:
            semantic = SemanticSupport.NOT_ASSESSED
        claims.append(ValidatedClaim(str(item.get("text", "")), references,
                                     item.get("citation_ids_valid"), item.get("citations_visible"),
                                     semantic, item.get("model_reported_support")))
    return tuple(claims)


def _visible_evidence_context(result: InvestigationResult):
    model_calls = [event for event in result.trace.events if event.event == "model_call"]
    visible_ids = set(model_calls[0].visible_evidence_ids) if model_calls else set()
    selected = [item for item in result.evidence
                if _canonical_evidence_id(item.get("reference", {})) in visible_ids]
    references = []
    records = []
    for item in selected:
        raw_ref = item["reference"]
        references.append(EvidenceReference(
            source=str(raw_ref["source"]), record_key=str(raw_ref["record_key"]),
            field=str(raw_ref["field"]), dataset_version=str(raw_ref["dataset_version"]),
            snapshot=int(raw_ref["snapshot"]), as_of=raw_ref.get("as_of"),
            lineage=tuple(raw_ref.get("lineage", ())),
        ))
        records.append({"id": str(raw_ref["record_key"]), "text": str(item.get("content", ""))})
    dataset_version = str(references[0].dataset_version if references else result.execution_configuration.get("corpus_sha256", "empty"))
    snapshot = max((reference.snapshot or 0 for reference in references), default=0)
    limits = result.execution_configuration
    context = build_evidence_context(
        references, records, snapshot=snapshot, dataset_version=dataset_version, tool_calls=1,
        max_records=int(limits.get("max_context_records", 24)),
        max_bytes=int(limits.get("max_context_bytes", 12_000)),
    )
    return context, visible_ids


def _make_provider(
    model: str, endpoint: str, *, temperature: float, seed: int | None,
    num_ctx: int, num_predict: int, timeout_seconds: float, keep_alive: str,
) -> OllamaProvider:
    return OllamaProvider(model, endpoint=endpoint, num_ctx=num_ctx, num_predict=num_predict,
                          temperature=temperature, seed=seed, timeout_seconds=timeout_seconds, keep_alive=keep_alive)


def _reported_count(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None


def _sample_generation(
    question: str, primary: InvestigationResult, *, model: str, endpoint: str,
    sample_index: int, temperature: float, seed: int | None,
    num_ctx: int, num_predict: int, timeout_seconds: float,
    keep_alive: str,
    prompt_variant: str = UNCERTAINTY_ACQUISITION_PROMPT_VERSION,
    provider_factory: Callable[[float, int | None], LLMProvider] | None = None,
) -> dict[str, Any]:
    context, visible_ids = _visible_evidence_context(primary)
    sample_provider = (provider_factory(temperature, seed) if provider_factory is not None else
                       _make_provider(model, endpoint, temperature=temperature, seed=seed,
                                      num_ctx=num_ctx, num_predict=num_predict,
                                      timeout_seconds=timeout_seconds, keep_alive=keep_alive))
    reasoner = EvidenceGroundedReasoner(
        sample_provider, max_output_tokens=min(384, num_predict),
        prompt_variant=prompt_variant,
    )
    evidence_hash = hashlib.sha256(json.dumps(context.as_prompt_payload(), sort_keys=True,
                                               separators=(",", ":")).encode()).hexdigest()
    started = time.perf_counter()
    base = {
        "model": model,
        "model_digest": primary.runtime_metadata.get("model_digest"),
        "provider": primary.runtime_metadata.get("provider"),
        "runtime_version": primary.runtime_metadata.get("ollama_server_version"),
        "question_id": primary.execution_configuration.get("question_id"),
        "sample_index": sample_index,
        "temperature": temperature,
        "seed": seed,
        "generation_configuration": {"temperature": temperature, "seed": seed,
                                     "num_ctx": num_ctx, "num_predict": min(384, num_predict),
                                     "timeout_seconds": timeout_seconds, "keep_alive": keep_alive},
        "prompt_version": prompt_variant,
        "prompt_content_sha256": reasoner.prompt_content_sha256,
        "evidence_snapshot_sha256": evidence_hash,
        "visible_evidence_ids": sorted(visible_ids),
        "visible_aliases": sorted(context.aliases.aliases),
    }
    try:
        generated = reasoner.reason(question, context, max_output_tokens=min(384, num_predict),
                                    max_total_tokens=num_ctx, timeout_seconds=timeout_seconds)
    except Exception as exc:
        provider_invoked = bool(getattr(exc, "provider_invoked", True))
        response_received = bool(getattr(exc, "provider_response_received", False))
        stage = getattr(exc, "stage", type(exc).__name__)
        validation_outcome = (
            "invalid" if response_received else
            "pre_execution_rejected" if not provider_invoked else "provider_failure"
        )
        return {
            **base, "assignment_status": "invalid_output" if response_received else "failed",
            "provider_invoked": provider_invoked, "provider_response_received": response_received,
            "validation_outcome": validation_outcome,
            "failure_stage": stage, "failure_message": str(exc)[:300],
            "raw_model_output": getattr(exc, "raw_output", ""),
            "latency_seconds": time.perf_counter() - started,
            "input_tokens": _reported_count(getattr(exc, "provider_metadata", {}).get("prompt_eval_count")),
            "output_tokens": _reported_count(getattr(exc, "provider_metadata", {}).get("eval_count")),
            "total_tokens": getattr(exc, "provider_tokens", None),
            "token_usage_known": getattr(exc, "provider_usage_known", False),
            "decision": None, "answer": None,
        }
    answer = "\n".join(claim.text for claim in generated.report.claims) if generated.report.decision.value == "ACT" else None
    raw_confidence = generated.uncertainty.get(SELF_CONFIDENCE_FIELD)
    confidence, confidence_status = validate_reported_confidence(
        raw_confidence, field_present=SELF_CONFIDENCE_FIELD in generated.uncertainty,
    )
    return {
        **base, "assignment_status": "completed", "provider_invoked": True,
        "provider_response_received": True, "validation_outcome": "valid",
        "decision": generated.report.decision.value, "answer": answer,
        "provisional_candidate": (asdict(generated.provisional_candidate)
                                  if generated.provisional_candidate is not None else None),
        "model_recommended_action": (generated.provisional_candidate.recommended_action.value
            if generated.provisional_candidate is not None
            and generated.provisional_candidate.recommended_action is not None else None),
        "candidate_usable": (is_structural_candidate(generated.provisional_candidate.answer, question,
                tuple(context.aliases.aliases))
            if generated.provisional_candidate is not None
            and isinstance(generated.provisional_candidate.answer, str) else False),
        "claims": [{"text": claim.text, "references": [asdict(ref) for ref in claim.references],
                    "citation_ids_valid": claim.citation_ids_valid, "citations_visible": claim.citations_visible,
                    "semantic_support": claim.semantic_support.value} for claim in generated.report.claims],
        "model_reported_uncertainty": generated.uncertainty,
        "self_reported_probability_correct": confidence, "confidence_status": confidence_status,
        "uncertainty_category": generated.uncertainty.get("category"),
        "uncertainty_reason": generated.uncertainty.get("reason"),
        "raw_model_output": generated.raw_output,
        "input_tokens": generated.input_tokens, "output_tokens": generated.output_tokens,
        "total_tokens": generated.total_tokens, "token_usage_known": generated.token_usage_known,
        "latency_seconds": generated.latency_seconds,
        "estimated_prompt_tokens": generated.estimated_prompt_tokens,
        "requested_output_tokens": generated.requested_output_tokens,
        "rendered_prompt_sha256": generated.rendered_prompt_sha256,
        "finish_reason": generated.finish_reason,
    }


def _write_jsonl_append(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_json_safe(row), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def _derived_sample_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Derive current sample status without changing the original JSONL record."""
    value = dict(row)
    corrections: list[str] = []
    for field in ("input_tokens", "output_tokens", "total_tokens"):
        if value.get(field) is not None:
            value[field] = _reported_count(value[field])
    failure_stage = value.get("failure_stage")
    invalid_response_stages = {"generation_limit", "json_decoding", "response_extraction", "response_validation"}
    if failure_stage in invalid_response_stages and value.get("provider_invoked") is True:
        if value.get("provider_response_received") is not True:
            corrections.append("provider response contained invalid/truncated output")
        value["provider_response_received"] = True
    if value.get("provider_response_received") is True:
        input_tokens, output_tokens = value.get("input_tokens"), value.get("output_tokens")
        if isinstance(input_tokens, int) and isinstance(output_tokens, int):
            value["total_tokens"] = input_tokens + output_tokens
            value["token_usage_known"] = True
    if value.get("provider_response_received") is True and (
        failure_stage in invalid_response_stages or value.get("validation_outcome") == "invalid"
    ):
        if value.get("assignment_status") != "invalid_output":
            corrections.append("classify received invalid output separately from provider failure")
            value["source_assignment_status"] = row.get("assignment_status")
        value["assignment_status"] = "invalid_output"
        value["validation_outcome"] = "invalid"
    if corrections:
        value["offline_correction_version"] = FAILURE_CLASSIFICATION_VERSION
        value["offline_corrections"] = corrections
    return value


def _case_identity(case: EvaluationCase) -> str:
    return hashlib.sha256(json.dumps(asdict(case), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


_EXECUTION_IDENTITY_KEYS = (
    "dataset", "case_content_hashes", "model", "endpoint", "retrieval", "primary", "repeated",
    "provider_runtime", "budgets", "prompt", "partition",
)


def _execution_identity_hash(config: Mapping[str, Any]) -> str:
    identity = {key: config[key] for key in _EXECUTION_IDENTITY_KEYS}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_uncertainty_collection(
    metadata: Mapping[str, Any],
    cases: list[EvaluationCase],
    *,
    output_dir: Path,
    model: str = "qwen3:4b",
    endpoint: str = "http://127.0.0.1:11434/api/chat",
    repeated_samples: int = 4,
    sampling_temperature: float = 0.7,
    primary_seed: int = 17,
    sample_seed_base: int = 30_000,
    num_ctx: int = 8192,
    num_predict: int = 384,
    timeout_seconds: float = 120.0,
    keep_alive: str = "30m",
    max_tokens: int = 12_000,
    max_seconds: float = 180.0,
    prompt_variant: str = UNCERTAINTY_ACQUISITION_PROMPT_VERSION,
    resume: bool = False,
    progress: Callable[[str], None] | None = print,
    provider_factory: Callable[[float, int | None], LLMProvider] | None = None,
) -> dict[str, Any]:
    if not cases or repeated_samples < 0 or not 0 <= sampling_temperature <= 2:
        raise ValueError("Cases, repeated sample count, or sampling temperature is invalid")
    if not 1 <= num_predict <= 384 or not 1024 <= num_ctx:
        raise ValueError("Generation limits are outside investigator bounds")
    if prompt_variant not in {UNCERTAINTY_ACQUISITION_PROMPT_VERSION, PROVISIONAL_CANDIDATE_PROMPT_VERSION,
                              MINIMAL_CANDIDATE_PROMPT_VERSION}:
        raise ValueError("Unsupported uncertainty collection prompt variant")
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    partitions, partition_manifest = grouped_partitions(cases)
    prompt = reasoning_system_prompt(prompt_variant, 1)
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    schema_hash = hashlib.sha256(reasoning_provider_schema(prompt_variant).encode()).hexdigest()
    config_body = {
        "dataset": dict(metadata), "case_content_hashes": {case.case_id: _case_identity(case) for case in cases},
        "model": model, "endpoint": endpoint, "retrieval": {"implementation": "BM25Retriever", "initial_k": 5,
            "strategy": "fixed", "context_records": 24, "context_bytes": 12_000},
        "primary": {"temperature": 0.0, "seed": primary_seed, "num_ctx": num_ctx, "num_predict": num_predict},
        "repeated": {"count": repeated_samples, "temperature": sampling_temperature,
                     "seed_base": sample_seed_base, "num_predict": min(384, num_predict)},
        "provider_runtime": {"keep_alive": keep_alive},
        "budgets": {"max_tokens": max_tokens, "max_seconds": max_seconds, "timeout_seconds": timeout_seconds},
        "prompt": {"version": prompt_variant,
                   "content_sha256": prompt_hash, "schema_sha256": schema_hash},
        "partition": partition_manifest,
        "schema_version": UNCERTAINTY_OBSERVATION_SCHEMA_VERSION,
        "feature_version": UNCERTAINTY_FEATURE_VERSION,
        "label_version": SCORING_VERSION,
    }
    config_hash = _execution_identity_hash(config_body)
    manifest_path = output_dir / "manifest.json"
    manifest = {**config_body, "execution_compatibility_sha256": config_hash,
                "expected_primary_assignments": len(cases),
                "expected_repeated_assignments": len(cases) * repeated_samples,
                "selection_case_ids": [case.case_id for case in cases],
                "partition_by_question_id": partitions,
                "feature_allowlist": {key: list(value) for key, value in FEATURE_ALLOWLIST.items()},
                "feature_group_costs": {"A": "retrieval-free after primary retrieval", "B": "primary generation",
                                        "C": "configured additional provider calls", "D": "not implemented"},
                "heldout_policy": "no supervised fitting or threshold selection in UA-003A"}
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not resume:
            raise ValueError("Run directory already exists; use --resume only for an identical configuration")
        existing_hash = existing.get("execution_compatibility_sha256")
        if (existing_hash is None or existing.get("feature_version") != UNCERTAINTY_FEATURE_VERSION
                or existing.get("schema_version") != UNCERTAINTY_OBSERVATION_SCHEMA_VERSION):
            # Older manifests hashed feature/schema identity with execution settings.
            # Recompute execution-only compatibility so offline feature updates need no inference rerun.
            try:
                existing_hash = _execution_identity_hash(existing)
            except KeyError:
                existing_hash = None
        if existing_hash != config_hash:
            raise ValueError("Dataset, labels, partitions, prompt, model, generation, or budget configuration differs")
        if existing.get("feature_version") != UNCERTAINTY_FEATURE_VERSION:
            versions = set(existing.get("offline_derived_feature_versions", []))
            versions.update({str(existing.get("feature_version")), UNCERTAINTY_FEATURE_VERSION})
            existing["offline_derived_feature_versions"] = sorted(versions)
        if existing.get("schema_version") != UNCERTAINTY_OBSERVATION_SCHEMA_VERSION:
            versions = set(existing.get("offline_derived_schema_versions", []))
            versions.update({str(existing.get("schema_version")), UNCERTAINTY_OBSERVATION_SCHEMA_VERSION})
            existing["offline_derived_schema_versions"] = sorted(versions)
        if existing.get("label_version") != SCORING_VERSION:
            versions = set(existing.get("offline_derived_label_versions", []))
            if isinstance(existing.get("label_version"), str):
                versions.add(existing["label_version"])
            versions.add(SCORING_VERSION)
            existing["offline_derived_label_versions"] = sorted(versions)
        if (existing.get("feature_version") != UNCERTAINTY_FEATURE_VERSION
                or existing.get("schema_version") != UNCERTAINTY_OBSERVATION_SCHEMA_VERSION
                or existing.get("label_version") != SCORING_VERSION):
            existing["label_version"] = SCORING_VERSION
            _write_json_atomic(manifest_path, existing)
    else:
        if resume and any((output_dir / name).exists() for name in ("primary.jsonl", "samples.jsonl")):
            raise ValueError("Cannot resume ledgers without an acquisition manifest")
        _write_json_atomic(manifest_path, manifest)

    primary_path = output_dir / "primary.jsonl"
    samples_path = output_dir / "samples.jsonl"
    primary_rows = _jsonl(primary_path)
    sample_rows = _jsonl(samples_path)
    primary_by_id = {row["question_id"]: row for row in primary_rows}
    sample_keys = {(row.get("question_id"), row.get("sample_index")) for row in sample_rows}
    corpus_dir = output_dir / "corpora"
    corpus_dir.mkdir(exist_ok=True)
    for case_index, case in enumerate(cases, start=1):
        primary_row = primary_by_id.get(case.case_id)
        if primary_row is None:
            corpus_path = corpus_dir / f"{hashlib.sha256(case.case_id.encode()).hexdigest()[:20]}.json"
            corpus_path.write_text(json.dumps(list(case.documents), ensure_ascii=False) + "\n", encoding="utf-8")
            primary_provider = (provider_factory(0.0, primary_seed) if provider_factory else
                                _make_provider(model, endpoint, temperature=0.0, seed=primary_seed,
                                               num_ctx=num_ctx, num_predict=num_predict,
                                               timeout_seconds=timeout_seconds, keep_alive=keep_alive))
            started = time.perf_counter()
            try:
                investigator = Investigator(corpus_path, provider=primary_provider, model=model, endpoint=endpoint)
                result = investigator.investigate(
                    case.question, strategy="fixed", fixed_retrieval_size=5,
                    budget=ResourceBudget(max_tool_calls=4, max_tokens=max_tokens, max_seconds=max_seconds),
                    max_reasoning_calls=1,
                    reasoning_prompt_variant=prompt_variant,
                    max_output_tokens=min(num_predict, 384),
                )
                evaluation_labels = score_case(case, result, "uncertainty_fixed_k5")
                primary_row = {
                    "question_id": case.case_id, "source_question_id": metadata.get("case_id_to_source_id", {}).get(case.case_id),
                    "partition": partitions[case.case_id], "question": case.question,
                    "dataset_id": case.dataset_id, "dataset_version": case.dataset_version,
                    "case_type": case.category, "assignment_status": "completed",
                    "investigation_result": result.to_dict(), "evaluation_labels": {
                        "scoring_version": evaluation_labels["scoring_version"],
                        "lexical_exact_match": evaluation_labels["exact_match_answered"],
                        "lexical_exact_match_all_applicable": evaluation_labels["exact_match_labeled_assignment"],
                        "token_f1": evaluation_labels["token_f1"],
                        "answer_label_applicable": evaluation_labels["reference_answer_applicable"],
                        "annotated_support_status": evaluation_labels["support_annotation_status"],
                        "acquired_positive_support_recall": evaluation_labels["support_recall_acquired"],
                        "visible_positive_support_recall": evaluation_labels["support_recall_visible"],
                        "complete_support_acquired": evaluation_labels["complete_annotated_support_acquired"],
                        "semantic_sufficiency": "not_assessed",
                    },
                    "reference_answers": list(case.reference_answers or ()),
                    "answerable_from_complete_corpus": case.answerable_from_complete_corpus,
                    "annotated_supporting_evidence": (list(case.annotated_supporting_evidence)
                                                       if case.annotated_supporting_evidence is not None else None),
                    "primary_elapsed_seconds": result.elapsed_seconds,
                }
            except Exception as exc:
                primary_row = {"question_id": case.case_id, "source_question_id": metadata.get("case_id_to_source_id", {}).get(case.case_id),
                               "partition": partitions[case.case_id], "question": case.question,
                               "dataset_id": case.dataset_id, "dataset_version": case.dataset_version,
                               "case_type": case.category, "assignment_status": "failed",
                               "failure_type": type(exc).__name__, "failure_message": str(exc)[:500],
                               "primary_elapsed_seconds": time.perf_counter() - started,
                               "reference_answers": list(case.reference_answers or ()),
                               "answerable_from_complete_corpus": case.answerable_from_complete_corpus,
                               "annotated_supporting_evidence": (list(case.annotated_supporting_evidence)
                                                                  if case.annotated_supporting_evidence is not None else None)}
            _write_jsonl_append(primary_path, primary_row)
            primary_by_id[case.case_id] = primary_row
        if primary_row.get("assignment_status") != "completed":
            for sample_index in range(1, repeated_samples + 1):
                key = (case.case_id, sample_index)
                if key not in sample_keys:
                    row = {"question_id": case.case_id, "sample_index": sample_index,
                           "assignment_status": "not_run_primary_failed", "provider_invoked": False,
                           "validation_outcome": "not_run"}
                    _write_jsonl_append(samples_path, row)
                    sample_keys.add(key)
            continue
        result = primary_row["investigation_result"]
        typed_result = InvestigationResult(
            question=case.question, strategy=str(result["strategy"]), decision=str(result["decision"]),
            answer=result.get("answer"), reason_code=str(result.get("reason_code", "")),
            reason=str(result.get("reason", "")), claims=_claims_from_serialized(result.get("claims", [])),
            trace=_trace_from_serialized(result.get("trace", []), str(result["strategy"])),
            resource_usage=result.get("resource_usage", {}), runtime_metadata=result.get("runtime_metadata", {}),
            model_reported_uncertainty=result.get("model_reported_uncertainty"),
            elapsed_seconds=float(result.get("elapsed_seconds", 0.0)),
            execution_configuration=result.get("execution_configuration", {}),
            generation_configuration=result.get("generation_configuration", {}),
            prompt_identity=result.get("prompt_identity", {}), evidence=tuple(result.get("evidence", [])),
            provisional_candidate=result.get("provisional_candidate"),
        )
        for sample_index in range(1, repeated_samples + 1):
            key = (case.case_id, sample_index)
            if key in sample_keys:
                continue
            question_seed = sample_seed_base + int(hashlib.sha256(case.case_id.encode()).hexdigest()[:8], 16) % 100_000 + sample_index
            row = _sample_generation(
                case.question, typed_result, model=model, endpoint=endpoint, sample_index=sample_index,
                temperature=sampling_temperature, seed=question_seed, num_ctx=num_ctx,
                num_predict=num_predict, timeout_seconds=timeout_seconds, keep_alive=keep_alive,
                prompt_variant=prompt_variant, provider_factory=provider_factory,
            )
            row["question_id"] = case.case_id
            row["partition"] = partitions[case.case_id]
            _write_jsonl_append(samples_path, row)
            sample_keys.add(key)
        if progress:
            progress(f"{case_index}/{len(cases)} {case.case_id}: primary and {repeated_samples} samples persisted")
    return summarise_uncertainty_run(output_dir)


def _trace_from_serialized(events: list[dict[str, Any]], strategy: str):
    from .controller import ExecutionTrace, TraceEvent
    return ExecutionTrace(strategy, [TraceEvent(**event) for event in events])


def _labels_for_observation(primary: Mapping[str, Any]) -> tuple[dict[str, Any], CorrectnessAssessment, EvidenceSupportAssessment]:
    labels = primary.get("evaluation_labels", {})
    answer = primary.get("investigation_result", {}).get("answer") if primary.get("assignment_status") == "completed" else None
    em = labels.get("lexical_exact_match")
    applicable = labels.get("answer_label_applicable") is True
    answer_present = isinstance(answer, str) and bool(answer.strip())
    all_assignment_em = (
        em if answer_present else False
    ) if applicable else None
    correctness = CorrectnessAssessment(
        status=("correct" if em is True else "no_candidate" if answer is None else "unassessed"),
        method=("normalized_exact_match_positive_only" if em is True else "none"),
        provenance=("deterministic lexical match to supplied reference" if em is True else "no semantic judgment"),
    )
    support = EvidenceSupportAssessment(
        annotation_status=str(labels.get("annotated_support_status", "annotation_unavailable")),
        acquired_positive_support_recall=labels.get("acquired_positive_support_recall"),
        visible_positive_support_recall=labels.get("visible_positive_support_recall"),
        complete_support_acquired=labels.get("complete_support_acquired"),
        complete_support_visible=(labels.get("visible_positive_support_recall") == 1.0
                                  if labels.get("visible_positive_support_recall") is not None else None),
        answerable_from_complete_corpus=primary.get("answerable_from_complete_corpus"),
    )
    return {"lexical_exact_match": em,
            "lexical_exact_match_all_applicable": all_assignment_em,
            "scoring_version": labels.get("scoring_version", SCORING_VERSION),
            "token_f1": labels.get("token_f1"),
            "answer_label_applicable": labels.get("answer_label_applicable"),
            "reference_answers": primary.get("reference_answers"),
            "answerable_from_complete_corpus": primary.get("answerable_from_complete_corpus")}, correctness, support


def _observations(output_dir: Path) -> list[dict[str, Any]]:
    primary_rows = _jsonl(output_dir / "primary.jsonl")
    sample_rows = [_derived_sample_row(row) for row in _jsonl(output_dir / "samples.jsonl")]
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sample_rows:
        by_case[str(row.get("question_id"))].append(row)
    output: list[dict[str, Any]] = []
    for primary in primary_rows:
        if primary.get("assignment_status") != "completed":
            references = primary.get("reference_answers") or []
            answerable = primary.get("answerable_from_complete_corpus")
            applicable = bool(references) and answerable is not False
            output.append({"question_id": primary["question_id"], "partition": primary["partition"],
                           "source_question_id": primary.get("source_question_id"),
                           "case_category": primary.get("case_type"),
                           "assignment_status": primary.get("assignment_status"),
                           "dataset_id": primary.get("dataset_id"),
                           "dataset_version": primary.get("dataset_version"),
                           "case_type": primary.get("case_type"),
                           "lexical_labels": {
                               "lexical_exact_match": None,
                               "lexical_exact_match_all_applicable": False if applicable else None,
                               "token_f1": None, "answer_label_applicable": applicable,
                               "scoring_version": SCORING_VERSION,
                               "answerable_from_complete_corpus": answerable,
                               "reference_answers": references,
                           },
                           "failure": {"type": primary.get("failure_type"), "message": primary.get("failure_message")}})
            continue
        result_data = primary["investigation_result"]
        runtime = result_data.get("runtime_metadata", {})
        typed = InvestigationResult(
            question=primary["question"], strategy=result_data["strategy"], decision=result_data["decision"],
            answer=result_data.get("answer"), reason_code=result_data.get("reason_code", ""),
            reason=result_data.get("reason", ""), claims=_claims_from_serialized(result_data.get("claims", [])),
            trace=_trace_from_serialized(result_data.get("trace", []), result_data["strategy"]),
            resource_usage=result_data.get("resource_usage", {}), runtime_metadata=result_data.get("runtime_metadata", {}),
            model_reported_uncertainty=result_data.get("model_reported_uncertainty"),
            elapsed_seconds=float(result_data.get("elapsed_seconds", 0)),
            execution_configuration=result_data.get("execution_configuration", {}),
            generation_configuration=result_data.get("generation_configuration", {}),
            prompt_identity=result_data.get("prompt_identity", {}), evidence=tuple(result_data.get("evidence", [])),
            provisional_candidate=result_data.get("provisional_candidate"),
        )
        sample_records = []
        for sample in by_case.get(primary["question_id"], []):
            sample_value = dict(sample)
            sample_value.setdefault("model", runtime.get("model"))
            sample_value.setdefault("model_digest", runtime.get("model_digest"))
            sample_value.setdefault("provider", runtime.get("provider"))
            sample_value.setdefault("runtime_version", runtime.get("ollama_server_version"))
            sample_records.append(sample_value)
        features = extract_inference_features(primary["question"], typed, sample_records)
        lexical_labels, correctness, support = _labels_for_observation(primary)
        evidence_hash = hashlib.sha256(json.dumps(result_data.get("evidence", []), sort_keys=True,
                                                   separators=(",", ":")).encode()).hexdigest()
        observation = UncertaintyObservation(
            schema_version=UNCERTAINTY_OBSERVATION_SCHEMA_VERSION,
            feature_version=UNCERTAINTY_FEATURE_VERSION,
            label_version=SCORING_VERSION,
            question_id=primary["question_id"], source_question_id=primary.get("source_question_id"),
            case_category=primary.get("case_type"),
            dataset_id=primary["dataset_id"],
            dataset_version=primary["dataset_version"], partition=primary["partition"],
            execution_configuration=result_data.get("execution_configuration", {}),
            model_identity=result_data.get("runtime_metadata", {}), evidence_snapshot_sha256=evidence_hash,
            primary_result={"decision": result_data["decision"], "answer": result_data.get("answer"),
                            "reason_code": result_data.get("reason_code"),
                            "prompt_identity": result_data.get("prompt_identity"),
                            "generation_configuration": result_data.get("generation_configuration"),
                            "resource_usage": result_data.get("resource_usage"),
                            "trace": result_data.get("trace"), "evidence": result_data.get("evidence")},
            model_reported_uncertainty=result_data.get("model_reported_uncertainty"),
            repeated_samples=tuple(sample_records), inference_features=features,
            lexical_labels=lexical_labels, correctness_assessment=correctness,
            evidence_support=support, assignment_status="completed",
        )
        output.append(asdict(observation))
    return output


def _ratio_summary(rows: list[Mapping[str, Any]], key: str) -> dict[str, Any]:
    values = [row.get(key) for row in rows]
    measured = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
    return {"n": len(measured), "mean": statistics.fmean(measured) if measured else None,
            "median": statistics.median(measured) if measured else None,
            "p90": sorted(measured)[min(len(measured) - 1, math.ceil(0.9 * len(measured)) - 1)] if measured else None}


def _rank_metrics(labels: list[int], scores: list[float]) -> dict[str, Any]:
    if len(set(labels)) < 2 or len(labels) != len(scores):
        return {"n": len(labels), "auroc": None, "average_precision": None}
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        return {"n": len(labels), "auroc": float(roc_auc_score(labels, scores)),
                "average_precision": float(average_precision_score(labels, scores))}
    except ImportError:
        return {"n": len(labels), "auroc": None, "average_precision": None}


def _resource_summary(primary_rows: list[dict[str, Any]], sample_rows: list[dict[str, Any]]) -> dict[str, Any]:
    completed_primary = [row for row in primary_rows if row.get("assignment_status") == "completed"]
    completed_samples = [row for row in sample_rows if row.get("provider_response_received") is True]
    primary_usage = [row.get("investigation_result", {}).get("resource_usage", {}) for row in completed_primary]
    known_primary_tokens: list[float] = []
    known_sample_totals: list[float] = []
    for usage in primary_usage:
        value = usage.get("known_token_subtotal")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            known_primary_tokens.append(float(value))
    for row in completed_samples:
        value = row.get("total_tokens")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            known_sample_totals.append(float(value))
    input_counts = [row.get("input_tokens") for row in completed_samples
                    if isinstance(row.get("input_tokens"), (int, float))]
    output_counts = [row.get("output_tokens") for row in completed_samples
                     if isinstance(row.get("output_tokens"), (int, float))]
    primary_seconds = [usage.get("elapsed_seconds") for usage in primary_usage
                       if isinstance(usage.get("elapsed_seconds"), (int, float))]
    primary_model_seconds = [usage.get("reasoning_latency_seconds") for usage in primary_usage
                             if isinstance(usage.get("reasoning_latency_seconds"), (int, float))]
    sample_seconds = [row.get("latency_seconds") for row in sample_rows
                      if isinstance(row.get("latency_seconds"), (int, float))]
    primary_calls = sum(int(usage.get("provider_invocations", 0)) for usage in primary_usage)
    sample_calls = sum(row.get("provider_invoked") is True for row in sample_rows)
    successful_primary = sum(int(usage.get("successful_provider_responses", 0)) for usage in primary_usage)
    successful_samples = sum(row.get("provider_response_received") is True for row in sample_rows)
    valid_sample_outputs = sum(row.get("validation_outcome") == "valid" for row in sample_rows)
    invalid_samples = sum(row.get("validation_outcome") == "invalid" for row in sample_rows)
    failed_samples = sum(row.get("provider_invoked") is True and row.get("provider_response_received") is False
                         for row in sample_rows)
    rejected_samples = sum(row.get("validation_outcome") == "pre_execution_rejected" for row in sample_rows)
    return {
        "primary": {
            "provider_invocations": primary_calls,
            "successful_provider_responses": successful_primary,
            "failed_invocations": sum(int(usage.get("failed_provider_invocations", 0)) for usage in primary_usage),
            "invalid_outputs": sum(int(usage.get("invalid_model_outputs", 0)) for usage in primary_usage),
            "pre_execution_rejections": sum(int(usage.get("pre_execution_rejections", 0)) for usage in primary_usage),
            "known_token_subtotal": sum(known_primary_tokens) if known_primary_tokens else None,
            "token_measured_assignments": sum(usage.get("token_measurement_available") is True for usage in primary_usage),
            "token_measurement_incomplete_assignments": sum(usage.get("reported_token_usage_incomplete") is True for usage in primary_usage),
            "investigation_latency_seconds": _ratio_summary([{"value": value} for value in primary_seconds], "value"),
            "model_latency_seconds": _ratio_summary([{"value": value} for value in primary_model_seconds], "value"),
        },
        "repeated_generation": {
            "provider_invocations": sample_calls,
            "successful_provider_responses": successful_samples,
            "valid_outputs": valid_sample_outputs,
            "invalid_outputs": invalid_samples,
            "failed_invocations": failed_samples,
            "pre_execution_rejections": rejected_samples,
            "input_tokens_known_subtotal": sum(input_counts) if input_counts else None,
            "output_tokens_known_subtotal": sum(output_counts) if output_counts else None,
            "total_tokens_known_subtotal": sum(known_sample_totals) if known_sample_totals else None,
            "input_token_measurement_coverage": len(input_counts),
            "output_token_measurement_coverage": len(output_counts),
            "token_measurement_coverage": len(known_sample_totals),
            "assigned_samples": len(sample_rows),
            "latency_seconds": _ratio_summary([{"value": value} for value in sample_seconds], "value"),
        },
        "combined": {
            "provider_invocations": primary_calls + sample_calls,
            "successful_provider_responses": successful_primary + successful_samples,
            "valid_outputs": successful_primary
                            - sum(int(usage.get("invalid_model_outputs", 0)) for usage in primary_usage)
                            + valid_sample_outputs,
            "invalid_outputs": invalid_samples + sum(int(usage.get("invalid_model_outputs", 0)) for usage in primary_usage),
            "failed_invocations": sum(int(usage.get("failed_provider_invocations", 0)) for usage in primary_usage) + failed_samples,
            "pre_execution_rejections": sum(int(usage.get("pre_execution_rejections", 0)) for usage in primary_usage) + rejected_samples,
            "known_token_subtotal": ((sum(float(value) for value in known_primary_tokens) if known_primary_tokens else 0)
                                     + (sum(float(value) for value in known_sample_totals) if known_sample_totals else 0))
                                    if known_primary_tokens or known_sample_totals else None,
            "known_token_coverage": sum(usage.get("token_measurement_available") is True for usage in primary_usage)
                                   + len(known_sample_totals),
            "total_assignments_with_model_calls": len(completed_primary) + len(completed_samples),
        },
    }


def _analysis(observations: list[dict[str, Any]], sample_rows: list[dict[str, Any]], manifest: Mapping[str, Any]) -> dict[str, Any]:
    completed = [row for row in observations if row.get("assignment_status") == "completed"]
    analysis: dict[str, Any] = {
        "schema_version": UNCERTAINTY_OBSERVATION_SCHEMA_VERSION,
        "feature_version": UNCERTAINTY_FEATURE_VERSION,
        "counts": {"primary_assigned": len(observations), "primary_completed": len(completed),
                   "primary_failed": len(observations) - len(completed), "repeated_assigned": len(sample_rows),
                   "repeated_completed": sum(row.get("assignment_status") == "completed" for row in sample_rows),
                   "repeated_failed": sum(row.get("assignment_status") == "failed" for row in sample_rows),
                   "repeated_invalid_output": sum(row.get("assignment_status") == "invalid_output" for row in sample_rows),
                   "repeated_pre_execution_rejected": sum(row.get("validation_outcome") == "pre_execution_rejected"
                                                           for row in sample_rows),
                   "repeated_not_run": sum(str(row.get("assignment_status", "")).startswith("not_run") for row in sample_rows)},
        "partition_counts": dict(Counter(str(row.get("partition")) for row in observations)),
        "case_type_counts": dict(Counter(str(row.get("case_type")) for row in _jsonl(Path(manifest["run_directory"]) / "primary.jsonl"))),
        "decision_counts": dict(Counter(str(row["primary_result"]["decision"]) for row in completed)),
    }
    labels = [row["lexical_labels"].get("lexical_exact_match") for row in completed
              if row["lexical_labels"].get("answer_label_applicable") is True
              and row["primary_result"].get("answer") is not None]
    lexical_candidates = [row for row in completed
                          if row["lexical_labels"].get("answer_label_applicable") is True
                          and row["primary_result"].get("answer") is not None]
    applicable_assignments = [row for row in observations
                              if row.get("lexical_labels", {}).get("answer_label_applicable") is True]
    all_assignment_matches = [row["lexical_labels"].get("lexical_exact_match_all_applicable") is True
                              for row in applicable_assignments]
    exact_yield_count = sum(all_assignment_matches)
    answer_count = sum(row.get("primary_result", {}).get("decision") == "ACT"
                       and bool(row.get("primary_result", {}).get("answer")) for row in completed)
    model_defer_count = sum(
        row.get("primary_result", {}).get("decision") == "DEFER"
        and row.get("primary_result", {}).get("reason_code") == "decision_defer" for row in completed
    )
    application_defer_count = sum(
        row.get("primary_result", {}).get("decision") == "DEFER"
        and row.get("primary_result", {}).get("reason_code") != "decision_defer" for row in completed
    )
    analysis["answer_outcomes"] = {
        "lexical_exact_match_answered": {"correct": sum(value is True for value in labels),
                                         "incorrect_lexically": sum(value is False for value in labels),
                                         "n": len(labels), "rate": sum(value is True for value in labels) / len(labels) if labels else None},
        "lexical_exact_match_all_applicable_assignments": {
            "correct": exact_yield_count, "n": len(applicable_assignments),
            "rate": exact_yield_count / len(applicable_assignments) if applicable_assignments else None,
        },
        "lexical_exact_match_answer_yield_all_assigned": {
            "correct": exact_yield_count, "n": len(observations),
            "rate": exact_yield_count / len(observations) if observations else None,
            "interpretation": "exact-match yield, not overall decision accuracy",
        },
        "answer_coverage": {"answered": answer_count, "n_assigned": len(observations),
                            "rate": answer_count / len(observations) if observations else None},
        "token_f1": {
            "n": sum(row["lexical_labels"].get("token_f1") is not None for row in lexical_candidates),
            "mean": statistics.fmean(
                row["lexical_labels"]["token_f1"] for row in lexical_candidates
                if row["lexical_labels"].get("token_f1") is not None
            ) if any(row["lexical_labels"].get("token_f1") is not None for row in lexical_candidates) else None,
        },
        "no_candidate_or_unanswerable_reference_excluded": len(completed) - len(lexical_candidates),
        "applicable_reference_labels": len(applicable_assignments),
        "assigned_without_applicable_reference": len(observations) - len(applicable_assignments),
        "semantic_correctness_assessment": "human review outstanding; lexical mismatch is not labeled semantically incorrect",
    }
    analysis["decision_outcomes"] = {
        "model_selected_act": answer_count,
        "model_selected_defer": model_defer_count,
        "application_imposed_defer": application_defer_count,
        "other_terminal_decisions": dict(Counter(
            str(row.get("primary_result", {}).get("decision")) for row in completed
            if row.get("primary_result", {}).get("decision") not in {"ACT", "DEFER"}
        )),
        "failed_primary_assignments": len(observations) - len(completed),
        "denominator": len(observations),
    }
    answerability: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in observations:
        value = row.get("lexical_labels", {}).get("answerable_from_complete_corpus")
        key = str(value).lower() if isinstance(value, bool) else "unavailable"
        answerability[key]["assigned"] += 1
        decision = row.get("primary_result", {}).get("decision")
        if decision == "ACT" and row.get("primary_result", {}).get("answer"):
            answerability[key]["answered"] += 1
        elif decision == "DEFER":
            answerability[key]["deferred"] += 1
    analysis["answerability_strata"] = {key: dict(value) for key, value in answerability.items()}
    confidence_rows = [row for row in completed
                       if row["inference_features"]["B_single_answer"].get("self_reported_confidence_status") == "valid_uncalibrated_self_report"]
    confidences = [row["inference_features"]["B_single_answer"]["self_reported_probability_correct"] for row in confidence_rows]
    analysis["confidence"] = {
        "valid_count": len(confidences),
        "no_candidate_not_applicable_count": sum(
            row["inference_features"]["B_single_answer"].get("self_reported_confidence_status")
            == "not_applicable_no_candidate" for row in completed
        ),
        "missing_or_invalid_with_candidate_count": sum(
            bool(row["inference_features"]["B_single_answer"].get("self_reported_confidence_applicable"))
            and row["inference_features"]["B_single_answer"].get("self_reported_confidence_status")
            != "valid_uncalibrated_self_report" for row in completed
        ),
        "distribution": {"mean": statistics.fmean(confidences) if confidences else None,
                         "median": statistics.median(confidences) if confidences else None,
                         "min": min(confidences) if confidences else None, "max": max(confidences) if confidences else None},
        "by_lexical_exact_match": {
            str(label).lower(): {"n": sum(row["lexical_labels"].get("lexical_exact_match") is label for row in confidence_rows),
                                 "mean": statistics.fmean([row["inference_features"]["B_single_answer"]["self_reported_probability_correct"]
                                                           for row in confidence_rows
                                                           if row["lexical_labels"].get("lexical_exact_match") is label])
                                 if any(row["lexical_labels"].get("lexical_exact_match") is label for row in confidence_rows) else None}
            for label in (True, False)
        },
        "by_complete_annotated_support_visible": {
            str(label).lower(): {
                "n": sum(row["evidence_support"].get("complete_support_visible") is label
                         for row in confidence_rows),
                "mean": statistics.fmean([
                    row["inference_features"]["B_single_answer"]["self_reported_probability_correct"]
                    for row in confidence_rows if row["evidence_support"].get("complete_support_visible") is label
                ]) if any(row["evidence_support"].get("complete_support_visible") is label
                         for row in confidence_rows) else None,
            } for label in (True, False)
        },
    }
    consistency_fields = ("primary_answer_agreement_fraction", "most_common_answer_frequency",
                          "pairwise_lexical_agreement", "answer_entropy_bits", "answer_disagreement_rate")
    analysis["answer_consistency"] = {
        name: _ratio_summary([row["inference_features"]["C_repeated_generation"] for row in completed], name)
        for name in consistency_fields
    }
    candidate_counts = [int(row["inference_features"]["C_repeated_generation"].get("valid_candidate_count", 0))
                        for row in completed]
    analysis["answer_consistency"]["case_counts"] = {
        "no_candidate": sum(count == 0 for count in candidate_counts),
        "one_candidate_no_comparison": sum(count == 1 for count in candidate_counts),
        "two_or_more_candidates_comparable": sum(count >= 2 for count in candidate_counts),
        "denominator": len(candidate_counts),
    }
    analysis["answer_consistency"]["by_lexical_exact_match"] = {
        str(label).lower(): {
            "n_answered_with_label": sum(row["lexical_labels"].get("lexical_exact_match") is label
                                         for row in lexical_candidates),
            **{
                field: _ratio_summary([
                    row["inference_features"]["C_repeated_generation"] for row in lexical_candidates
                    if row["lexical_labels"].get("lexical_exact_match") is label
                ], field) for field in ("answer_entropy_bits", "primary_answer_agreement_fraction",
                                        "most_common_answer_frequency")
            },
        } for label in (True, False)
    }
    analysis["support"] = {
        "annotation_status_counts": dict(Counter(row["evidence_support"]["annotation_status"] for row in completed)),
        "complete_acquired": sum(row["evidence_support"]["complete_support_acquired"] is True for row in completed),
        "complete_visible": sum(row["evidence_support"]["complete_support_visible"] is True for row in completed),
        "semantic_sufficiency": "not assessed",
    }
    feature_names = [name for group, names in FEATURE_ALLOWLIST.items() if group != "D_semantic_assessment" for name in names]
    missingness = {}
    near_constant = []
    for group, names in FEATURE_ALLOWLIST.items():
        if group == "D_semantic_assessment":
            continue
        for name in names:
            values = [row["inference_features"].get(group, {}).get(name) for row in completed]
            nonmissing = [value for value in values if value is not None]
            missingness[name] = {"missing": len(values) - len(nonmissing), "n": len(values)}
            if nonmissing and len({json.dumps(value, sort_keys=True) for value in nonmissing}) <= 1:
                near_constant.append(name)
    analysis["feature_availability"] = {"missingness": missingness, "constant_or_near_constant": near_constant,
                                        "feature_count": len(feature_names),
                                        "semantic_feature_group": "not implemented"}
    analysis["retrieval_distributions"] = {
        feature: _ratio_summary([row["inference_features"]["A_retrieval_only"] for row in completed], feature)
        for feature in ("retrieved_passage_count", "unique_source_document_count", "bm25_top_score",
                        "bm25_mean_score", "bm25_score_std", "bm25_top_two_margin", "question_term_coverage")
    }
    contingency: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in completed:
        label = row["lexical_labels"].get("lexical_exact_match")
        support_label = row["evidence_support"].get("complete_support_visible")
        if isinstance(label, bool) and isinstance(support_label, bool):
            contingency[str(label).lower()][str(support_label).lower()] += 1
    analysis["lexical_answer_support_contingency"] = {key: dict(value) for key, value in contingency.items()}
    analysis["resources"] = _resource_summary(
        _jsonl(Path(manifest["run_directory"]) / "primary.jsonl"), sample_rows,
    )
    dev_rows = [row for row in lexical_candidates if row.get("partition") == "development"
                and isinstance(row["lexical_labels"].get("lexical_exact_match"), bool)]
    dev_labels = [int(row["lexical_labels"]["lexical_exact_match"]) for row in dev_rows]
    prevalence = sum(dev_labels) / len(dev_labels) if dev_labels else None
    candidate_signals = {
        "constant_probability_development_prevalence": ([prevalence] * len(dev_rows) if prevalence is not None else []),
        "self_reported_confidence": [row["inference_features"]["B_single_answer"].get("self_reported_probability_correct") for row in dev_rows],
        "primary_answer_agreement": [row["inference_features"]["C_repeated_generation"].get("primary_answer_agreement_fraction") for row in dev_rows],
        "most_common_answer_frequency": [row["inference_features"]["C_repeated_generation"].get("most_common_answer_frequency") for row in dev_rows],
        "inverse_lexical_entropy": [(-float(row["inference_features"]["C_repeated_generation"]["answer_entropy_bits"])
                                      if row["inference_features"]["C_repeated_generation"].get("answer_entropy_bits") is not None else None)
                                     for row in dev_rows],
    }
    baselines: dict[str, Any] = {"target": "answered-case normalized lexical exact match",
                                "partition": "development only", "positive_prevalence": prevalence,
                                "n_labeled": len(dev_rows), "signals": {}}
    for name, values in candidate_signals.items():
        paired = [(label, score) for label, score in zip(dev_labels, values, strict=True) if score is not None]
        baselines["signals"][name] = _rank_metrics([item[0] for item in paired], [float(item[1]) for item in paired])
    analysis["development_signal_baselines"] = baselines
    analysis["heldout_use"] = "internal test partition not used for fitting, threshold choice, or feature selection"
    return analysis


def export_review_sample(output_dir: Path, *, count: int = 50, seed: str = "UA-003A-REVIEW-50-v1") -> Path:
    rows = [row for row in _jsonl(output_dir / "primary.jsonl")
            if row.get("assignment_status") == "completed" and row.get("investigation_result", {}).get("answer")]
    chosen: list[dict[str, Any]] = []
    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        exact = row.get("evaluation_labels", {}).get("lexical_exact_match")
        confidence = row.get("investigation_result", {}).get("model_reported_uncertainty", {})
        value, _ = validate_reported_confidence(confidence.get(SELF_CONFIDENCE_FIELD),
                                                 field_present=SELF_CONFIDENCE_FIELD in confidence)
        conf_bin = "unknown" if value is None else "low" if value < 0.34 else "mid" if value < 0.67 else "high"
        support = row.get("evaluation_labels", {}).get("visible_positive_support_recall")
        support_bin = "unknown" if support is None else "complete" if support == 1 else "incomplete"
        label_bin = "exact" if exact is True else "lexical_mismatch" if exact is False else "unlabeled"
        strata[f"{label_bin}|{conf_bin}|{support_bin}"].append(row)
    for values in strata.values():
        values.sort(key=lambda row: hashlib.sha256(f"{seed}|{row['question_id']}".encode()).hexdigest())
    while len(chosen) < min(count, len(rows)):
        progressed = False
        for key in sorted(strata):
            available = strata[key]
            if available and len(chosen) < count:
                chosen.append(available.pop(0))
                progressed = True
        if not progressed:
            break
    packet_path = output_dir / "review_sample.jsonl"
    key_path = output_dir / "review_sample_key.json"
    packet_rows = []
    mapping = {}
    for index, row in enumerate(chosen, start=1):
        review_id = f"ua003a-review-{index:03d}"
        packet_rows.append({"review_id": review_id, "question": row["question"],
                            "reference_answers": row.get("reference_answers", []),
                            "candidate_answer": row["investigation_result"].get("answer")})
        mapping[review_id] = row["question_id"]
    packet_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in packet_rows),
                           encoding="utf-8")
    _write_json_atomic(key_path, mapping)
    return packet_path


def export_representative_traces(
    output_dir: Path, *, count: int = 12, seed: str = "UA-003A-TRACE-12-v1",
) -> Path:
    primary_rows = [row for row in _jsonl(output_dir / "primary.jsonl")
                    if row.get("assignment_status") == "completed"]
    sample_rows = [_derived_sample_row(row) for row in _jsonl(output_dir / "samples.jsonl")]
    samples_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in sample_rows:
        samples_by_case[str(sample.get("question_id"))].append(sample)
    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in primary_rows:
        support_recall = row.get("evaluation_labels", {}).get("visible_positive_support_recall")
        support = ("unavailable" if support_recall is None else "complete" if support_recall == 1.0 else "incomplete")
        exact = row.get("evaluation_labels", {}).get("lexical_exact_match")
        key = "|".join((str(row.get("investigation_result", {}).get("decision")),
                        str(support), str(exact)))
        strata[key].append(row)
    for values in strata.values():
        values.sort(key=lambda row: hashlib.sha256(f"{seed}|{row['question_id']}".encode()).hexdigest())
    chosen: list[dict[str, Any]] = []
    while len(chosen) < min(count, len(primary_rows)):
        progressed = False
        for key in sorted(strata):
            if strata[key] and len(chosen) < count:
                chosen.append(strata[key].pop(0))
                progressed = True
        if not progressed:
            break
    output_rows = [{
        "question_id": row["question_id"],
        "source_question_id": row.get("source_question_id"),
        "partition": row.get("partition"),
        "case_type": row.get("case_type"),
        "question": row.get("question"),
        "decision": row["investigation_result"].get("decision"),
        "answer": row["investigation_result"].get("answer"),
        "model_reported_uncertainty": row["investigation_result"].get("model_reported_uncertainty"),
        "evaluation_labels": row.get("evaluation_labels"),
        "resource_usage": row["investigation_result"].get("resource_usage"),
        "evidence": row["investigation_result"].get("evidence"),
        "trace": row["investigation_result"].get("trace"),
        "repeated_samples": samples_by_case.get(row["question_id"], []),
    } for row in chosen]
    path = output_dir / "representative_traces.json"
    _write_json_atomic(path, {
        "selection_rule": "round-robin over primary decision, complete-visible-support, and lexical-EM strata; hash-tied order",
        "selection_seed": seed,
        "case_count": len(output_rows),
        "cases": output_rows,
    })
    return path


def summarise_uncertainty_run(output_dir: Path) -> dict[str, Any]:
    output_dir = output_dir.expanduser().resolve()
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Uncertainty run manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    derived_versions = set(manifest.get("offline_derived_feature_versions", []))
    if manifest.get("feature_version") != UNCERTAINTY_FEATURE_VERSION:
        if isinstance(manifest.get("feature_version"), str):
            derived_versions.add(manifest["feature_version"])
        derived_versions.add(UNCERTAINTY_FEATURE_VERSION)
        manifest["offline_derived_feature_versions"] = sorted(derived_versions)
    if manifest.get("schema_version") != UNCERTAINTY_OBSERVATION_SCHEMA_VERSION:
        schema_versions = set(manifest.get("offline_derived_schema_versions", []))
        if isinstance(manifest.get("schema_version"), str):
            schema_versions.add(manifest["schema_version"])
        schema_versions.add(UNCERTAINTY_OBSERVATION_SCHEMA_VERSION)
        manifest["offline_derived_schema_versions"] = sorted(schema_versions)
    if manifest.get("label_version") != SCORING_VERSION:
        label_versions = set(manifest.get("offline_derived_label_versions", []))
        if isinstance(manifest.get("label_version"), str):
            label_versions.add(manifest["label_version"])
        label_versions.add(SCORING_VERSION)
        manifest["offline_derived_label_versions"] = sorted(label_versions)
    failure_version_changed = manifest.get("failure_classification_version") != FAILURE_CLASSIFICATION_VERSION
    failure_versions = set(manifest.get("offline_derived_failure_classification_versions", []))
    if isinstance(manifest.get("failure_classification_version"), str):
        failure_versions.add(manifest["failure_classification_version"])
    failure_versions.add(FAILURE_CLASSIFICATION_VERSION)
    manifest["offline_derived_failure_classification_versions"] = sorted(failure_versions)
    manifest["failure_classification_version"] = FAILURE_CLASSIFICATION_VERSION
    if (manifest.get("feature_version") != UNCERTAINTY_FEATURE_VERSION
            or manifest.get("schema_version") != UNCERTAINTY_OBSERVATION_SCHEMA_VERSION
            or manifest.get("label_version") != SCORING_VERSION
            or failure_version_changed):
        _write_json_atomic(manifest_path, manifest)
    manifest["run_directory"] = str(output_dir)
    primary_rows = _jsonl(output_dir / "primary.jsonl")
    sample_rows = [_derived_sample_row(row) for row in _jsonl(output_dir / "samples.jsonl")]
    observations = _observations(output_dir)
    _write_json_atomic(output_dir / "observations.json", {"schema_version": UNCERTAINTY_OBSERVATION_SCHEMA_VERSION,
                                                            "feature_version": UNCERTAINTY_FEATURE_VERSION,
                                                            "failure_classification_version": FAILURE_CLASSIFICATION_VERSION,
                                                            "observations": observations})
    analysis = _analysis(observations, sample_rows, manifest)
    _write_json_atomic(output_dir / "analysis.json", analysis)
    summary = {"run_directory": str(output_dir), "primary_records": len(primary_rows),
               "repeated_records": len(sample_rows),
               "derived_schema_version": UNCERTAINTY_OBSERVATION_SCHEMA_VERSION,
               "derived_feature_version": UNCERTAINTY_FEATURE_VERSION,
               "derived_label_version": SCORING_VERSION,
               "failure_classification_version": FAILURE_CLASSIFICATION_VERSION,
               "analysis": analysis}
    _write_json_atomic(output_dir / "summary.json", summary)
    if primary_rows and len(primary_rows) == manifest.get("expected_primary_assignments"):
        export_review_sample(output_dir)
    if primary_rows:
        export_representative_traces(output_dir)
    return summary


def load_uncertainty_hotpot_sample(
    path: Path, *, count: int, selection_version: str = DEFAULT_SELECTION_VERSION,
    exclude_source_ids: Iterable[str] = (),
) -> tuple[dict[str, Any], list[EvaluationCase]]:
    return load_hotpot_cases(path, count=count, selection_version=selection_version,
                             exclude_source_ids=exclude_source_ids)
