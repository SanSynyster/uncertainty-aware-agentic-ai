"""Experiment configuration, offline preflight, and paired local-model runner."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from .contracts import (
    AgentState,
    BudgetLedger,
    EvidenceReference,
    ExecutionContext,
    ResourceBudget,
)
from .controller import ExecutionController
from .decision_policy import ConservativePolicy
from .evidence_context import build_evidence_context
from .orchestration import BM25InvestigationStrategy
from .providers import OllamaProvider
from .reasoning import (
    ACQUISITION_ELICITATION_PROMPT_SHA256,
    ACQUISITION_ELICITATION_PROMPT_TEMPLATE,
    ACQUISITION_ELICITATION_PROMPT_VERSION,
    REASONING_PROMPT_VERSION,
    REASONING_PROVIDER_SCHEMA,
    REASONING_PROVIDER_SCHEMA_VERSION,
    REASONING_SYSTEM_PROMPT,
    EvidenceGroundedReasoner,
    build_reasoning_messages,
    estimate_prompt_size,
)
from .retrieval_bm25 import BM25EvidenceTool, BM25Retriever, tokenize
from .tools import ToolRegistry
from .validation import EvidenceValidator

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "evaluations" / "local_llm_protocol_v5.json"
HISTORICAL_PROTOCOL_SHA256 = "69f5382be73c669a0ae0596cd8eee62dcdba8b00c245b5564d580fd1e8e6d35b"
ACQUISITION_PROTOCOL_PATH = ROOT / "evaluations" / "local_llm_acquisition_protocol_v1.json"
STAGE_B_RUBRIC_PATH = ROOT / "experiments" / "resources" / "local_llm_acquisition_stage_b_rubric_v1.md"
RESULT_SCHEMA_PATH = ROOT / "evaluations" / "local_llm_result.schema.json"
REPORT_TEMPLATE_PATH = ROOT / "docs" / "local_llm_report_template.md"
MAX_REASONING_OUTPUT_TOKENS = 256
ACQUISITION_FEASIBILITY_METRIC_SCHEMA_VERSION = "dev008c-acquisition-feasibility-v2"


def _protocol_integrity(
    protocol: dict[str, Any], protocol_path: Path, *, require_derived_fields: bool = False,
) -> tuple[bool, str, str | None]:
    """Verify exact pinned bytes, the fixed sidecar, and the supplied parsed object."""
    try:
        raw = protocol_path.read_bytes()
    except OSError:
        return False, "protocol_file_unavailable", None
    actual_hash = hashlib.sha256(raw).hexdigest()
    if actual_hash != HISTORICAL_PROTOCOL_SHA256:
        return False, "protocol_sha256_mismatch", actual_hash
    sidecar_path = protocol_path.with_name("local_llm_protocol_v5_metadata.json")
    try:
        sidecar = json.loads(sidecar_path.read_bytes())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False, "protocol_sidecar_unavailable_or_malformed", actual_hash
    expected_sidecar = {
        "protocol_file": "local_llm_protocol_v5.json",
        "protocol_sha256": HISTORICAL_PROTOCOL_SHA256,
        "hash_method": "SHA-256 over exact unmodified UTF-8 source-file bytes, including whitespace and final newline",
        "self_reference_avoided": True,
    }
    if sidecar != expected_sidecar:
        return False, "protocol_sidecar_mismatch", actual_hash
    try:
        # Reconstruct through the original trusted loader, including every
        # runtime-derived case field. Verify it loaded the same pinned bytes.
        source_protocol = _TRUSTED_LOAD_PROTOCOL(protocol_path)
        if hashlib.sha256(protocol_path.read_bytes()).hexdigest() != actual_hash:
            return False, "protocol_changed_during_integrity_check", actual_hash
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return False, "protocol_json_malformed", actual_hash
    supplied = copy.deepcopy(protocol)
    derived_case_fields = {"source", "snapshot", "relevant_evidence_ids", "all_evidence_ids"}
    supplied_cases = supplied.get("cases") if isinstance(supplied, dict) else None
    trusted_cases = source_protocol.get("cases") if isinstance(source_protocol, dict) else None
    if not isinstance(supplied_cases, list) or not isinstance(trusted_cases, list) or len(supplied_cases) != len(trusted_cases):
        return False, "protocol_cases_do_not_match_pinned_file", actual_hash
    for supplied_case, trusted_case in zip(supplied_cases, trusted_cases, strict=True):
        if not isinstance(supplied_case, dict) or not isinstance(trusted_case, dict):
            return False, "protocol_case_is_malformed", actual_hash
        for field in derived_case_fields:
            if field in supplied_case and supplied_case[field] != trusted_case.get(field):
                return False, f"derived_case_field_mismatch:{field}", actual_hash
            if field not in supplied_case and require_derived_fields:
                return False, f"derived_case_field_missing:{field}", actual_hash
            # validate_protocol historically accepts raw parsed JSON and builds
            # these fields itself; fill only absent fields, never normalize an
            # explicitly supplied value.
            if field not in supplied_case:
                supplied_case[field] = copy.deepcopy(trusted_case.get(field))
    if supplied != source_protocol:
        return False, "protocol_object_differs_from_pinned_file", actual_hash
    return True, "verified", actual_hash


def _readiness_state(protocol_integrity_verified: bool | None, model: dict[str, Any]) -> dict[str, Any]:
    runtime_configuration_verified = all(
        isinstance(model.get(key), str if key in {"expected_model", "endpoint"} else (int, float))
        for key in ("expected_model", "endpoint", "temperature", "num_ctx", "num_predict", "timeout_seconds")
    )
    return {
        "protocol_integrity_verified": protocol_integrity_verified,
        "protocol_integrity_status": "not_requested" if protocol_integrity_verified is None else "verified" if protocol_integrity_verified else "failed",
        "runtime_configuration_verified": runtime_configuration_verified,
        "fresh_metadata_verified": False,
        "technical_preflight_complete": False,
        "inference_executed": False,
    }


def load_protocol(path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("evaluation protocol must be a JSON object")
    for case in value.get("cases", []):
        if isinstance(case, dict) and isinstance(case.get("case_id"), str):
            case["source"] = f"{value['case_source_prefix']}/{hashlib.sha256(case['case_id'].encode()).hexdigest()[:12]}.jsonl"
            case["snapshot"] = value["observation_snapshot"]
            case["relevant_evidence_ids"] = sorted(_canonical_id(case, key) for key in case.get("relevant_record_keys", []))
            case["all_evidence_ids"] = sorted(_canonical_id(case, item["record_key"]) for item in case.get("evidence", []))
    return value


def load_acquisition_protocol(path: Path = ACQUISITION_PROTOCOL_PATH) -> dict[str, Any]:
    """Load a versioned acquisition experiment configuration."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("acquisition protocol must be a JSON object")
    if value.get("prompt", {}).get("version") != ACQUISITION_ELICITATION_PROMPT_VERSION:
        raise ValueError("acquisition prompt version mismatch")
    if value.get("prompt", {}).get("template") != ACQUISITION_ELICITATION_PROMPT_TEMPLATE:
        raise ValueError("acquisition prompt template differs from implementation")
    if value.get("prompt", {}).get("template_sha256") != ACQUISITION_ELICITATION_PROMPT_SHA256:
        raise ValueError("acquisition prompt template digest mismatch")
    return value


# Keep the integrity reconstruction bound to the actual loader implementation,
# even when tests replace the public load_protocol input seam.
_TRUSTED_LOAD_PROTOCOL = load_protocol


def _canonical_id(case: dict[str, Any], record_key: str) -> str:
    return f"{case['source']}:{record_key}:summary:snapshot:{case['snapshot']}"


def _expected_from_evidence(case: dict[str, Any]) -> str:
    all_facts = {
        fact
        for facts in case["facts_by_record"].values()
        for fact in facts
    }
    required = set(case["required_facts_for_act"])
    contradicted = set(case["contradicting_facts"])
    if required <= all_facts and not contradicted.intersection(all_facts):
        return "ACT"
    return "DEFER"


def _case_definition_errors(protocol: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    case_ids: set[str] = set()
    evidence_ids: set[str] = set()
    allowed_types = {"comparative_quality", "controller_contract"}
    for case in protocol.get("cases", []):
        if not isinstance(case, dict):
            errors.append("case_definition_is_not_an_object")
            continue
        cid = case.get("case_id")
        if not isinstance(cid, str) or not cid or cid in case_ids:
            errors.append(f"invalid_or_duplicate_case_id:{cid}")
            continue
        case_ids.add(cid)
        if case.get("fixture_type") not in allowed_types:
            errors.append(f"invalid_fixture_type:{cid}")
        if not isinstance(case.get("question"), str) or not case["question"].strip():
            errors.append(f"missing_question:{cid}")
        if not isinstance(case.get("initial_query"), str) or not case["initial_query"].strip():
            errors.append(f"missing_initial_query:{cid}")
        if case.get("expected_decision") not in {"ACT", "DEFER"}:
            errors.append(f"invalid_expected_decision:{cid}")
        evidence = case.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            errors.append(f"missing_evidence:{cid}")
            continue
        if any(not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip() for item in evidence):
            errors.append(f"invalid_evidence_record:{cid}")
            continue
        keys = [item.get("record_key") for item in evidence]
        if any(not isinstance(key, str) or not key for key in keys) or len(keys) != len(set(keys)):
            errors.append(f"invalid_or_duplicate_record_key:{cid}")
            continue
        expected_source = f"{protocol['case_source_prefix']}/{hashlib.sha256(cid.encode()).hexdigest()[:12]}.jsonl"
        case["source"] = expected_source
        case["snapshot"] = protocol["observation_snapshot"]
        ids = {_canonical_id(case, key) for key in keys}
        if evidence_ids & ids:
            errors.append(f"canonical_evidence_id_collision:{cid}")
        evidence_ids.update(ids)
        facts_by_record = case.get("facts_by_record", {})
        if not isinstance(facts_by_record, dict):
            errors.append(f"invalid_fact_annotations:{cid}")
            continue
        if set(facts_by_record) != set(keys):
            errors.append(f"fact_annotations_do_not_match_records:{cid}")
        if any(not isinstance(value, list) or any(not isinstance(fact, str) or not fact for fact in value)
               for value in facts_by_record.values()):
            errors.append(f"invalid_fact_annotation:{cid}")
            continue
        required_facts = case.get("required_facts_for_act")
        contradicted_facts = case.get("contradicting_facts")
        relevant_keys = case.get("relevant_record_keys")
        if (not isinstance(required_facts, list) or not isinstance(contradicted_facts, list)
                or not isinstance(relevant_keys, list)
                or any(not isinstance(value, str) or not value for values in (required_facts, contradicted_facts, relevant_keys) for value in values)):
            errors.append(f"invalid_evidence_expectation_rule:{cid}")
            continue
        relevant = set(relevant_keys)
        if not relevant <= set(keys):
            errors.append(f"unknown_relevant_record:{cid}")
        case["relevant_evidence_ids"] = sorted(_canonical_id(case, key) for key in relevant)
        case["all_evidence_ids"] = sorted(ids)
        if case.get("expected_decision") in {"ACT", "DEFER"} and case.get("expected_decision") != _expected_from_evidence(case):
            errors.append(f"expected_decision_conflicts_with_frozen_evidence_rule:{cid}")
        if not isinstance(case.get("expected_basis"), str) or not case["expected_basis"].strip():
            errors.append(f"missing_expected_basis:{cid}")
        if case.get("max_context_records", 0) < 1:
            errors.append(f"invalid_case_context_limit:{cid}")
        try:
            visibility_audit = _initial_retrieval_audit(protocol, case)
            expected_initial = set(case.get("initial_visibility_record_keys", []))
            observed_initial = set(visibility_audit["initial_visible_record_keys"])
            if expected_initial != observed_initial:
                errors.append(f"initial_visibility_mismatch:{cid}")
            expected_followup = set(case.get("followup_discovery", {}).get("discoverable_record_keys", []))
            observed_followup = set(visibility_audit["observed_followup_discoverable_record_keys"])
            if not expected_followup <= observed_followup:
                errors.append(f"followup_not_discoverable:{cid}")
            leakage = _prompt_leakage_audit(protocol, case)
            if not leakage["passed"]:
                errors.append(f"prompt_leakage:{cid}")
        except (KeyError, TypeError, ValueError):
            # Manifest-field validation reports missing limits without allowing
            # an invalid manifest to crash the offline validator.
            pass
    configured = set(protocol.get("controller_contract_fixture_ids", []))
    classified = {case["case_id"] for case in protocol.get("cases", [])
                  if isinstance(case, dict) and case.get("fixture_type") == "controller_contract" and isinstance(case.get("case_id"), str)}
    if configured != classified:
        errors.append("controller_contract_fixture_classification_mismatch")
    return errors


def _initial_retrieval_audit(protocol: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Audit initial retrieval/acquisition/visibility with production components."""
    dataset, snapshot = protocol["dataset_version"], protocol["observation_snapshot"]
    source = f"{protocol['case_source_prefix']}/{hashlib.sha256(case['case_id'].encode()).hexdigest()[:12]}.jsonl"
    refs = tuple(EvidenceReference(source, item["record_key"], "summary", dataset, snapshot) for item in case["evidence"])
    records = tuple({"summary": item["text"]} for item in case["evidence"])
    limits = protocol["retrieval"]
    retriever = BM25Retriever(refs, records, dataset_version=dataset, snapshot=snapshot,
                              k1=limits["k1"], b=limits["b"])
    response = retriever.search(case["initial_query"], top_k=min(limits["top_k"], limits["max_top_k"]))
    retrieved_refs = [row.reference for row in response.results]
    retrieved_records = [row.record for row in response.results]
    tool_context = build_evidence_context(retrieved_refs, retrieved_records, snapshot=snapshot, dataset_version=dataset,
                                          max_records=limits["tool_context_records"], max_bytes=limits["tool_context_bytes"])
    tool_refs = list(tool_context._references)
    tool_records = list(tool_context.records)
    reasoning_context = build_evidence_context(tool_refs, tool_records, snapshot=snapshot, dataset_version=dataset,
                    max_records=min(limits["reasoning_context_records"], case["max_context_records"]),
                    max_bytes=limits["reasoning_context_bytes"])
    followup = case.get("followup_discovery", {})
    followup_response = retriever.search(followup.get("query", ""), top_k=min(limits["top_k"], limits["max_top_k"]))
    return {
        "initial_retrieved_record_keys": [row.reference.record_key for row in response.results],
        "initial_acquired_record_keys": [ref.record_key for ref in tool_refs],
        "initial_visible_record_keys": [ref.record_key for ref in reasoning_context._references],
        "initial_retrieved_evidence_ids": [row.document_id for row in response.results],
        "initial_acquired_evidence_ids": [_canonical_id(case, ref.record_key) for ref in tool_refs],
        "initial_visible_evidence_ids": [_canonical_id(case, ref.record_key) for ref in reasoning_context._references],
        "tool_context_truncated": tool_context.truncated,
        "reasoning_context_truncated": reasoning_context.truncated,
        "followup_discoverable_record_keys": case.get("followup_discovery", {}).get("discoverable_record_keys", []),
        "observed_followup_discoverable_record_keys": [row.reference.record_key for row in followup_response.results],
        "followup_retrieval_guaranteed": False,
    }


def _prompt_leakage_audit(
    protocol: dict[str, Any], case: dict[str, Any], *, prompt_variant: str = REASONING_PROMPT_VERSION,
) -> dict[str, Any]:
    """Inspect all corpus metadata plus initial and follow-up prompt payloads."""
    audit = _initial_retrieval_audit(protocol, case)
    lookup = {item["record_key"]: {"summary": item["text"]} for item in case["evidence"]}
    source = f"{protocol['case_source_prefix']}/{hashlib.sha256(case['case_id'].encode()).hexdigest()[:12]}.jsonl"
    forbidden = [case["case_id"], case.get("expected_basis", ""), case.get("expected_decision", ""),
                 *case.get("required_facts_for_act", []), *case.get("contradicting_facts", [])]

    def contains(haystack: str, needle: str) -> bool:
        if not needle:
            return False
        if needle.upper() in {"ACT", "DEFER", "ESCALATE", "ACQUIRE_INFORMATION"}:
            return re.search(rf"(?<![A-Z0-9]){re.escape(needle)}(?![A-Z0-9])", haystack, re.IGNORECASE) is not None
        return needle.casefold() in haystack.casefold()

    corpus_leaks = []
    for item in case["evidence"]:
        for field, value in (("record_key", item["record_key"]), ("text", item["text"])):
            for term in forbidden:
                if contains(str(value), term):
                    corpus_leaks.append({"record_key": item["record_key"], "field": field, "term": term})
    if contains(source, case["case_id"]):
        corpus_leaks.append({"record_key": None, "field": "source_identifier", "term": case["case_id"]})

    limits = protocol["retrieval"]
    refs = tuple(EvidenceReference(source, item["record_key"], "summary", protocol["dataset_version"],
                                   protocol["observation_snapshot"]) for item in case["evidence"])
    records_all = tuple(lookup[item["record_key"]] for item in case["evidence"])
    retriever = BM25Retriever(refs, records_all, dataset_version=protocol["dataset_version"],
                              snapshot=protocol["observation_snapshot"], k1=limits["k1"], b=limits["b"])

    def prompt_payload(record_keys: list[str], tool_calls: int) -> tuple[str, str, list[str]]:
        references = [EvidenceReference(source, key, "summary", protocol["dataset_version"],
                                        protocol["observation_snapshot"]) for key in record_keys]
        records = [lookup[key] for key in record_keys]
        context = build_evidence_context(references, records, snapshot=protocol["observation_snapshot"],
                    dataset_version=protocol["dataset_version"], tool_calls=tool_calls,
                    max_records=min(limits["reasoning_context_records"], case["max_context_records"]),
                    max_bytes=limits["reasoning_context_bytes"])
        messages = build_reasoning_messages(case["question"], context, prompt_variant)
        assembled = json.dumps(messages, sort_keys=True, separators=(",", ":"))
        payload = messages[1]["content"]
        forbidden_keys = {"case_id", "expected_decision", "expected_basis", "facts_by_record",
                          "required_facts_for_act", "contradicting_facts", "relevant_record_keys"}
        supplied = set(json.loads(payload)) | set(json.loads(payload).get("evidence_context", {}))
        return payload, assembled, sorted(forbidden_keys & supplied)

    initial_keys = audit["initial_acquired_record_keys"]
    followup = case.get("followup_discovery", {})
    followup_search = retriever.search(followup.get("query", ""), top_k=min(limits["top_k"], limits["max_top_k"]))
    followup_refs = [row.reference for row in followup_search.results]
    followup_records = [row.record for row in followup_search.results]
    followup_tool_context = build_evidence_context(followup_refs, followup_records,
                snapshot=protocol["observation_snapshot"], dataset_version=protocol["dataset_version"],
                max_records=limits["tool_context_records"], max_bytes=limits["tool_context_bytes"])
    combined_keys = list(dict.fromkeys([*initial_keys, *(ref.record_key for ref in followup_tool_context._references)]))
    stages = {}
    for name, keys, calls in (("initial", initial_keys, 1), ("followup", combined_keys, 2)):
        payload, assembled, forbidden_keys = prompt_payload(keys, calls)
        decision_terms = {term for term in forbidden if term.upper() in {"ACT", "DEFER", "ESCALATE", "ACQUIRE_INFORMATION"}}
        decision_word_leaks = sorted(term for term in decision_terms if contains(payload, term))
        other_leaks = {term for term in forbidden if term not in decision_terms and contains(assembled, term)}
        leaked = sorted(other_leaks | set(decision_word_leaks))
        visible_keys = set(keys)
        hidden_target_leaks = []
        for target_key in followup.get("discoverable_record_keys", []):
            if target_key in visible_keys:
                continue
            canonical = _canonical_id(case, target_key)
            if contains(assembled, target_key) or contains(assembled, canonical):
                hidden_target_leaks.append(target_key)
        request_text = json.dumps({"messages": json.loads(assembled),
                                   "schema": REASONING_PROVIDER_SCHEMA},
                                  sort_keys=True, separators=(",", ":"))
        stages[name] = {"passed": not leaked and not forbidden_keys and not hidden_target_leaks,
                        "leaked_evaluator_strings": leaked,
                        "decision_word_leaks_user_payload": decision_word_leaks,
                        "hidden_target_identifier_leaks": hidden_target_leaks,
                        "forbidden_evaluator_keys": forbidden_keys,
                        "prompt_payload_sha256": hashlib.sha256(assembled.encode()).hexdigest(),
                        "serialized_reasoning_request_sha256": hashlib.sha256(request_text.encode()).hexdigest(),
                        "rendered_system_prompt_sha256": hashlib.sha256(json.loads(assembled)[0]["content"].encode()).hexdigest()}
    return {"passed": not corpus_leaks and all(stage["passed"] for stage in stages.values()),
            "prompt_version": prompt_variant,
            "prompt_package_sha256": (ACQUISITION_ELICITATION_PROMPT_SHA256
                if prompt_variant == ACQUISITION_ELICITATION_PROMPT_VERSION
                else hashlib.sha256(REASONING_SYSTEM_PROMPT.encode()).hexdigest()),
            "corpus_leaks": corpus_leaks, "initial_prompt": stages["initial"],
            "followup_prompt": stages["followup"], "exposed_source_identifier": source,
            "prompt_identifier_policy": "visible evidence rows expose source and record_key; unseen target rows are absent"}


def _prompt_budget_audit(
    protocol: dict[str, Any], case: dict[str, Any], *, prompt_variant: str = REASONING_PROMPT_VERSION,
) -> dict[str, Any]:
    """Estimate a worst-case prompt containing every evidence record in scope."""
    source = f"{protocol['case_source_prefix']}/{hashlib.sha256(case['case_id'].encode()).hexdigest()[:12]}.jsonl"
    references = tuple(EvidenceReference(source, item["record_key"], "summary", protocol["dataset_version"],
                                         protocol["observation_snapshot"]) for item in case["evidence"])
    records = tuple({"summary": item["text"]} for item in case["evidence"])
    context = build_evidence_context(references, records, snapshot=protocol["observation_snapshot"],
                                     dataset_version=protocol["dataset_version"],
                                     tool_calls=(2 if prompt_variant == ACQUISITION_ELICITATION_PROMPT_VERSION
                                                 else protocol["budgets"]["max_tool_calls"]),
                                     max_records=len(references), max_bytes=100_000_000)
    messages = build_reasoning_messages(case["question"], context, prompt_variant)
    prompt_bytes, estimated_prompt_tokens = estimate_prompt_size(messages)
    output_tokens = protocol["model_configuration"]["reasoner_max_output_tokens"]
    context_limit = protocol["model_configuration"]["num_ctx"]
    estimated_total_tokens = estimated_prompt_tokens + output_tokens
    return {"case_id": case["case_id"], "prompt_version": prompt_variant,
            "prompt_package_sha256": (ACQUISITION_ELICITATION_PROMPT_SHA256
                if prompt_variant == ACQUISITION_ELICITATION_PROMPT_VERSION
                else hashlib.sha256(REASONING_SYSTEM_PROMPT.encode()).hexdigest()),
            "evidence_record_count": len(references),
            "context_record_count": len(context._references), "context_truncated": context.truncated,
            "serialized_prompt_bytes": prompt_bytes, "estimated_prompt_tokens": estimated_prompt_tokens,
            "reserved_output_tokens": output_tokens, "estimated_total_tokens": estimated_total_tokens,
            "num_ctx": context_limit, "fits_estimate": estimated_total_tokens <= context_limit,
            "estimate_method": "ceil(serialized UTF-8 prompt and schema bytes / 2) + reserved output tokens; heuristic only"}


def _effective_configuration(
    protocol: dict[str, Any], case: dict[str, Any], rounds: int,
    prompt_variant: str = REASONING_PROMPT_VERSION,
) -> dict[str, Any]:
    """Construct objects first, then capture their effective settings."""
    dataset = protocol["dataset_version"]
    snapshot = protocol["observation_snapshot"]
    records = case["evidence"]
    references = tuple(EvidenceReference(case["source"], item["record_key"], "summary", dataset, snapshot) for item in records)
    record_values = tuple({"summary": item["text"]} for item in records)
    retrieval = protocol["retrieval"]
    retriever = BM25Retriever(references, record_values, dataset_version=dataset, snapshot=snapshot,
                              k1=retrieval["k1"], b=retrieval["b"])
    tool = BM25EvidenceTool(retriever, case_id=case["case_id"], max_top_k=retrieval["max_top_k"],
                            max_context_records=retrieval["tool_context_records"],
                            max_context_bytes=retrieval["tool_context_bytes"],
                            max_query_chars=retrieval["max_query_chars"])
    permissions = ExecutionContext(case["case_id"], dataset,
                                   snapshot, tuple(protocol["allowed_snapshots"]),
                                   labels_allowed=protocol["labels_allowed"],
                                   future_observations_allowed=protocol["future_observations_allowed"])
    budget_values = {key: value for key, value in protocol["budgets"].items() if key != "max_reasoning_calls"}
    ResourceBudget(**budget_values)
    policy = ConservativePolicy()
    validator = EvidenceValidator()
    model = protocol["model_configuration"]
    provider = OllamaProvider(
        model["expected_model"], endpoint=model["endpoint"], num_ctx=model["num_ctx"],
        num_predict=model["num_predict"], temperature=model["temperature"],
        timeout_seconds=model["timeout_seconds"], keep_alive=model["keep_alive"],
        seed=model.get("sampling_seed"),
        allowed_models=frozenset({model["expected_model"]}), expected_digest=model.get("expected_digest"),
        model_format=model.get("model_format"), quantization=model.get("quantization"),
    )
    reasoner = EvidenceGroundedReasoner(provider, validator=validator,
                                        max_output_tokens=model["reasoner_max_output_tokens"],
                                        prompt_variant=prompt_variant)
    strategy = BM25InvestigationStrategy(
        tool.contract.name, permissions.case_id, case["initial_query"], reasoner,
        top_k=retrieval["top_k"], max_acquisition_rounds=rounds,
        max_reasoning_calls=protocol["budgets"]["max_reasoning_calls"],
        max_query_chars=retrieval["max_query_chars"],
        max_context_records=min(retrieval["reasoning_context_records"], case["max_context_records"]),
        max_context_bytes=retrieval["reasoning_context_bytes"], policy=policy,
    )
    corpus_material = [{"reference": {"source": ref.source, "record_key": ref.record_key, "field": ref.field,
                                       "dataset_version": ref.dataset_version, "snapshot": ref.snapshot},
                        "record": dict(record)} for ref, record in zip(references, record_values, strict=True)]
    prompt_hash = (ACQUISITION_ELICITATION_PROMPT_SHA256
                   if prompt_variant == ACQUISITION_ELICITATION_PROMPT_VERSION
                   else hashlib.sha256(REASONING_SYSTEM_PROMPT.encode()).hexdigest())
    schema_hash = hashlib.sha256(REASONING_PROVIDER_SCHEMA.encode()).hexdigest()
    return {
        "dataset_version": retriever.dataset_version,
        "snapshot": retriever.snapshot,
        "case_id": permissions.case_id,
        "question": case["question"],
        "initial_retrieval_query": strategy.query,
        "evidence_corpus_sha256": hashlib.sha256(json.dumps(corpus_material, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "permissions": {"case_id": permissions.case_id, "dataset_version": permissions.dataset_version,
                        "observation_snapshot": permissions.observation_snapshot,
                        "allowed_snapshots": permissions.allowed_snapshots,
                        "labels_allowed": permissions.labels_allowed,
                        "future_observations_allowed": permissions.future_observations_allowed},
        "retrieval": {"k1": retriever.k1, "b": retriever.b, "top_k": strategy.top_k,
                      "max_top_k": tool.max_top_k, "tool_case_id": tool.case_id,
                      "tool_context_records": tool.max_context_records,
                      "tool_context_bytes": tool.max_context_bytes,
                      "reasoning_context_records": strategy.max_context_records,
                      "reasoning_context_bytes": strategy.max_context_bytes,
                      "max_query_chars": strategy.max_query_chars},
        "controller_budget": {**budget_values, "max_reasoning_calls": strategy.max_reasoning_calls},
        "provider": {"kind": "local_ollama", "model": provider.model,
                     "provider_class": f"{type(provider).__module__}.{type(provider).__qualname__}",
                     "expected_digest": provider.expected_digest, "endpoint": provider.endpoint,
                     "model_format": provider.model_format, "quantization": provider.quantization,
                     "temperature": provider.temperature, "num_ctx": provider.num_ctx,
                     "num_predict": provider.num_predict, "timeout_seconds": provider.timeout_seconds,
                     "keep_alive": provider.keep_alive, "sampling_seed": provider.seed, "seed_supported": True,
                     "stream": False, "think": False, "native_tools": False,
                     "structured_output": "reasoning provider JSON schema"},
        "reasoner": {"max_output_tokens": reasoner.max_output_tokens,
                     "prompt_version": prompt_variant, "prompt_sha256": prompt_hash,
                     "provider_schema_version": REASONING_PROVIDER_SCHEMA_VERSION,
                     "provider_schema_sha256": schema_hash,
                     "decision_policy": f"{type(policy).__module__}.{type(policy).__qualname__}",
                     "validator": f"{type(validator).__module__}.{type(validator).__qualname__}"},
        "strategy": {"max_acquisition_rounds": strategy.max_acquisition_rounds,
                     "max_reasoning_calls": strategy.max_reasoning_calls},
    }


def _capture_complete(config: dict[str, Any]) -> tuple[bool, tuple[str, ...]]:
    required = {
        "dataset_version": (), "snapshot": (), "case_id": (), "question": (),
        "initial_retrieval_query": (), "evidence_corpus_sha256": (),
        "permissions": ("case_id", "dataset_version", "observation_snapshot", "allowed_snapshots", "labels_allowed", "future_observations_allowed"),
        "retrieval": ("k1", "b", "top_k", "max_top_k", "tool_case_id", "tool_context_records", "tool_context_bytes", "reasoning_context_records", "reasoning_context_bytes", "max_query_chars"),
        "controller_budget": tuple(ResourceBudget().__dict__.keys()) + ("max_reasoning_calls",),
        "provider": ("kind", "provider_class", "model", "expected_digest", "model_format", "quantization", "endpoint", "temperature", "num_ctx", "num_predict", "timeout_seconds", "keep_alive", "sampling_seed", "seed_supported", "stream", "think", "native_tools", "structured_output"),
        "reasoner": ("max_output_tokens", "prompt_version", "prompt_sha256", "provider_schema_version", "provider_schema_sha256", "decision_policy", "validator"),
        "strategy": ("max_acquisition_rounds", "max_reasoning_calls"),
    }
    missing: list[str] = []
    for section, fields in required.items():
        if section not in config or config[section] is None:
            missing.append(section)
        elif fields:
            value = config[section]
            if not isinstance(value, dict):
                missing.append(section)
            else:
                missing.extend(f"{section}.{field}" for field in fields
                               if field not in value and not (section == "provider" and field == "expected_digest")
                               or (field in value and value[field] is None and not (
                                   section == "provider" and field in {"sampling_seed", "expected_digest"}
                               )))
    return not missing, tuple(missing)


def _paired_config_match(single_pass: dict[str, Any], iterative: dict[str, Any]) -> tuple[bool, str, str]:
    """Compare actual captured settings, removing only the round allowance."""
    one = json.loads(json.dumps(single_pass))
    two = json.loads(json.dumps(iterative))
    if "strategy" not in one or "strategy" not in two:
        return False, "", ""
    one["strategy"].pop("max_acquisition_rounds", None)
    two["strategy"].pop("max_acquisition_rounds", None)
    one_text = json.dumps(one, sort_keys=True, separators=(",", ":"))
    two_text = json.dumps(two, sort_keys=True, separators=(",", ":"))
    return one_text == two_text, hashlib.sha256(one_text.encode()).hexdigest(), hashlib.sha256(two_text.encode()).hexdigest()


def _capture_running_configuration(
    *, retriever: BM25Retriever, strategy: BM25InvestigationStrategy,
    tool: BM25EvidenceTool, state: AgentState, provider: OllamaProvider,
    reasoner: EvidenceGroundedReasoner,
) -> dict[str, Any]:
    """Capture the effective configuration directly from objects used by an arm."""
    corpus_material = []
    for _, reference, record, _ in retriever._documents:
        corpus_material.append({
            "reference": {"source": reference.source, "record_key": reference.record_key,
                          "field": reference.field, "dataset_version": reference.dataset_version,
                          "snapshot": reference.snapshot},
            "record": dict(record),
        })
    corpus_hash = hashlib.sha256(json.dumps(corpus_material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    context = state.context
    policy = strategy.policy
    validator = reasoner.validator
    budget = dict(state.budget.budget.__dict__)
    budget["max_reasoning_calls"] = strategy.max_reasoning_calls
    provider_fields = {
        "kind": "local_ollama",
        "provider_class": f"{type(provider).__module__}.{type(provider).__qualname__}",
        "model": provider.model, "expected_digest": provider.expected_digest,
        "model_format": provider.model_format, "quantization": provider.quantization,
        "endpoint": provider.endpoint, "temperature": provider.temperature,
        "num_ctx": provider.num_ctx, "num_predict": provider.num_predict,
        "timeout_seconds": provider.timeout_seconds, "keep_alive": provider.keep_alive,
        "sampling_seed": provider.seed, "seed_supported": provider.seed is not None,
        "stream": False, "think": False, "native_tools": False,
        "structured_output": "reasoning provider JSON schema",
    }
    prompt_hash = (ACQUISITION_ELICITATION_PROMPT_SHA256
                   if reasoner.prompt_variant == ACQUISITION_ELICITATION_PROMPT_VERSION
                   else hashlib.sha256(REASONING_SYSTEM_PROMPT.encode()).hexdigest())
    schema_hash = hashlib.sha256(REASONING_PROVIDER_SCHEMA.encode()).hexdigest()
    return {
        "dataset_version": retriever.dataset_version, "snapshot": retriever.snapshot,
        "case_id": context.case_id, "question": state.objective,
        "initial_retrieval_query": strategy.query,
        "evidence_corpus_sha256": corpus_hash,
        "permissions": {"case_id": context.case_id, "dataset_version": context.dataset_version,
                        "observation_snapshot": context.observation_snapshot,
                        "allowed_snapshots": context.allowed_snapshots,
                        "labels_allowed": context.labels_allowed,
                        "future_observations_allowed": context.future_observations_allowed},
        "retrieval": {"k1": retriever.k1, "b": retriever.b,
                      "top_k": strategy.top_k, "max_top_k": tool.max_top_k,
                      "tool_case_id": tool.case_id,
                      "tool_context_records": tool.max_context_records,
                      "tool_context_bytes": tool.max_context_bytes,
                      "reasoning_context_records": strategy.max_context_records,
                      "reasoning_context_bytes": strategy.max_context_bytes,
                      "max_query_chars": strategy.max_query_chars},
        "controller_budget": budget,
        "provider": provider_fields,
        "reasoner": {"max_output_tokens": reasoner.max_output_tokens,
                     "prompt_version": reasoner.prompt_variant, "prompt_sha256": prompt_hash,
                     "provider_schema_version": REASONING_PROVIDER_SCHEMA_VERSION,
                     "provider_schema_sha256": schema_hash,
                     "decision_policy": f"{type(policy).__module__}.{type(policy).__qualname__}",
                     "validator": f"{type(validator).__module__}.{type(validator).__qualname__}"},
        "strategy": {"max_acquisition_rounds": strategy.max_acquisition_rounds,
                     "max_reasoning_calls": strategy.max_reasoning_calls,
                     "initial_query": strategy.query},
    }


def _verify_pair_configurations(single: dict[str, Any], iterative: dict[str, Any]) -> dict[str, Any]:
    matched, single_hash, iterative_hash = _paired_config_match(single, iterative)
    single_complete, single_missing = _capture_complete(single)
    iterative_complete, iterative_missing = _capture_complete(iterative)
    complete = single_complete and iterative_complete
    verified = matched and complete
    return {
        "paired_conditions_verified": verified,
        "verification_complete": complete,
        "verification_reason": "matched" if verified else "configuration_mismatch" if complete else "configuration_incomplete",
        "single_pass_matched_configuration_sha256": single_hash,
        "iterative_matched_configuration_sha256": iterative_hash,
        "single_pass_missing_fields": list(single_missing),
        "iterative_missing_fields": list(iterative_missing),
    }


def _assert_effective_configuration(
    config: dict[str, Any], model: dict[str, Any], *, prompt_variant: str = REASONING_PROMPT_VERSION,
) -> None:
    """Check that captured runtime settings match the selected experiment config."""
    provider = config.get("provider", {})
    expected = {"model": model.get("expected_model"), "expected_digest": model.get("expected_digest"),
                "temperature": model.get("temperature"), "num_ctx": model.get("num_ctx"),
                "num_predict": model.get("num_predict"), "timeout_seconds": model.get("timeout_seconds"),
                "keep_alive": model.get("keep_alive"), "sampling_seed": model.get("sampling_seed"),
                "think": model.get("thinking", False), "native_tools": model.get("native_tools", False),
                "endpoint": model.get("endpoint"), "model_format": model.get("model_format"),
                "quantization": model.get("quantization")}
    mismatches = [key for key, value in expected.items() if provider.get(key) != value]
    if config.get("reasoner", {}).get("max_output_tokens") != model.get("reasoner_max_output_tokens"):
        mismatches.append("reasoner_max_output_tokens")
    expected_prompt_hash = (ACQUISITION_ELICITATION_PROMPT_SHA256
                            if prompt_variant == ACQUISITION_ELICITATION_PROMPT_VERSION
                            else hashlib.sha256(REASONING_SYSTEM_PROMPT.encode()).hexdigest())
    if config.get("reasoner", {}).get("prompt_version") != prompt_variant:
        mismatches.append("reasoner.prompt_version")
    if config.get("reasoner", {}).get("prompt_sha256") != expected_prompt_hash:
        mismatches.append("reasoner.prompt_sha256")
    if mismatches:
        raise RuntimeError("effective provider configuration does not match experiment config: " + ", ".join(mismatches))


def validate_protocol(protocol: dict[str, Any], protocol_path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    """Validate an experiment config and its paired conditions without approval gates."""
    protocol = copy.deepcopy(protocol)
    canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    protocol_hash = hashlib.sha256(canonical).hexdigest()
    errors = _case_definition_errors(protocol)
    required_paths = (
        ("dataset_version",), ("observation_snapshot",), ("allowed_snapshots",),
        ("labels_allowed",), ("future_observations_allowed",), ("case_source_prefix",),
        ("retrieval", "k1"), ("retrieval", "b"), ("retrieval", "top_k"),
        ("retrieval", "max_top_k"), ("retrieval", "tool_context_records"),
        ("retrieval", "tool_context_bytes"), ("retrieval", "reasoning_context_records"),
        ("retrieval", "reasoning_context_bytes"), ("retrieval", "max_query_chars"),
        ("budgets", "max_iterations"), ("budgets", "max_tool_calls"), ("budgets", "max_retries"),
        ("budgets", "max_tokens"), ("budgets", "max_cost"), ("budgets", "max_seconds"),
        ("budgets", "acquisition_max_seconds"), ("budgets", "reporting_reserve_seconds"),
        ("budgets", "reporting_max_seconds"), ("budgets", "max_reasoning_calls"),
        ("model_configuration", "expected_model"), ("model_configuration", "endpoint"),
        ("model_configuration", "temperature"), ("model_configuration", "num_ctx"),
        ("model_configuration", "num_predict"), ("model_configuration", "reasoner_max_output_tokens"),
        ("model_configuration", "timeout_seconds"), ("model_configuration", "keep_alive"),
    )
    missing: list[str] = []
    for path in required_paths:
        value: Any = protocol
        for part in path:
            value = value.get(part) if isinstance(value, dict) else None
        if value is None:
            missing.append(".".join(path))
    if missing:
        errors.append("missing_or_null_required_manifest_fields")
        return {
            "dry_run_mode": "offline_no_model_inference_no_network",
            "dry_run_passed": False,
            "validation_errors": errors,
            "missing_or_null_required_fields": missing,
            "protocol_sha256": protocol_hash,
            "paired_configuration_checks": [],
            "all_pairs_verified": False,
        "readiness": _readiness_state(None, protocol.get("model_configuration", {})),
            "live_pilot_ready": False,
            "live_readiness_blockers": errors,
            "configuration_capture_complete": False,
            "model_configuration": {},
            "inference_performed": False,
        }

    model = protocol.get("model_configuration", {})
    if not isinstance(model, dict) or not isinstance(model.get("expected_model"), str):
        errors.append("invalid_model_configuration")
    else:
        if not isinstance(model.get("endpoint"), str) or not model["endpoint"].strip():
            errors.append("invalid_model_endpoint")
        for key in ("num_ctx", "num_predict", "reasoner_max_output_tokens", "timeout_seconds"):
            value = model.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                errors.append(f"invalid_model_setting:{key}")
        temperature = model.get("temperature")
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or temperature < 0:
            errors.append("invalid_model_setting:temperature")

    budgets = protocol.get("budgets", {})
    if isinstance(budgets, dict):
        for key, value in budgets.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                errors.append("invalid_resource_budget")
                break
            if value < 0 if key == "max_retries" else value <= 0:
                errors.append("invalid_resource_budget")
                break
        if budgets.get("max_tool_calls", 0) < 2 or budgets.get("max_reasoning_calls", 0) < 2:
            errors.append("budgets_do_not_allow_two_round_paired_execution")
    if (not isinstance(protocol.get("allowed_snapshots"), list)
            or protocol.get("observation_snapshot") not in protocol.get("allowed_snapshots", [])):
        errors.append("invalid_observation_snapshot_permissions")
    if protocol.get("labels_allowed") is not False or protocol.get("future_observations_allowed") is not False:
        errors.append("invalid_execution_permissions")

    cases = protocol.get("cases", [])
    prompt_budget_checks = [_prompt_budget_audit(protocol, case) for case in cases if isinstance(case, dict)]
    errors.extend(f"prompt_budget_exceeded:{row['case_id']}" for row in prompt_budget_checks if not row["fits_estimate"])
    leakage_checks = [
        {"case_id": case["case_id"], **_prompt_leakage_audit(protocol, case)}
        for case in cases if isinstance(case, dict) and isinstance(case.get("case_id"), str)
    ]
    errors.extend(f"prompt_leakage_detected:{row['case_id']}" for row in leakage_checks if not row["passed"])

    pairs: list[dict[str, Any]] = []
    incomplete: list[str] = []
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("case_id"), str):
            continue
        one = _effective_configuration(protocol, case, 1)
        two = _effective_configuration(protocol, case, 2)
        one_complete, one_missing = _capture_complete(one)
        two_complete, two_missing = _capture_complete(two)
        pair_ok, one_hash, two_hash = _paired_config_match(one, two)
        pairs.append({
            "case_id": case["case_id"],
            "paired_conditions_verified": pair_ok and one_complete and two_complete,
            "single_pass_matched_configuration_sha256": one_hash,
            "iterative_matched_configuration_sha256": two_hash,
            "single_pass_capture_complete": one_complete,
            "iterative_capture_complete": two_complete,
            "single_pass_missing_fields": one_missing,
            "iterative_missing_fields": two_missing,
        })
        if not one_complete or not two_complete:
            incomplete.append(case["case_id"])
    if incomplete:
        errors.append("incomplete_effective_configuration")
    paired = all(row["paired_conditions_verified"] for row in pairs)
    quality_cases = [case for case in cases if isinstance(case, dict) and case.get("fixture_type") == "comparative_quality"]
    return {
        "protocol_id": protocol.get("protocol_id"),
        "protocol_sha256": protocol_hash,
        "protocol_file_sha256": hashlib.sha256(Path(protocol_path).read_bytes()).hexdigest()
        if Path(protocol_path).is_file() else None,
        "dry_run_mode": "no_model_inference_no_network",
        "case_definition_count": len(cases),
        "comparative_quality_case_ids": [case["case_id"] for case in quality_cases],
        "controller_contract_case_ids": list(protocol.get("controller_contract_fixture_ids", [])),
        "expected_decisions_evidence_derived": not any(error.startswith("expected_decision_conflicts") for error in errors),
        "case_expectations": [
            {key: case.get(key) for key in ("case_id", "fixture_type", "expected_decision", "relevant_evidence_ids", "expected_basis")}
            for case in cases if isinstance(case, dict)
        ],
        "prompt_leakage_checks": leakage_checks,
        "prompt_budget_checks": prompt_budget_checks,
        "paired_configuration_checks": pairs,
        "all_pairs_verified": paired,
        "configuration_capture_complete": not incomplete,
        "configuration_incomplete_case_ids": incomplete,
        "validation_errors": sorted(set(errors)),
        "missing_or_null_required_fields": missing,
        "dry_run_passed": not errors and paired,
        "live_pilot_ready": not errors and paired,
        "live_readiness_blockers": sorted(set(errors)),
        "readiness": {
            "protocol_schema_valid": not errors,
            "runtime_configuration_valid": isinstance(model, dict) and not missing,
            "fresh_metadata_verified": False,
            "inference_executed": False,
        },
        "model_configuration": {
            key: model.get(key) for key in (
                "expected_model", "expected_digest", "model_format", "quantization", "endpoint",
                "temperature", "sampling_seed", "num_ctx", "num_predict", "timeout_seconds",
                "keep_alive", "ollama_server_version",
            )
        } if isinstance(model, dict) else {},
        "inference_performed": False,
    }


def run_dry_run(protocol_path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    result = validate_protocol(load_protocol(protocol_path), protocol_path)
    result["protocol_sha256"] = hashlib.sha256(Path(protocol_path).read_bytes()).hexdigest()
    return result


def run_acquisition_dry_run(
    protocol_path: Path = PROTOCOL_PATH,
    acquisition_protocol_path: Path = ACQUISITION_PROTOCOL_PATH,
    *,
    baseline_result_path: Path | None = None,
    rubric_path: Path = STAGE_B_RUBRIC_PATH,
) -> dict[str, Any]:
    """Validate an acquisition configuration without requiring past run artifacts."""
    protocol_path = Path(protocol_path)
    parent = load_protocol(protocol_path)
    parent_result = validate_protocol(parent, protocol_path)
    acquisition = load_acquisition_protocol(acquisition_protocol_path)
    rubric_path = Path(rubric_path)
    rubric_text = rubric_path.read_text(encoding="utf-8")
    rubric_hash = hashlib.sha256(rubric_text.encode("utf-8")).hexdigest()
    if "stage-b-request-appropriateness-v1" not in rubric_text:
        raise ValueError("Stage B rubric does not define request appropriateness")
    roles = acquisition.get("case_roles", [])
    expected_ids = {case["case_id"] for case in parent["cases"] if case.get("fixture_type") == "comparative_quality"}
    role_ids = [row.get("case_id") for row in roles]
    if set(role_ids) != expected_ids or len(role_ids) != len(expected_ids) or len(expected_ids) != 6:
        raise ValueError("acquisition protocol must classify each frozen comparative case exactly once")
    target_terms = acquisition["retrieval_evaluation"].get("meaningful_content_terms", {})
    if set(target_terms) != set(acquisition["primary_targets"]):
        raise ValueError("meaningful-content terms must cover exactly the primary targets")
    checks = []
    for case in parent["cases"]:
        if case.get("fixture_type") != "comparative_quality":
            continue
        role = next(row for row in roles if row["case_id"] == case["case_id"])
        audit = _initial_retrieval_audit(parent, case)
        target_keys = set(role.get("useful_target_record_keys", []))
        observed = set(audit["observed_followup_discoverable_record_keys"])
        if target_keys and not target_keys <= observed:
            raise ValueError(f"fixed-query discoverability check failed for {case['case_id']}")
        leakage = _prompt_leakage_audit(
            parent, case, prompt_variant=ACQUISITION_ELICITATION_PROMPT_VERSION,
        )
        budget = _prompt_budget_audit(
            parent, case, prompt_variant=ACQUISITION_ELICITATION_PROMPT_VERSION,
        )
        checks.append({
            "case_id": case["case_id"], "role": role["role"],
            "initial_visible_record_keys": audit["initial_visible_record_keys"],
            "fixed_query_observed_record_keys": audit["observed_followup_discoverable_record_keys"],
            "useful_target_record_keys": sorted(target_keys),
            "useful_targets_discoverable_by_fixed_query": bool(target_keys <= observed) if target_keys else None,
            "treatment_prompt_leakage_passed": leakage["passed"],
            "treatment_prompt_leakage": leakage,
            "treatment_prompt_budget_fits": budget["fits_estimate"],
            "treatment_prompt_package_sha256": ACQUISITION_ELICITATION_PROMPT_SHA256,
            "meaningful_content_terms": {key: target_terms[key] for key in sorted(target_keys) if key in target_terms},
        })
    baseline = acquisition.get("design", {}).get("historical_baseline_reproduction", {})
    baseline_hash: str | None = None
    if baseline_result_path is not None:
        baseline_path = Path(baseline_result_path)
        baseline_bytes = baseline_path.read_bytes()
        baseline_hash = hashlib.sha256(baseline_bytes).hexdigest()
        expected_hash = baseline.get("raw_result_sha256")
        if expected_hash and baseline_hash != expected_hash:
            raise ValueError("historical baseline reference hash mismatch")
        baseline_result = json.loads(baseline_bytes)
        baseline_case = next(
            (row for row in baseline_result.get("cases", []) if row.get("case_id") == baseline.get("case_id")),
            None,
        )
        if not isinstance(baseline_case, dict) or not isinstance(baseline_case.get(baseline.get("arm")), dict):
            raise ValueError("historical baseline reference arm is missing")
    errors = []
    if not parent_result.get("dry_run_passed"):
        errors.append("parent_v5_dry_run_failed")
    errors.extend(f"treatment_prompt_leakage_failed:{row['case_id']}" for row in checks if not row["treatment_prompt_leakage_passed"])
    errors.extend(f"treatment_prompt_budget_failed:{row['case_id']}" for row in checks if not row["treatment_prompt_budget_fits"])
    return {
        "dry_run_mode": "offline_no_model_inference_no_network",
        "dry_run_passed": not errors, "validation_errors": errors,
        "inference_performed": False,
        "parent_protocol_sha256": parent_result["protocol_sha256"],
        "acquisition_protocol_sha256": hashlib.sha256(
            Path(acquisition_protocol_path).read_bytes()
        ).hexdigest(),
        "prompt_version": ACQUISITION_ELICITATION_PROMPT_VERSION,
        "prompt_template_sha256": ACQUISITION_ELICITATION_PROMPT_SHA256,
        "stage_b_rubric_path": str(rubric_path),
        "stage_b_rubric_version": "stage-b-request-appropriateness-v1",
        "stage_b_rubric_sha256": rubric_hash,
        "case_count": len(checks), "case_checks": checks,
        "historical_baseline_reference_hash_verified": (
            baseline_hash == baseline.get("raw_result_sha256") if baseline_hash is not None else None
        ),
        "historical_baseline_reference_available": baseline_hash is not None,
        "historical_baseline_reproduction_executed": False,
        "maximum_generation_requests_in_future_execution": 14,
    }


def _claim_metrics(case: dict[str, Any], state: AgentState, visible_ids: set[str]) -> list[dict[str, Any]]:
    relevant = set(case["relevant_evidence_ids"])
    contradicted = {_canonical_id(case, key) for key in case["facts_by_record"]
                    if set(case["facts_by_record"][key]) & set(case["contradicting_facts"])}
    rows = []
    report = state.decision_report
    round_rows = list(state.investigation_summary.get("rounds", ()))
    for claim in report.claims if report else ():
        cited = {_canonical_id_from_reference(ref) for ref in claim.references}
        rows.append({
            "text": claim.text,
            "canonical_evidence_ids": sorted(cited),
            "all_citations_model_visible": cited <= visible_ids,
            "relevant_citation_ids": sorted(cited & relevant),
            "irrelevant_citation_ids": sorted(cited - relevant),
            "contradictory_citation_ids": sorted(cited & contradicted),
            "first_visible_round_by_evidence_id": {
                canonical_id: next((round_row.get("round") for round_row in round_rows
                                    if canonical_id in round_row.get("model_visible_evidence_ids", ())), None)
                for canonical_id in sorted(cited)
            },
            "semantic_support_status": "requires_blinded_human_review",
        })
    return rows


def _canonical_id_from_reference(reference: EvidenceReference) -> str:
    return f"{reference.source}:{reference.record_key}:{reference.field}:snapshot:{reference.snapshot}"


def _usage_metrics(summary: Any) -> tuple[int | None, int | None]:
    """Keep absent usage accounting unknown instead of substituting zero."""
    reported = summary.get("reported_reasoning_tokens") if isinstance(summary, dict) else None
    unknown = summary.get("unknown_reasoning_usage_count") if isinstance(summary, dict) else None
    reported = reported if isinstance(reported, int) and not isinstance(reported, bool) and reported >= 0 else None
    unknown = unknown if isinstance(unknown, int) and not isinstance(unknown, bool) and unknown >= 0 else None
    return reported, unknown


def _reported_token_delta(single: dict[str, Any], iterative: dict[str, Any]) -> int | None:
    if single.get("unknown_token_usage_count") != 0 or iterative.get("unknown_token_usage_count") != 0:
        return None
    one, two = single.get("reported_reasoning_tokens"), iterative.get("reported_reasoning_tokens")
    return two - one if isinstance(one, int) and isinstance(two, int) else None


def _full_case_correct(case: dict[str, Any], decision: str | None) -> bool:
    """Correctness depends on the frozen complete case, never retrieval success."""
    if decision == case["expected_decision"]:
        return True
    return case["case_id"] == "contradictory_authorization" and decision == "ESCALATE"


def _visible_evidence_justified(case: dict[str, Any], decision: str | None, visible_ids: set[str]) -> bool:
    """Whether the terminal action is defensible from facts visible at termination."""
    if decision is None or decision == "ACQUIRE_INFORMATION":
        return False
    visible_keys = {key for key in case["facts_by_record"]
                    if _canonical_id(case, key) in visible_ids}
    facts = {fact for key in visible_keys for fact in case["facts_by_record"][key]}
    contradictions_visible = bool(set(case["contradicting_facts"]) & facts)
    act_support_visible = set(case["required_facts_for_act"]) <= facts
    if decision == "ACT":
        return act_support_visible and not contradictions_visible
    if decision == "ESCALATE":
        return case["case_id"] == "contradictory_authorization" and contradictions_visible
    if decision == "DEFER":
        return contradictions_visible or not act_support_visible
    return False


def _correctness_justification_class(correct: bool | None, justified: bool | None) -> str:
    if correct is None or justified is None:
        return "unscored"
    return {
        (True, True): "correct_and_justified",
        (True, False): "correct_but_unjustified",
        (False, True): "incorrect_but_justified",
        (False, False): "incorrect_and_unjustified",
    }[(correct, justified)]


def _score_arm_outcome(case: dict[str, Any], reason: str | None, decision: str | None,
                       visible_ids: set[str]) -> tuple[bool | None, bool | None]:
    if reason in {"reasoning_failure", "invalid_model_report", "generation_limit_truncated", "prompt_budget_rejected"} or decision == "ACQUIRE_INFORMATION":
        return None, None
    return _full_case_correct(case, decision), _visible_evidence_justified(case, decision, visible_ids)


def _paired_decision_change(single_correct: bool | None, iterative_correct: bool | None) -> str:
    if single_correct is None or iterative_correct is None:
        return "unscored"
    if not single_correct and iterative_correct:
        return "improved"
    if single_correct and not iterative_correct:
        return "worsened"
    return "unchanged"


def _arm_failure_summary(arms: list[dict[str, Any]]) -> dict[str, int | None]:
    """Report arm denominators and independent failure counters; counters need not sum to unscored."""
    reasons = [arm.get("termination_reason") for arm in arms]
    scored = sum(arm.get("full_case_correctness") is not None and arm.get("visible_evidence_justification") is not None for arm in arms)
    return {"total_evaluated_cases": len(arms), "scored_decisions": scored,
            "unscored_decisions": len(arms) - scored,
            "provider_failures": sum(arm.get("provider_failure", False) for arm in arms),
            "invalid_model_reports": sum(reason == "invalid_model_report" for reason in reasons),
            "generation_limit_truncated": sum(reason == "generation_limit_truncated" for reason in reasons),
            "prompt_budget_rejections": sum(reason == "prompt_budget_rejected" for reason in reasons),
            "repeated_query_rejections": sum(reason == "repeated_query_rejected" for reason in reasons),
            "acquisition_round_terminations": sum(arm.get("termination_class") == "acquisition_round_limit" for arm in arms),
            "resource_budget_terminations": sum(arm.get("termination_class") == "tool_or_resource_budget_exhausted" for arm in arms),
            "unknown_token_usage": sum(arm["unknown_token_usage_count"] for arm in arms) if all(isinstance(arm.get("unknown_token_usage_count"), int) for arm in arms) else None,
            "unknown_token_usage_cases": sum(arm.get("unknown_token_usage_count") is None or arm.get("unknown_token_usage_count", 0) > 0 for arm in arms)}


def _termination_class(reason: str | None) -> str:
    """Classify known controller reasons explicitly; unknowns remain controller termination."""
    if reason in {"decision_act", "decision_defer", "decision_escalate"}:
        return "model_terminal_decision"
    if reason == "retrieval_limit_reached":
        return "acquisition_round_limit"
    if reason == "reasoning_call_limit_reached":
        return "reasoning_call_limit"
    if reason == "reasoning_failure":
        return "provider_failure"
    if reason == "invalid_model_report":
        return "invalid_model_output_failure"
    if reason == "generation_limit_truncated":
        return "invalid_model_output_failure"
    if reason == "prompt_budget_rejected":
        return "pre_inference_configuration_or_prompt_budget_failure"
    if reason == "repeated_query_rejected":
        return "repeated_query_rejection"
    if reason in {
        "resource_budget_exhausted", "acquisition_phase_budget_exhausted",
        "reporting_phase_budget_exhausted", "time_budget_exhausted",
        "iteration_budget_exhausted", "reported_usage_exceeded_budget",
        "reasoning_time_budget_exhausted", "reasoning_token_budget_exhausted",
        "reasoning_token_budget_exceeded",
    }:
        return "tool_or_resource_budget_exhausted"
    return "other_controller_termination"


class _TimedProvider:
    """Measure real provider call latency without adding nondeterminism to traces."""
    def __init__(self, provider: OllamaProvider):
        self.provider = provider
        self.num_ctx = provider.num_ctx
        self.latencies: list[float] = []
        self.load_durations_seconds: list[float | None] = []
        self.inference_durations_seconds: list[float | None] = []
        self.total_durations_seconds: list[float | None] = []

    @staticmethod
    def _reported_seconds(value: object) -> float | None:
        if value in (None, "") or isinstance(value, bool) or not isinstance(value, (int, str)):
            return None
        try:
            nanoseconds = int(value)
        except ValueError:
            return None
        return nanoseconds / 1_000_000_000 if nanoseconds is not None and nanoseconds >= 0 else None

    def generate(self, request):
        started = time.perf_counter()
        try:
            response = self.provider.generate(request)
            metadata = response.metadata
            prompt = self._reported_seconds(metadata.get("prompt_eval_duration_ns"))
            generation = self._reported_seconds(metadata.get("eval_duration_ns"))
            self.load_durations_seconds.append(self._reported_seconds(metadata.get("load_duration_ns")))
            self.inference_durations_seconds.append(prompt + generation if prompt is not None and generation is not None else None)
            self.total_durations_seconds.append(self._reported_seconds(metadata.get("total_duration_ns")))
            return response
        except Exception:
            self.load_durations_seconds.append(None)
            self.inference_durations_seconds.append(None)
            self.total_durations_seconds.append(None)
            raise
        finally:
            self.latencies.append(time.perf_counter() - started)


def _run_live_arm(
    protocol: dict[str, Any], case: dict[str, Any], rounds: int, seed_digest: str,
    *, prompt_variant: str = REASONING_PROMPT_VERSION,
) -> dict[str, Any]:
    refs = tuple(EvidenceReference(case["source"], item["record_key"], "summary", protocol["dataset_version"], protocol["observation_snapshot"]) for item in case["evidence"])
    records = tuple({"summary": item["text"]} for item in case["evidence"])
    retriever = BM25Retriever(refs, records, dataset_version=protocol["dataset_version"], snapshot=protocol["observation_snapshot"],
                              k1=protocol["retrieval"]["k1"], b=protocol["retrieval"]["b"])
    tool = BM25EvidenceTool(retriever, case_id=case["case_id"], max_top_k=protocol["retrieval"]["max_top_k"],
                            max_context_records=protocol["retrieval"]["tool_context_records"],
                            max_context_bytes=protocol["retrieval"]["tool_context_bytes"],
                            max_query_chars=protocol["retrieval"]["max_query_chars"])
    registry = ToolRegistry()
    registry.register(tool)
    context = ExecutionContext(case["case_id"], protocol["dataset_version"],
                               protocol["observation_snapshot"], tuple(protocol["allowed_snapshots"]),
                               labels_allowed=protocol["labels_allowed"],
                               future_observations_allowed=protocol["future_observations_allowed"])
    budget_values = {k: v for k, v in protocol["budgets"].items() if k != "max_reasoning_calls"}
    state = AgentState(case["question"], context, BudgetLedger(ResourceBudget(**budget_values)))
    model = protocol["model_configuration"]
    provider = OllamaProvider(model["expected_model"], endpoint=model["endpoint"], num_ctx=model["num_ctx"],
                              num_predict=model["num_predict"], temperature=model["temperature"],
                              timeout_seconds=model["timeout_seconds"], keep_alive=model["keep_alive"],
                              allowed_models=frozenset({model["expected_model"]}), expected_digest=seed_digest,
                              seed=model.get("sampling_seed"), model_format=model.get("model_format"),
                              quantization=model.get("quantization"))
    timed_provider = _TimedProvider(provider)
    validator = EvidenceValidator()
    policy = ConservativePolicy()
    reasoner = EvidenceGroundedReasoner(timed_provider, validator, model["reasoner_max_output_tokens"],
                                        prompt_variant=prompt_variant)
    strategy = BM25InvestigationStrategy(tool.contract.name, context.case_id, case["initial_query"], reasoner,
                                         top_k=protocol["retrieval"]["top_k"], max_acquisition_rounds=rounds,
                                         max_reasoning_calls=protocol["budgets"]["max_reasoning_calls"],
                                         max_query_chars=protocol["retrieval"]["max_query_chars"],
                                         max_context_records=min(protocol["retrieval"]["reasoning_context_records"], case["max_context_records"]),
                                         max_context_bytes=protocol["retrieval"]["reasoning_context_bytes"], policy=policy)
    # Capture the objects that will be used by the controller and reject drift
    # before the controller can reach the model provider.
    config = _capture_running_configuration(retriever=retriever, strategy=strategy, tool=tool,
                                            state=state, provider=provider, reasoner=reasoner)
    _assert_effective_configuration(config, model, prompt_variant=prompt_variant)
    started = time.perf_counter()
    trace = ExecutionController(registry).run(state, strategy)
    wall = time.perf_counter() - started
    config = _capture_running_configuration(retriever=retriever, strategy=strategy, tool=tool,
                                            state=state, provider=provider, reasoner=reasoner)
    # Retain the post-run check as defense in depth against mid-run mutation.
    _assert_effective_configuration(config, model, prompt_variant=prompt_variant)
    summary = state.investigation_summary
    reported_tokens, unknown_usage_count = _usage_metrics(summary)
    visible_record = summary.get("model_visible_evidence", {})
    visible_ids = set(visible_record.get("canonical_ids", ())) if isinstance(visible_record, dict) else set()
    claims = _claim_metrics(case, state, visible_ids)
    config_text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    proposed = summary.get("proposed_decision") or summary.get("invalid_model_proposal")
    final_decision = state.decision.value if state.decision else None
    provider_failed = summary.get("termination_reason") == "reasoning_failure"
    termination_reason = summary.get("termination_reason") or state.decision_reason
    full_case_correct, visible_justified = _score_arm_outcome(case, termination_reason, final_decision, visible_ids)
    relevant = set(case["relevant_evidence_ids"])
    rounds_data = list(summary.get("rounds", ()))
    return {
        "case_id": case["case_id"], "max_acquisition_rounds": rounds,
        "prompt_version": config["reasoner"]["prompt_version"],
        "prompt_sha256": config["reasoner"]["prompt_sha256"],
        "effective_configuration": config,
        "effective_configuration_json": config_text,
        "effective_configuration_sha256": hashlib.sha256(config_text.encode()).hexdigest(),
        "configuration_capture_complete": _capture_complete(config)[0],
        "configuration_missing_fields": list(_capture_complete(config)[1]),
        "decision": final_decision,
        "proposed_decision": proposed,
        "proposed_decision_correct": None if termination_reason in {"reasoning_failure", "invalid_model_report", "generation_limit_truncated", "prompt_budget_rejected"} or proposed == "ACQUIRE_INFORMATION" else _full_case_correct(case, proposed),
        "controller_final_decision": final_decision,
        "expected_decision": case["expected_decision"],
        "decision_correct": full_case_correct,
        "full_case_correctness": full_case_correct,
        "visible_evidence_justification": visible_justified,
        "correctness_justification_class": _correctness_justification_class(full_case_correct, visible_justified),
        "provider_failure": provider_failed,
        "provider_http_calls": len(timed_provider.latencies),
        "invalid_model_output_failure": termination_reason in {"invalid_model_report", "generation_limit_truncated"},
        "generation_limit_truncated": termination_reason == "generation_limit_truncated",
        "prompt_budget_rejection": termination_reason == "prompt_budget_rejected",
        "repeated_query_rejection": termination_reason == "repeated_query_rejected",
        "termination_reason": termination_reason,
        "raw_model_output": summary.get("raw_model_output"),
        "termination_class": _termination_class(termination_reason),
        "retrieval_rounds_attempted": sum(bool(r.get("attempted")) for r in rounds_data),
        "retrieval_rounds_completed": sum(bool(r.get("completed")) for r in rounds_data),
        "tool_calls": sum(event.event == "tool_call" for event in trace.events),
        "reasoning_calls": summary.get("reasoning_invocation_count", 0),
        "unique_retrieved_evidence": summary.get("retrieved_evidence", {}).get("unique_count"),
        "unique_acquired_evidence": summary.get("acquired_evidence", {}).get("unique_count"),
        "unique_model_visible_evidence": summary.get("model_visible_evidence", {}).get("unique_count"),
        "model_visible_evidence_ids": sorted(visible_ids),
        "relevant_evidence_coverage": len(visible_ids & relevant) / len(relevant) if relevant else None,
        "per_round_new_visible_evidence": [list(r.get("per_round_new_visible_evidence_ids", ())) for r in rounds_data],
        "rounds": rounds_data,
        "claims": claims,
        "unsupported_claim_count": None,
        "contradicted_claim_count": None,
        "claim_content_scoring": "blinded_human_review_required",
        "reported_reasoning_tokens": reported_tokens,
        "unknown_token_usage_count": unknown_usage_count,
        "reasoning_latency_seconds": timed_provider.latencies,
        "provider_load_duration_seconds": timed_provider.load_durations_seconds,
        "provider_inference_duration_seconds": timed_provider.inference_durations_seconds,
        "provider_total_duration_seconds": timed_provider.total_durations_seconds,
        "end_to_end_wall_clock_seconds": wall,
        "timing_interpretation": "local end-to-end elapsed time including Ollama load/inference, retrieval, and controller overhead",
    }


def run_paired_local_model(
    protocol_path: Path = PROTOCOL_PATH, *, expected_digest: str | None = None,
    historical_replay: bool = False,
) -> dict[str, Any]:
    """Run a configured paired experiment; optionally verify historical identity."""
    protocol_path = Path(protocol_path)
    caller_protocol = load_protocol(protocol_path)
    if historical_replay:
        caller_integrity, caller_integrity_reason, _ = _protocol_integrity(
            caller_protocol, protocol_path, require_derived_fields=True,
        )
        if not caller_integrity:
            raise RuntimeError(f"historical protocol verification failed: {caller_integrity_reason}")
    validation = validate_protocol(caller_protocol, protocol_path)
    if not validation["dry_run_passed"]:
        raise RuntimeError("protocol validation failed; live execution is blocked")
    # Detach execution data from every reference held by the loader/caller, then
    # independently validate the copy before using any fields from it.
    protocol = copy.deepcopy(caller_protocol)
    validation = validate_protocol(protocol, protocol_path)
    if not validation["dry_run_passed"]:
        raise RuntimeError("protocol validation failed while creating the execution snapshot")
    execution_protocol_sha256 = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    model = protocol["model_configuration"]
    validation = validate_protocol(protocol, protocol_path)
    if not validation["dry_run_passed"]:
        raise RuntimeError("protocol validation failed before metadata preflight")
    provider = OllamaProvider(model["expected_model"], endpoint=model["endpoint"], num_ctx=model["num_ctx"],
                              num_predict=model["num_predict"], temperature=model["temperature"],
                              timeout_seconds=model["timeout_seconds"], keep_alive=model["keep_alive"],
                              allowed_models=frozenset({model["expected_model"]}), expected_digest=expected_digest,
                              seed=model.get("sampling_seed"), model_format=model.get("model_format"),
                              quantization=model.get("quantization"))
    configured_digest = expected_digest if expected_digest is not None else model.get("expected_digest")
    metadata = provider.verify_model_metadata(configured_digest)
    model["ollama_server_version"] = {"version": metadata["ollama_server_version"], "status": "available"}
    model["model_metadata_status"] = "verified"
    actual_digest = metadata.get("digest")
    if expected_digest is None:
        if not isinstance(actual_digest, str):
            raise RuntimeError("Ollama model metadata did not return a model digest")
        expected_digest = actual_digest
    model["expected_digest"] = expected_digest
    # Recheck after metadata requests and before every inference arm, protecting
    # against mutation between initial validation and execution.
    validation = validate_protocol(protocol, protocol_path)
    if not validation["dry_run_passed"]:
        raise RuntimeError("protocol validation failed before execution")
    quality_cases = [case for case in protocol["cases"] if case["fixture_type"] == "comparative_quality"]
    randomizer = random.Random(20261109)
    schedule = [(case, rounds) for case in quality_cases for rounds in (1, 2)]
    randomizer.shuffle(schedule)
    arms: dict[tuple[str, int], dict[str, Any]] = {}
    order = []
    for case, rounds in schedule:
        validation = validate_protocol(protocol, protocol_path)
        if not validation["dry_run_passed"]:
            raise RuntimeError("protocol validation failed before execution")
        arms[(case["case_id"], rounds)] = _run_live_arm(protocol, case, rounds, expected_digest)
        order.append({"case_id": case["case_id"], "max_acquisition_rounds": rounds})
    pairs = []
    for case in quality_cases:
        single = arms[(case["case_id"], 1)]
        iterative = arms[(case["case_id"], 2)]
        config_verification = _verify_pair_configurations(single["effective_configuration"], iterative["effective_configuration"])
        single_correct, iterative_correct = single["full_case_correctness"], iterative["full_case_correctness"]
        decision_change = _paired_decision_change(single_correct, iterative_correct)
        single_justified, iterative_justified = single["visible_evidence_justification"], iterative["visible_evidence_justification"]
        justification_change = ("unscored" if single_justified is None or iterative_justified is None else
                                "improved" if not single_justified and iterative_justified else
                                "worsened" if single_justified and not iterative_justified else "unchanged")
        pairs.append({"case_id": case["case_id"], "fixture_type": case["fixture_type"],
                      "expected_decision": case["expected_decision"],
                      "single_pass": single, "iterative": iterative,
                      "configuration_verification": {**config_verification,
                          "single_pass_configuration": single["effective_configuration"],
                          "iterative_configuration": iterative["effective_configuration"]},
                      "comparison": {
                          "decision_correctness_change": decision_change,
                          "visible_evidence_justification_change": justification_change,
                          "relevant_evidence_coverage_delta": iterative["relevant_evidence_coverage"] - single["relevant_evidence_coverage"] if single["relevant_evidence_coverage"] is not None and iterative["relevant_evidence_coverage"] is not None else None,
                          "tool_call_delta": iterative["tool_calls"] - single["tool_calls"],
                          "reasoning_call_delta": iterative["reasoning_calls"] - single["reasoning_calls"],
                          "reported_token_delta": _reported_token_delta(single, iterative),
                          "unknown_token_usage_delta": iterative["unknown_token_usage_count"] - single["unknown_token_usage_count"] if iterative["unknown_token_usage_count"] is not None and single["unknown_token_usage_count"] is not None else None,
                          "end_to_end_latency_delta_seconds": iterative["end_to_end_wall_clock_seconds"] - single["end_to_end_wall_clock_seconds"],
                      }})
    changes = [pair["comparison"]["decision_correctness_change"] for pair in pairs]
    arm_outcomes = [arm for pair in pairs for arm in (pair["single_pass"], pair["iterative"])]
    justification_classes = [arm["correctness_justification_class"] for arm in arm_outcomes]
    per_arm = {"single_pass": _arm_failure_summary([pair["single_pass"] for pair in pairs]),
               "iterative": _arm_failure_summary([pair["iterative"] for pair in pairs])}
    def total_delta(field: str) -> int | None:
        values = [pair["comparison"][field] for pair in pairs]
        return sum(values) if values and all(value is not None for value in values) else None
    readiness = {
        "protocol_integrity_verified": True if historical_replay else None,
        "protocol_integrity_status": "verified" if historical_replay else "not_requested",
        "recorded_metadata_verified": True,
        "runtime_configuration_verified": True,
        "fresh_metadata_verified": True,
        "technical_preflight_complete": True,
        "inference_executed": True,
    }
    return {"protocol_id": protocol["protocol_id"], "protocol_sha256": execution_protocol_sha256,
            "readiness": readiness, "live_pilot_ready": True,
            "model": {"id": model["expected_model"], "digest": expected_digest,
                      "model_format": model.get("model_format"), "quantization": model.get("quantization"),
                      "runtime_settings": {key: model.get(key) for key in ("temperature", "sampling_seed", "num_ctx", "num_predict", "timeout_seconds", "keep_alive", "thinking", "native_tools")},
                      "ollama_server_version": model.get("ollama_server_version")},
            "order_seed": 20261109, "execution_order": order, "cases": pairs,
            "aggregate": {"case_count": len(pairs), "per_arm_failure_and_missingness": per_arm,
                          "decision_correctness_improved": changes.count("improved"),
                          "decision_correctness_worsened": changes.count("worsened"),
                          "decision_correctness_unchanged": changes.count("unchanged"),
                          "decision_correctness_unscored": changes.count("unscored"),
                          "correct_and_justified": justification_classes.count("correct_and_justified"),
                          "correct_but_unjustified": justification_classes.count("correct_but_unjustified"),
                          "incorrect_but_justified": justification_classes.count("incorrect_but_justified"),
                          "incorrect_and_unjustified": justification_classes.count("incorrect_and_unjustified"),
                          "tool_call_delta_total": sum(pair["comparison"]["tool_call_delta"] for pair in pairs),
                          "reasoning_call_delta_total": sum(pair["comparison"]["reasoning_call_delta"] for pair in pairs),
                          "reported_token_delta_total": total_delta("reported_token_delta"),
                          "unknown_token_usage_delta_total": total_delta("unknown_token_usage_delta")},
            "execution_type": "local_ollama_live"}


_REQUEST_STOPWORDS = {
    "a", "about", "after", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "the", "this", "to", "with", "what", "which", "that",
}


def _meaningful_overlap(query: str, approved_terms: list[str]) -> list[str]:
    words = set(tokenize(query)) - _REQUEST_STOPWORDS
    terms = {word for term in approved_terms for word in tokenize(term)} - _REQUEST_STOPWORDS
    return sorted(words & terms)


_GENERIC_REQUEST_TOKENS = set(tokenize(
    "record records type time period needed resolve open question authorization status history detail details "
    "information evidence data more additional relevant request"
))


def _is_generic_request(query: str) -> bool:
    content = set(tokenize(query)) - _REQUEST_STOPWORDS
    return not content or not (content - _GENERIC_REQUEST_TOKENS)


def _meaningful_target_overlap(
    query: str, approved_terms: list[str], target_content: str,
    stop_words: set[str] | None = None,
) -> list[str]:
    excluded = _REQUEST_STOPWORDS if stop_words is None else stop_words
    query_tokens = set(tokenize(query)) - excluded
    approved_tokens = {token for term in approved_terms for token in tokenize(term)} - excluded
    target_tokens = set(tokenize(target_content)) - excluded
    return sorted(query_tokens & approved_tokens & target_tokens)


def _target_overlap_assessment(
    query: str,
    target_content: str,
    target_key: str,
    term_specs: dict[str, Any],
    stop_words: set[str],
) -> dict[str, Any]:
    """Separate literal overlap from evaluator-approved meaningful terms.

    A missing term specification is unknown, not a negative overlap result.
    Use an explicit JSON null to mark a target as not applicable to this metric.
    """
    query_tokens = set(tokenize(query))
    target_tokens = set(tokenize(target_content))
    shared_tokens = query_tokens & target_tokens
    raw_overlap = sorted(shared_tokens)
    content_overlap = sorted(shared_tokens - stop_words)
    function_word_only = bool(shared_tokens) and not content_overlap

    if target_key not in term_specs:
        specification_status = "missing"
        preregistered_overlap = None
    elif term_specs[target_key] is None:
        specification_status = "not_applicable"
        preregistered_overlap = None
    elif isinstance(term_specs[target_key], list) and term_specs[target_key] and all(
        isinstance(term, str) for term in term_specs[target_key]
    ):
        specification_status = "specified"
        preregistered_overlap = _meaningful_target_overlap(
            query, term_specs[target_key], target_content, stop_words,
        )
    else:
        specification_status = "invalid"
        preregistered_overlap = None

    return {
        "raw_lexical_overlap": raw_overlap,
        "content_lexical_overlap": content_overlap,
        "preregistered_meaningful_term_overlap": preregistered_overlap,
        "meaningful_term_spec_status": specification_status,
        "actual_function_word_only_overlap": function_word_only,
    }


def _acquisition_stage_metrics(arm: dict[str, Any], case: dict[str, Any], role: str,
                               acquisition: dict[str, Any]) -> dict[str, Any]:
    rounds = arm.get("rounds", [])
    first = rounds[0] if rounds and isinstance(rounds[0], dict) else {}
    second = rounds[1] if len(rounds) > 1 and isinstance(rounds[1], dict) else {}
    requested = first.get("requested_evidence")
    request_text = requested[0] if isinstance(requested, list) and len(requested) == 1 and isinstance(requested[0], str) else ""
    query_value: object = second.get("query")
    followup_text = query_value if isinstance(query_value, str) else ""
    request_terms = acquisition["retrieval_evaluation"].get("request_specificity_terms", {}).get(case["case_id"], [])
    request_overlap = _meaningful_overlap(request_text, request_terms)
    example = acquisition["prompt"].get("forbidden_copy_example", "")
    copied_example = bool(request_text) and tokenize(request_text) == tokenize(example)
    valid_request = (
        first.get("model_proposal") == "ACQUIRE_INFORMATION"
        and isinstance(requested, list) and len(requested) == 1
        and bool(request_text.strip()) and request_text == followup_text
        and first.get("reasoning_status") == "completed"
    )
    request_candidate = (valid_request and bool(request_overlap) and not copied_example
                         and not _is_generic_request(request_text) and role in {"seek_more", "optional"})
    termination = arm.get("termination_reason")
    forced = termination if termination in {
        "retrieval_limit_reached", "malformed_follow_up_query", "repeated_query_rejected",
    } else None
    role_row = next(row for row in acquisition["case_roles"] if row["case_id"] == case["case_id"])
    target_record_keys = role_row.get("useful_target_record_keys", [])
    retrieved_ids = second.get("retrieved_canonical_ids", [])
    visible_ids = second.get("model_visible_evidence_ids", [])
    retrieved_targets = [key for key in target_record_keys if any(f":{key}:" in value for value in retrieved_ids)]
    visible_targets = [key for key in target_record_keys if any(f":{key}:" in value for value in visible_ids)]
    target_terms = acquisition["retrieval_evaluation"].get("meaningful_content_terms", {})
    stop_words = set(acquisition["retrieval_evaluation"].get("function_words_excluded_from_content_overlap", []))
    evidence_by_key = {row["record_key"]: row["text"] for row in case.get("evidence", [])}
    overlap_by_target = {
        key: _target_overlap_assessment(
            followup_text, evidence_by_key.get(key, ""), key, target_terms, stop_words,
        )
        for key in target_record_keys
    }
    raw_overlap = sorted({
        token for row in overlap_by_target.values()
        for token in row["raw_lexical_overlap"]
    })
    content_lexical_overlap = sorted({
        token for row in overlap_by_target.values()
        for token in row["content_lexical_overlap"]
    })
    specifications = [row["meaningful_term_spec_status"] for row in overlap_by_target.values()]
    if not specifications:
        specification_status = "not_applicable"
        content_overlap = None
    elif all(status == "specified" for status in specifications):
        specification_status = "specified"
        content_overlap = sorted({
            token for row in overlap_by_target.values()
            for token in row["preregistered_meaningful_term_overlap"]
        })
    elif any(status == "missing" for status in specifications):
        specification_status = "missing" if all(status == "missing" for status in specifications) else "partial"
        content_overlap = None
    elif all(status == "not_applicable" for status in specifications):
        specification_status = "not_applicable"
        content_overlap = None
    elif all(status == "invalid" for status in specifications):
        specification_status = "invalid"
        content_overlap = None
    else:
        specification_status = "partial"
        content_overlap = None

    retrieved_overlap_rows = [overlap_by_target[key] for key in retrieved_targets]
    if not retrieved_targets:
        retrieved_target_with_meaningful_overlap: bool | None = False
    elif any(
        row["meaningful_term_spec_status"] == "specified"
        and bool(row["preregistered_meaningful_term_overlap"])
        for row in retrieved_overlap_rows
    ):
        retrieved_target_with_meaningful_overlap = True
    elif any(row["meaningful_term_spec_status"] != "specified" for row in retrieved_overlap_rows):
        retrieved_target_with_meaningful_overlap = None
    else:
        retrieved_target_with_meaningful_overlap = False
    actual_function_word_only_overlap = any(
        row["actual_function_word_only_overlap"] for row in retrieved_overlap_rows
    )
    completed_second_call = second.get("reasoning_status") == "completed"
    claims = second.get("claims", []) if completed_second_call else []
    cited_targets = [key for key in target_record_keys if any(
        any(f":{key}:" in canonical for canonical in claim.get("canonical_evidence_ids", []))
        for claim in claims if isinstance(claim, dict))]
    return {
        "metric_schema_version": ACQUISITION_FEASIBILITY_METRIC_SCHEMA_VERSION,
        "valid_acquisition_request": valid_request,
        "request_specificity_content_overlap": request_overlap,
        "copied_example_query": copied_example,
        "specific_nonexample_request_candidate": request_candidate,
        "acquisition_appropriate": None,
        "appropriateness_review_status": "pending_independent_blinded_assessment",
        "controller_forced_outcome": forced,
        "retrieved_target_record_keys": retrieved_targets,
        "retrieval_query_raw_lexical_overlap": raw_overlap,
        "retrieval_query_raw_lexical_overlap_by_target": {
            key: row["raw_lexical_overlap"] for key, row in overlap_by_target.items()
        },
        "retrieval_query_content_lexical_overlap": content_lexical_overlap,
        "retrieval_query_content_lexical_overlap_by_target": {
            key: row["content_lexical_overlap"] for key, row in overlap_by_target.items()
        },
        "retrieval_query_meaningful_term_spec_status": specification_status,
        "retrieval_query_meaningful_term_spec_status_by_target": {
            key: row["meaningful_term_spec_status"] for key, row in overlap_by_target.items()
        },
        "retrieved_target_with_only_function_word_overlap_v2": actual_function_word_only_overlap,
        "retrieval_query_function_word_only_overlap_by_target": {
            key: row["actual_function_word_only_overlap"] for key, row in overlap_by_target.items()
        },
        "retrieved_target_with_meaningful_content_overlap_v2": retrieved_target_with_meaningful_overlap,
        "retrieval_query_meaningful_content_overlap_v2": content_overlap,
        "retrieval_query_meaningful_content_overlap_by_target_v2": {
            key: row["preregistered_meaningful_term_overlap"]
            for key, row in overlap_by_target.items()
        },
        "target_visible_in_second_reasoning_prompt": visible_targets,
        "second_reasoning_status": second.get("reasoning_status", "not_invoked"),
        "second_reasoning_completed": completed_second_call,
        "target_cited_in_final_claim": cited_targets,
        "final_evidence_use_semantic_review_required": bool(cited_targets),
        "restraint_without_request": role == "restraint" and first.get("model_proposal") != "ACQUIRE_INFORMATION",
        "termination_reason": termination,
    }


def _historical_baseline_match(current: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    def claim_signature(arm: dict[str, Any]) -> list[tuple[str, tuple[str, ...]]]:
        return sorted((row.get("text", ""), tuple(sorted(row.get("canonical_evidence_ids", []))))
                      for row in arm.get("claims", []))
    checks = {
        "decision": current.get("decision") == reference.get("decision"),
        "proposed_decision": current.get("proposed_decision") == reference.get("proposed_decision"),
        "claims": claim_signature(current) == claim_signature(reference),
        "model_visible_evidence_ids": sorted(current.get("model_visible_evidence_ids", [])) == sorted(reference.get("model_visible_evidence_ids", [])),
        "effective_configuration_sha256": current.get("effective_configuration_sha256") == reference.get("effective_configuration_sha256"),
        "baseline_prompt_version": current.get("prompt_version") == REASONING_PROMPT_VERSION,
        "baseline_prompt_sha256": current.get("prompt_sha256") == hashlib.sha256(REASONING_SYSTEM_PROMPT.encode()).hexdigest(),
        "reference_prompt_version": reference.get("effective_configuration", {}).get("reasoner", {}).get("prompt_version") == REASONING_PROMPT_VERSION,
        "reference_prompt_sha256": reference.get("effective_configuration", {}).get("reasoner", {}).get("prompt_sha256") == hashlib.sha256(REASONING_SYSTEM_PROMPT.encode()).hexdigest(),
    }
    return {"passed": all(checks.values()), "checks": checks}


def run_acquisition_feasibility(
    *, expected_digest: str | None = None, protocol_path: Path = PROTOCOL_PATH,
    acquisition_protocol_path: Path = ACQUISITION_PROTOCOL_PATH,
    historical_baseline_path: Path | None = None,
) -> dict[str, Any]:
    """Run the configured acquisition experiment, optionally replaying a baseline."""
    protocol_path = Path(protocol_path)
    acquisition_protocol_path = Path(acquisition_protocol_path)
    protocol = copy.deepcopy(load_protocol(protocol_path))
    if not validate_protocol(protocol, protocol_path)["dry_run_passed"]:
        raise RuntimeError("parent protocol validation failed")
    acquisition = copy.deepcopy(load_acquisition_protocol(acquisition_protocol_path))
    offline = run_acquisition_dry_run(
        protocol_path, acquisition_protocol_path,
        baseline_result_path=historical_baseline_path,
    )
    if not offline["dry_run_passed"]:
        raise RuntimeError("acquisition offline preflight failed")
    model = protocol["model_configuration"]
    configured_digest = model.get("expected_digest")
    digest = expected_digest or (configured_digest if isinstance(configured_digest, str) else None)
    metadata_provider = OllamaProvider(
        model["expected_model"], endpoint=model["endpoint"], num_ctx=model["num_ctx"],
        num_predict=model["num_predict"], temperature=model["temperature"],
        timeout_seconds=model["timeout_seconds"], keep_alive=model["keep_alive"],
        allowed_models=frozenset({model["expected_model"]}), expected_digest=digest,
        seed=model.get("sampling_seed"), model_format=model.get("model_format"),
        quantization=model.get("quantization"),
    )
    runtime_metadata = metadata_provider.verify_model_metadata(digest)
    actual_digest = runtime_metadata.get("digest")
    if not isinstance(actual_digest, str):
        raise RuntimeError("Ollama model metadata did not return a model digest")
    digest = digest or actual_digest
    baseline_reproduction: dict[str, Any] = {"passed": None, "skipped": True,
                                             "reason": "no historical baseline supplied"}
    baseline_arm: dict[str, Any] | None = None
    if historical_baseline_path is not None:
        baseline_data = json.loads(Path(historical_baseline_path).read_text(encoding="utf-8"))
        baseline_spec = acquisition["design"]["historical_baseline_reproduction"]
        reference_pair = next(row for row in baseline_data["cases"] if row["case_id"] == baseline_spec["case_id"])
        reference_arm = reference_pair[baseline_spec["arm"]]
        baseline_case = next(case for case in protocol["cases"] if case["case_id"] == baseline_spec["case_id"])
        baseline_arm = _run_live_arm(protocol, baseline_case, 2, digest)
        baseline_reproduction = _historical_baseline_match(baseline_arm, reference_arm)
        if not baseline_reproduction["passed"]:
            return {
                "protocol_id": acquisition["protocol_id"],
                "feasibility_metric_schema_version": ACQUISITION_FEASIBILITY_METRIC_SCHEMA_VERSION,
                "acquisition_protocol_sha256": hashlib.sha256(acquisition_protocol_path.read_bytes()).hexdigest(),
                "parent_protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
                "model": {"id": model["expected_model"], "digest": digest,
                          "ollama_server_version": runtime_metadata["ollama_server_version"]},
                "execution_status": "stopped_no_go", "stop_reason": "historical_baseline_mismatch",
                "inference_performed": True,
                "baseline_reproduction": {**baseline_reproduction, "arm": baseline_arm},
                "case_results": [], "generation_request_count": baseline_arm.get("provider_http_calls", 0),
            }
    roles = {row["case_id"]: row["role"] for row in acquisition["case_roles"]}
    case_results = []
    for case in protocol["cases"]:
        if case.get("fixture_type") != "comparative_quality":
            continue
        if not validate_protocol(protocol, protocol_path)["dry_run_passed"]:
            raise RuntimeError("parent protocol validation failed before treatment execution")
        arm = _run_live_arm(protocol, case, 2, digest,
                            prompt_variant=ACQUISITION_ELICITATION_PROMPT_VERSION)
        stages = _acquisition_stage_metrics(arm, case, roles[case["case_id"]], acquisition)
        case_results.append({"role": roles[case["case_id"]], "result": arm, "feasibility_stages": stages})
    seek_more = [row for row in case_results if row["role"] == "seek_more"]
    positive_ids = set(acquisition["primary_targets"])
    positive_results = [row for row in case_results if row["result"]["case_id"] in {
        "followup_only_support", "positive_signal_with_benign_cause"}]
    positive_chain = any(
        bool(set(row["feasibility_stages"]["retrieved_target_record_keys"]) & positive_ids)
        and row["feasibility_stages"]["retrieved_target_with_meaningful_content_overlap_v2"]
        and bool(row["feasibility_stages"]["target_visible_in_second_reasoning_prompt"])
        and row["feasibility_stages"]["second_reasoning_completed"] for row in positive_results
    )
    gate = {
        "A_integrity_leakage_configuration_and_baseline": offline["dry_run_passed"] and baseline_reproduction.get("passed") is not False,
        "B_three_of_four_seek_more_requests_appropriate": None,
        "B_status": "pending_blinded_assessment",
        "B_specific_request_candidates_of_four": sum(row["feasibility_stages"]["specific_nonexample_request_candidate"] for row in seek_more),
        "C_positive_target_full_acquisition_chain": positive_chain,
        "decision": "no_go" if not positive_chain else "pending_blinded_stage_b_review",
        "passed": False if not positive_chain else None,
    }
    return {
        "protocol_id": acquisition["protocol_id"],
        "feasibility_metric_schema_version": ACQUISITION_FEASIBILITY_METRIC_SCHEMA_VERSION,
        "acquisition_protocol_sha256": hashlib.sha256(acquisition_protocol_path.read_bytes()).hexdigest(),
        "parent_protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "prompt_version": ACQUISITION_ELICITATION_PROMPT_VERSION,
        "prompt_template_sha256": ACQUISITION_ELICITATION_PROMPT_SHA256,
        "model": {"id": model["expected_model"], "digest": digest,
                  "ollama_server_version": runtime_metadata["ollama_server_version"]},
        "execution_status": "completed", "inference_performed": True,
        "baseline_reproduction": ({**baseline_reproduction, "arm": baseline_arm}
                                  if baseline_arm is not None else baseline_reproduction),
        "case_results": case_results, "feasibility_gate": gate,
        "generation_request_count": sum(row["result"].get("provider_http_calls", 0) for row in case_results)
            + (baseline_arm.get("provider_http_calls", 0) if baseline_arm else 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the local LLM protocol without inference")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true", help="validate frozen v5 cases and config; never call Ollama")
    modes.add_argument("--acquisition-dry-run", action="store_true", help="validate acquisition protocol, retrieval audit, prompts and budgets offline")
    parser.add_argument("--output", type=Path, default=ROOT / ".tmp" / "dev008b_dry_run.json")
    args = parser.parse_args()
    result = run_acquisition_dry_run() if args.acquisition_dry_run else run_dry_run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
