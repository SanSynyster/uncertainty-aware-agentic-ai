"""DEV-009E fixed/adaptive synthetic retrieval experiment runner."""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from .contracts import EvidenceReference
from .providers import LocalProviderError, OllamaProvider, ProviderRequest
from .retrieval_bm25 import BM25Retriever, tokenize

NUM_CTX = 4096
OUTPUT_RESERVE = 256
SAFETY_MARGIN = 0.25
TEMPLATE_ALLOWANCE = 64
DATASET_VERSION = "dev009d2a-batch1-v1"

GATE_PROMPT_ID = "dev009i-evidence-sufficiency-gate-v1"
GATE_PROMPT = {
    "system": (
        "You are an evidence-sufficiency assessor in a synthetic research simulation. "
        "Use only the question and visible evidence. Assess whether the required facts "
        "are established by this evidence; missing evidence is not evidence that a fact "
        "is false. Identify any unresolved required fact. If insufficient evidence and a "
        "plausible specific source is indicated, request one focused retrieval query that "
        "could resolve the gap. If evidence is sufficient or no plausible source is "
        "indicated, do not request retrieval. Do not infer hidden facts or evaluator labels. "
        "Return exactly one JSON object matching the schema. Keep the explanation concise."
    ),
    "user_template": (
        "Question:\n{{question}}\n\nInitial query:\n{{initial_query}}\n\n"
        "Common evidence:\n{{initial_evidence}}\n\nRetrieved evidence:\n{{retrieved_evidence}}\n\n"
        "Assess sufficiency, unresolved required fact, whether a plausible source is "
        "available, and one query if warranted. Do not make a terminal ACT/DEFER decision."
    ),
    "schema": {
        "type": "object",
        "properties": {
            "evidence_sufficient": {"type": "boolean"},
            "unresolved_required_fact": {"type": "string", "maxLength": 160},
            "plausible_source": {"type": "boolean"},
            "requested_evidence": {
                "type": "array", "maxItems": 1,
                "items": {"type": "string", "minLength": 1, "maxLength": 512},
            },
            "explanation": {"type": "string", "maxLength": 200},
        },
        "required": ["evidence_sufficient", "unresolved_required_fact", "plausible_source", "requested_evidence", "explanation"],
        "additionalProperties": False,
    },
}


def estimate_prompt_tokens(messages: Sequence[Mapping[str, str]], schema: Mapping[str, Any]) -> int:
    """Conservative estimate; schema is budgeted as prompt text though Ollama uses grammar."""
    serialized = json.dumps(
        {"messages": list(messages), "schema": schema}, ensure_ascii=False,
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    base = math.ceil(len(serialized) / 2)
    return math.ceil(base * (1 + SAFETY_MARGIN)) + TEMPLATE_ALLOWANCE


def _alias(case_id: str, evidence_id: str) -> str:
    canonical = f"synthetic:{evidence_id}:summary:snapshot:1"
    digest = hashlib.sha256(f"{case_id}\0{canonical}".encode()).hexdigest()
    return f"E{digest[:12]}"


def _render(records: Sequence[Mapping[str, Any]], case_id: str) -> str:
    rows = []
    for record in records:
        rows.append("\n".join((
            _alias(case_id, str(record["evidence_id"])),
            f"record_type={json.dumps(record['record_type'], ensure_ascii=False)}",
            f"record_date={json.dumps(record['record_date'], ensure_ascii=False)}",
            f"text={json.dumps(record['text'], ensure_ascii=False)}",
        )))
    return "\n\n".join(rows) if rows else "(none)"


def _render_user(template: str, fields: Mapping[str, str]) -> str:
    for key, value in fields.items():
        template = template.replace("{{" + key + "}}", value)
    if "{{" in template:
        raise ValueError("unfilled prompt template field")
    return template


def _ollama_format_schema(schema: Any) -> Any:
    """Drop unsupported JSON Schema composition keywords for Ollama grammar.

    Ollama's grammar conversion mishandles ``oneOf`` branches in this schema.
    The branch is omitted from generation; the unchanged full schema remains
    the local validity contract.
    """
    if isinstance(schema, Mapping):
        return {
            key: _ollama_format_schema(value)
            for key, value in schema.items() if key != "oneOf"
        }
    if isinstance(schema, list):
        return [_ollama_format_schema(value) for value in schema]
    return schema


def _make_retriever(case: Mapping[str, Any]) -> tuple[BM25Retriever, set[str]]:
    records = list(case["corpus"])
    refs = [EvidenceReference("synthetic", row["evidence_id"], "summary", DATASET_VERSION, 1) for row in records]
    common = {row["evidence_id"] for row in case["common_evidence"]}
    return BM25Retriever(refs, [{"record_type": r["record_type"], "record_date": r["record_date"], "text": r["text"]} for r in records], dataset_version=DATASET_VERSION, snapshot=1), common


def run_arm(case: Mapping[str, Any], initial_query: str, arm: str, config: Mapping[str, Any], provider: OllamaProvider) -> dict[str, Any]:
    if arm not in {"fixed", "adaptive", "sufficiency_gate"}:
        raise ValueError("arm must be fixed, adaptive, or sufficiency_gate")
    started = time.monotonic()
    retriever, common_ids = _make_retriever(case)
    by_id = {row["evidence_id"]: row for row in case["corpus"]}
    seen = set(common_ids)
    trace: dict[str, Any] = {
        "case_id": case["case_id"], "arm": arm, "retrieval_calls": [], "model_calls": [],
        "model_decision": None, "controller_decision": None, "decision_origin": None,
        "decision_valid": False, "errors": [], "started_monotonic": started,
    }
    trace["arm_order_seed"] = 20261113
    trace["sampling_seed"] = 20261112

    def retrieve(query: str, k: int, call: str) -> list[Mapping[str, Any]]:
        retrieval_started = time.monotonic()
        try:
            response = retriever.search(query, top_k=16)
        except Exception as exc:  # noqa: BLE001 - operational failures are not evidence absence
            trace["retrieval_calls"].append({"call": call, "query": query, "requested_top_k": k,
                "returned_ids": [], "returned_count": 0, "outcome": "operational_failure",
                "error": type(exc).__name__, "latency_seconds": time.monotonic() - retrieval_started})
            trace["errors"].append(f"retrieval_failure:{type(exc).__name__}")
            return []
        ranked = [r for r in response.results if r.reference.record_key not in seen][:k]
        rows = [by_id[r.reference.record_key] for r in ranked]
        seen.update(r["evidence_id"] for r in rows)
        trace["retrieval_calls"].append({"call": call, "query": query, "requested_top_k": k,
            "returned_ids": [r["evidence_id"] for r in rows], "returned_count": len(rows),
            "outcome": response.outcome_code, "latency_seconds": time.monotonic() - retrieval_started})
        return rows

    def call(prompt_id: str, fields: Mapping[str, str], visible: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
        prompt = GATE_PROMPT if prompt_id == GATE_PROMPT_ID else config["prompts"][prompt_id]
        user = _render_user(prompt["user_template"], fields)
        messages = [{"role": "system", "content": prompt["system"]}, {"role": "user", "content": user}]
        estimate = estimate_prompt_tokens(messages, prompt["schema"])
        call_row: dict[str, Any] = {"prompt_id": prompt_id, "estimated_prompt_tokens": estimate,
                                   "reserved_output_tokens": OUTPUT_RESERVE, "observed_prompt_tokens": None,
                                   "output_tokens": None, "valid": False, "latency_seconds": None}
        trace["model_calls"].append(call_row)
        if estimate + OUTPUT_RESERVE > NUM_CTX:
            call_row["error"] = "conservative_context_budget_exceeded"
            trace["errors"].append(call_row["error"])
            return None
        before = time.monotonic()
        try:
            response = provider.generate(ProviderRequest(prompt["system"], user,
                {"messages": messages}, json.dumps(_ollama_format_schema(prompt["schema"])), OUTPUT_RESERVE))
            capture_enabled = getattr(provider, "request_capture", None) is not None
            request_sha256 = (response.metadata.get("request_sha256") or getattr(provider, "last_request_sha256", None)) if capture_enabled else None
            if request_sha256:
                call_row["request_sha256"] = request_sha256
                call_row["model_id"] = response.model_id
                raw_response = response.raw_output.encode("utf-8")
                call_row["response_sha256"] = response.metadata.get("response_sha256") or hashlib.sha256(raw_response).hexdigest()
                call_row["raw_provider_response"] = response.raw_output
            call_row["latency_seconds"] = time.monotonic() - before
            call_row["observed_prompt_tokens"] = int(response.metadata.get("prompt_eval_count", "0"))
            call_row["output_tokens"] = int(response.metadata.get("eval_count", "0"))
            call_row["finish_reason"] = response.finish_reason
            call_row["observed_discrepancy"] = estimate - call_row["observed_prompt_tokens"]
            if call_row["observed_prompt_tokens"] > estimate:
                call_row["error"] = "token_estimator_undercount_exceeded_margin"
                trace["errors"].append(call_row["error"])
                return None
            result = dict(response.structured)
            call_row["structured_output"] = result
            Draft202012Validator(prompt["schema"]).validate(result)
            valid_aliases = {_alias(str(case["case_id"]), str(r["evidence_id"])) for r in [*case["common_evidence"], *visible]}
            if any(alias not in valid_aliases for claim in result.get("claims", []) for alias in claim["evidence_aliases"]):
                raise ValueError("claim cites an unknown evidence alias")
            if prompt_id == GATE_PROMPT_ID:
                query = result["requested_evidence"][0].strip() if result["requested_evidence"] else ""
                if query and (len(query) > 512 or not tokenize(query)
                              or tuple(tokenize(query)) == tuple(tokenize(initial_query))):
                    raise ValueError("invalid or repeated follow-up query")
            elif result["decision"] == "ACQUIRE_INFORMATION":
                query = result["requested_evidence"][0].strip()
                if (not query or len(query) > 512 or not tokenize(query)
                        or tuple(tokenize(query)) == tuple(tokenize(initial_query))):
                    raise ValueError("invalid or repeated follow-up query")
            call_row["valid"] = True
            return result
        except ValidationError as exc:
            call_row["error"] = f"schema_validation_error at {list(exc.absolute_path)}"
            trace["errors"].append(call_row["error"])
            return None
        except Exception as exc:  # noqa: BLE001 - retain class without echoing model/case text
            call_row["error"] = type(exc).__name__
            if isinstance(exc, LocalProviderError):
                call_row["provider_error_stage"] = exc.stage
                capture_enabled = getattr(provider, "request_capture", None) is not None
                request_sha256 = (exc.metadata.get("request_sha256") or getattr(provider, "last_request_sha256", None)) if capture_enabled and exc.stage != "request_capture" else None
                if request_sha256:
                    call_row["request_sha256"] = request_sha256
                response_sha256 = exc.metadata.get("response_sha256")
                if response_sha256:
                    call_row["response_sha256"] = response_sha256
                if exc.raw_output and request_sha256:
                    call_row["raw_provider_response"] = exc.raw_output
            trace["errors"].append(call_row["error"])
            return None

    initial = retrieve(initial_query, 12 if arm == "fixed" else 6, "initial")
    common = list(case["common_evidence"])
    all_visible = list(initial)
    status = "success"
    if trace["retrieval_calls"][-1]["outcome"] == "operational_failure":
        status = "retrieval_failure"
    followup = "not_applicable"

    def fields(retrieved: Sequence[Mapping[str, Any]], retrieval_status: str, follow: str) -> dict[str, str]:
        return {"question": str(case["question"]), "initial_query": initial_query,
            "initial_evidence": _render(common, str(case["case_id"])),
            "retrieved_evidence": _render(retrieved, str(case["case_id"])),
            "retrieval_status": retrieval_status, "followup_query_or_not_applicable": follow}

    if arm == "fixed":
        result = call("dev009c-terminal-v1", fields(all_visible, status, followup), all_visible)
    elif arm == "adaptive":
        first_prompt_id = config["arms"]["adaptive"]["first_prompt_id"]
        first = call(first_prompt_id, fields(all_visible, status, followup), all_visible)
        if first is None:
            result = None
        elif first["decision"] == "ACQUIRE_INFORMATION":
            followup = first["requested_evidence"][0].strip()
            added = retrieve(followup, 6, "followup")
            all_visible.extend(added)
            retrieval_status = trace["retrieval_calls"][-1]["outcome"]
            if retrieval_status == "operational_failure":
                retrieval_status = "retrieval_failure"
            elif not added:
                retrieval_status = "no_new_matches"
            result = call("dev009c-terminal-v1", fields(all_visible, retrieval_status, followup), all_visible)
        else:
            result = {k: first[k] for k in ("decision", "claims", "explanation")}
    else:
        gate_fields = {
            "question": str(case["question"]), "initial_query": initial_query,
            "initial_evidence": _render(common, str(case["case_id"])),
            "retrieved_evidence": _render(all_visible, str(case["case_id"])),
        }
        gate = call(GATE_PROMPT_ID, gate_fields, all_visible)
        if gate is not None:
            unresolved = bool(gate["unresolved_required_fact"].strip())
            query_count = len(gate["requested_evidence"])
            consistent = (
                (not gate["evidence_sufficient"] and unresolved)
                and (query_count == 1 if gate["plausible_source"] else query_count == 0)
            ) or (
                gate["evidence_sufficient"] and not unresolved
                and not gate["plausible_source"] and query_count == 0
            )
            if not consistent:
                trace["model_calls"][-1]["valid"] = False
                trace["model_calls"][-1]["error"] = "gate_consistency_validation_error"
                trace["errors"].append("gate_consistency_validation_error")
                gate = None
        if gate is not None:
            followup = gate["requested_evidence"][0].strip() if gate["requested_evidence"] else "not_applicable"
            if followup != "not_applicable":
                if (not tokenize(followup) or tuple(tokenize(followup)) == tuple(tokenize(initial_query))):
                    trace["model_calls"][-1]["valid"] = False
                    trace["model_calls"][-1]["error"] = "invalid_or_repeated_followup_query"
                    trace["errors"].append("invalid_or_repeated_followup_query")
                    gate = None
                else:
                    added = retrieve(followup, 6, "followup")
                    all_visible.extend(added)
                    retrieval_status = trace["retrieval_calls"][-1]["outcome"]
                    if retrieval_status == "operational_failure":
                        retrieval_status = "retrieval_failure"
                    elif not added:
                        retrieval_status = "no_new_matches"
            else:
                retrieval_status = status
        if gate is not None:
            result = call("dev009c-terminal-v1", fields(all_visible, retrieval_status, followup), all_visible)
        else:
            result = None
    if result is not None and result.get("decision") in {"ACT", "DEFER"}:
        trace["model_decision"] = result["decision"]
        trace["decision_valid"] = True
        trace["decision_origin"] = "model"
        trace["controller_decision"] = result["decision"]
    else:
        trace["controller_decision"] = "DEFER"
        trace["decision_origin"] = "controller_fallback"
    trace["evidence_ids"] = [row["evidence_id"] for row in all_visible]
    trace["latency_seconds"] = time.monotonic() - started
    return trace


def load_inputs(root: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    cases = json.loads((root / "evaluations/dev009d2a_batch1_reviewer_dossiers.json").read_text())
    queries = json.loads((root / "evaluations/dev009d2b_query_pairs_owner_supplied_v1.json").read_text())
    if len(cases) != 12 or len(queries) != 12:
        raise ValueError("DEV-009E requires the existing 12 synthetic cases and query pairs")
    qmap = {q["case_id"]: q for q in queries}
    if set(qmap) != {c["case_id"] for c in cases}:
        raise ValueError("query pairs do not exactly match the 12 cases")
    return cases, qmap

