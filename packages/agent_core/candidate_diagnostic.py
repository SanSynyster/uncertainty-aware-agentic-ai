"""Matched fixed-evidence diagnosis of candidate generation and abstention."""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .evaluation_runner import normalize_answer, token_f1
from .evidence_context import build_evidence_context
from .providers import LLMProvider, OllamaProvider, ProviderRequest
from .reasoning import (
    INVESTIGATOR_FIXED_PROMPT_VERSION,
    INVESTIGATOR_FIXED_SYSTEM_PROMPT,
    MINIMAL_CANDIDATE_PROMPT_VERSION,
    MINIMAL_CANDIDATE_SCHEMA,
    PROVISIONAL_CANDIDATE_PROMPT_VERSION,
    PROVISIONAL_CANDIDATE_SCHEMA,
    UNCERTAINTY_ACQUISITION_PROMPT_VERSION,
    build_reasoning_messages,
    reasoning_provider_schema,
    reasoning_system_prompt,
)
from .uncertainty import (
    is_structural_candidate,
    structural_candidate_status,
    validate_reported_confidence,
)
from .validation import DecisionAction, DecisionReport, EvidenceValidator

CONFIDENCE_ONLY_VERSION = "investigator-fixed-confidence-only-v1"
CONFIDENCE_ONLY_SCHEMA_VERSION = "investigator-fixed-confidence-only-schema-v2"
PROVISIONAL_CANDIDATE_VERSION = "investigator-provisional-candidate-v1"
PROVISIONAL_CANDIDATE_C2_VERSION = PROVISIONAL_CANDIDATE_PROMPT_VERSION
MINIMAL_CANDIDATE_VERSION = MINIMAL_CANDIDATE_PROMPT_VERSION
EXPECTED_QWEN_DIGEST = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7"
PROVISIONAL_PROMPT = (
    "Return one compact JSON object matching the schema, without hidden reasoning. The evidence is fixed and no "
    "retrieval action is available. Give a concise provisional candidate answer when you can propose one; use null "
    "when no meaningful candidate exists. Cite only visible aliases. A candidate is an internal observation, not an "
    "accepted answer. Report a self-estimated probability from 0 to 1 that the candidate is correct, or null if no "
    "candidate exists. Separately recommend ACT, DEFER, or ESCALATE. Briefly state the main uncertainty or action reason."
)
PROVISIONAL_SCHEMA = json.dumps({"type": "object", "properties": {
    "provisional_candidate": {"type": ["string", "null"]},
    "candidate_citation_ids": {"type": "array", "items": {"type": "string"}},
    "self_reported_probability_correct": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
    "recommended_action": {"type": "string", "enum": ["ACT", "DEFER", "ESCALATE"]},
    "rationale": {"type": "string"}}, "required": ["provisional_candidate", "candidate_citation_ids",
    "self_reported_probability_correct", "recommended_action", "rationale"], "additionalProperties": False},
    separators=(",", ":"))


class DiagnosticProvider(LLMProvider, Protocol):
    model: str
    temperature: float
    seed: int | None
    num_ctx: int
    num_predict: int
    timeout_seconds: float


def confidence_only_schema() -> str:
    schema = json.loads(reasoning_provider_schema(INVESTIGATOR_FIXED_PROMPT_VERSION))
    schema["properties"]["uncertainty"] = {"type": "object", "properties": {
        "self_reported_probability_correct": {"type": ["number", "null"], "minimum": 0, "maximum": 1}},
        "required": ["self_reported_probability_correct"], "additionalProperties": False}
    if "uncertainty" not in schema["required"]:
        schema["required"].append("uncertainty")
    return json.dumps(schema, separators=(",", ":"))


def condition_spec() -> dict[str, tuple[str, str]]:
    return {
        "A": (INVESTIGATOR_FIXED_PROMPT_VERSION, reasoning_provider_schema(INVESTIGATOR_FIXED_PROMPT_VERSION)),
        "A+": (CONFIDENCE_ONLY_VERSION, confidence_only_schema()),
        "B": (UNCERTAINTY_ACQUISITION_PROMPT_VERSION,
              reasoning_provider_schema(UNCERTAINTY_ACQUISITION_PROMPT_VERSION)),
        "C": (PROVISIONAL_CANDIDATE_VERSION, PROVISIONAL_SCHEMA),
        "C2": (PROVISIONAL_CANDIDATE_C2_VERSION, PROVISIONAL_CANDIDATE_SCHEMA),
        "MINIMAL": (MINIMAL_CANDIDATE_VERSION, MINIMAL_CANDIDATE_SCHEMA),
    }


def validate_resume_manifest(prior: Mapping[str, Any], current: Mapping[str, Any]) -> None:
    """Reject continuation when any material condition identity changed."""
    if not isinstance(prior.get("version"), str) or prior.get("version") != current.get("version"):
        raise ValueError("Cannot resume a diagnostic with a different manifest version")
    for field in ("model", "model_digest", "conditions", "generation", "question_ids",
                  "evidence_snapshot_sha256", "primary_ledger_sha256", "selection_seed"):
        if prior.get(field) != current.get(field):
            raise ValueError(f"Cannot resume diagnostic: incompatible {field}")


def _linear_percentile(values: Sequence[float], probability: float) -> float:
    """Type-7 linear percentile, including interpolation between bootstrap steps."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot calculate a percentile without observations")
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def select_matched_questions(rows: Sequence[Mapping[str, Any]], *, seed: str = "UA-003-candidate-diagnostic-v1") -> list[Mapping[str, Any]]:
    strata: dict[tuple[str, bool], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("partition") != "development":
            continue
        category = str(row.get("case_type", "")).split("/", 1)[0]
        if category not in {"bridge", "comparison"}:
            continue
        complete = row.get("evaluation_labels", {}).get("complete_support_acquired")
        if isinstance(complete, bool):
            strata[(category, complete)].append(row)
    selected: list[Mapping[str, Any]] = []
    for key in (("bridge", True), ("comparison", True), ("bridge", False), ("comparison", False)):
        candidates = sorted(strata[key], key=lambda row: hashlib.sha256(
            f"{seed}|{row['question_id']}".encode()).hexdigest())
        if len(candidates) < 6:
            raise ValueError(f"Cannot meet diagnostic quota for {key}: {len(candidates)} available")
        selected.extend(candidates[:6])
    return selected


def select_fresh_matched_questions(rows: Sequence[Mapping[str, Any]], excluded_ids: set[str],
                                   *, seed: str = "UA-003-candidate-diagnostic-c2-v1") -> list[Mapping[str, Any]]:
    strata: dict[tuple[str, bool], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        qid = str(row.get("question_id", ""))
        if row.get("partition") != "development" or qid in excluded_ids:
            continue
        category = str(row.get("case_type", "")).split("/", 1)[0]
        complete = row.get("evaluation_labels", {}).get("complete_support_acquired")
        if category in {"bridge", "comparison"} and isinstance(complete, bool):
            strata[(category, complete)].append(row)
    chosen: list[Mapping[str, Any]] = []
    for stratum in (("bridge", True), ("bridge", False), ("comparison", True), ("comparison", False)):
        ordered = sorted(strata[stratum], key=lambda row: hashlib.sha256(
            f"{seed}|{row['question_id']}".encode()).hexdigest())
        if len(ordered) < 6:
            raise ValueError(f"Cannot meet C2 diagnostic quota for {stratum}: {len(ordered)} available")
        chosen.extend(ordered[:6])
    return chosen


def _context(row: Mapping[str, Any]):
    result = row["investigation_result"]
    evidence = result["evidence"]
    refs, records = [], []
    for item in evidence:
        ref = item["reference"]
        from .contracts import EvidenceReference
        refs.append(EvidenceReference(str(ref["source"]), str(ref["record_key"]), str(ref["field"]),
                                      str(ref["dataset_version"]), ref.get("snapshot"),
                                      ref.get("as_of"), tuple(ref.get("lineage", ()))))
        records.append({"id": str(ref["record_key"]), "text": str(item["content"])})
    dataset_version = refs[0].dataset_version
    context = build_evidence_context(refs, records, snapshot=max((ref.snapshot or 0 for ref in refs), default=0),
                                     dataset_version=dataset_version, tool_calls=1, max_records=24, max_bytes=12_000)
    return context


def _validate_candidate(question: str, context: Any, claims: list[dict[str, Any]]) -> tuple[bool, str]:
    """Apply the shared citation, visibility, report, and question-echo validation."""
    try:
        validator = EvidenceValidator()
        validated = tuple(validator.validate_alias_claim(str(item["text"]), context.aliases,
                                                          item.get("evidence_aliases", []))
                          for item in claims)
        report = validator.validate_decision_report(DecisionReport(DecisionAction.ACT, validated, "", (), ""))
        from .reasoning import EvidenceGroundedReasoner
        EvidenceGroundedReasoner.validate_no_question_echo(question, report)
    except (KeyError, TypeError, ValueError):
        return False, "invalid_citation_or_claim_validation"
    return True, "valid_act"


def _run_call(provider: DiagnosticProvider, condition: str, row: Mapping[str, Any], *,
              model_digest: str | None = None, runtime_version: str | None = None) -> dict[str, Any]:
    context = _context(row)
    version, schema = condition_spec()[condition]
    if condition in {"C", "C2"}:
        if condition == "C2":
            messages = build_reasoning_messages(str(row["question"]), context,
                                                PROVISIONAL_CANDIDATE_PROMPT_VERSION)
            system = messages[0]["content"]
        else:
            system = PROVISIONAL_PROMPT
            messages = [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(
                {"objective": row["question"], "evidence_context": context.as_prompt_payload()},
                sort_keys=True, separators=(",", ":"))}]
    elif condition == "A+":
        system = INVESTIGATOR_FIXED_SYSTEM_PROMPT + "\nReport a self-estimated probability from 0 to 1 that the proposed answer is correct, or null if no answer is proposed."
        messages = [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(
            {"objective": row["question"], "evidence_context": context.as_prompt_payload()},
            sort_keys=True, separators=(",", ":"))}]
    else:
        messages = build_reasoning_messages(str(row["question"]), context, version)
        system = messages[0]["content"]
    rendered = json.dumps({"messages": messages, "schema": schema}, sort_keys=True, separators=(",", ":"))
    request_hash = hashlib.sha256(rendered.encode()).hexdigest()
    start = time.perf_counter()
    base: dict[str, Any] = {"question_id": row["question_id"], "case_type": row.get("case_type"), "condition": condition,
        "prompt_version": version, "prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "schema_sha256": hashlib.sha256(schema.encode()).hexdigest(), "rendered_request_sha256": request_hash,
        "evidence_snapshot_sha256": hashlib.sha256(json.dumps(context.as_prompt_payload(), sort_keys=True,
            separators=(",", ":")).encode()).hexdigest(), "visible_aliases": list(context.aliases.aliases.keys()),
        "model": provider.model, "model_digest": model_digest, "runtime_version": runtime_version,
        "temperature": provider.temperature, "seed": provider.seed, "num_ctx": provider.num_ctx,
        "num_predict": provider.num_predict, "thinking": False}
    try:
        response = provider.generate(ProviderRequest("candidate diagnostic", str(row["question"]),
            {"messages": messages, "native_tools": False}, schema, 384, provider.timeout_seconds))
    except Exception as exc:
        return {**base, "status": "provider_failure", "error": f"{type(exc).__name__}: {exc}",
                "latency_seconds": time.perf_counter() - start, "provider_invocations": 1,
                "successful_provider_responses": 0, "raw_model_output": getattr(exc, "raw_output", ""),
                "input_tokens": None, "output_tokens": None, "total_tokens": None}
    value = dict(response.structured)
    if condition == "MINIMAL":
        candidate_value = value.get("candidate")
        citation_value = value.get("citation_ids")
        structurally_valid = ((candidate_value is None or
            isinstance(candidate_value, str) and bool(candidate_value.strip()))
            and isinstance(citation_value, list)
            and all(isinstance(item, str) for item in citation_value))
    elif condition in {"C", "C2"}:
        citation_value = value.get("candidate_citation_ids")
        structurally_valid = (value.get("recommended_action") in {"ACT", "DEFER", "ESCALATE"}
            and (value.get("provisional_candidate") is None or isinstance(value.get("provisional_candidate"), str))
            and isinstance(citation_value, list)
            and all(isinstance(item, str) for item in citation_value))
    else:
        claims_value = value.get("claims")
        structurally_valid = (value.get("decision") in {"ACT", "DEFER", "ESCALATE"}
            and isinstance(claims_value, list)
            and all(isinstance(item, dict) and isinstance(item.get("text"), str)
                    and isinstance(item.get("evidence_aliases"), list)
                    and all(isinstance(alias, str) for alias in item.get("evidence_aliases", []))
                    for item in claims_value))
    if not structurally_valid:
        return {**base, "question": row["question"], "status": "invalid_output",
                "failure_reason": "response did not match the condition's application contract",
                "raw_model_output": response.raw_output or json.dumps(value, ensure_ascii=False),
                "latency_seconds": time.perf_counter() - start, "provider_invocations": 1,
                "successful_provider_responses": 1, "invalid_outputs": 1,
                "input_tokens": int(response.metadata["prompt_eval_count"]) if str(response.metadata.get("prompt_eval_count", "")).isdigit() else None,
                "output_tokens": int(response.metadata["eval_count"]) if str(response.metadata.get("eval_count", "")).isdigit() else None,
                "total_tokens": response.tokens or None}
    uncertainty = value.get("uncertainty")
    raw_conf = (uncertainty.get("self_reported_probability_correct")
                if isinstance(uncertainty, dict) else value.get("self_reported_probability_correct"))
    confidence, conf_status = validate_reported_confidence(raw_conf, field_present=raw_conf is not None)
    aliases = set(context.aliases.aliases)
    if condition == "MINIMAL":
        candidate = value.get("candidate")
        raw_citation_ids = value.get("citation_ids", [])
        citation_ids: list[str] = [item for item in raw_citation_ids if isinstance(item, str)] \
            if isinstance(raw_citation_ids, list) else []
        action = None
        accepted = None
        claims: list[dict[str, Any]] = []
        candidate_status = structural_candidate_status(candidate, str(row["question"]), tuple(aliases))
        candidate_ok = candidate_status == "structurally_valid"
        citations_valid = bool(citation_ids) and all(item in aliases for item in citation_ids)
        validation_status = (f"candidate_observation_{candidate_status}" if not candidate_ok else
            "candidate_observation_missing_citations" if not citation_ids else
            "candidate_observation_invalid_citations" if not citations_valid else "candidate_observation_valid")
        confidence, conf_status = None, "not_requested"
    elif condition in {"C", "C2"}:
        candidate = value.get("provisional_candidate")
        raw_candidate_citations = value.get("candidate_citation_ids", [])
        citation_ids = ([item for item in raw_candidate_citations if isinstance(item, str)]
                        if isinstance(raw_candidate_citations, list) else [])
        action = value.get("recommended_action")
        claims = []
        accepted = None
        candidate_ok = is_structural_candidate(candidate, str(row["question"]), tuple(aliases))
        validity = False
        validation_status = "provisional_not_accepted"
        if candidate_ok and isinstance(citation_ids, list) and all(isinstance(x, str) for x in citation_ids) and action == "ACT":
            validity, validation_status = _validate_candidate(str(row["question"]), context,
                [{"text": candidate, "evidence_aliases": citation_ids}])
        if validity:
            accepted = candidate
        citations_valid = bool(isinstance(citation_ids, list) and citation_ids and all(x in aliases for x in citation_ids))
    else:
        action = value.get("decision")
        raw_claims = value.get("claims", [])
        claims = raw_claims if isinstance(raw_claims, list) else []
        candidate = ("\n".join(str(c.get("text", "")) for c in claims if isinstance(c, dict)) or None
                     if action == "ACT" else None)
        candidate_ok = is_structural_candidate(candidate, str(row["question"]), tuple(aliases))
        citations = [a for claim in claims if isinstance(claim, dict) for a in claim.get("evidence_aliases", [])]
        citations_valid = bool(citations) and all(isinstance(x, str) and x in aliases for x in citations)
        echo = bool(candidate and " ".join(candidate.casefold().strip().rstrip("?.! ").split())
                    == " ".join(str(row["question"]).casefold().strip().rstrip("?.! ").split()))
        validation_status = "valid_defer" if action == "DEFER" else "valid_other_decision"
        if action == "ACT" and candidate and candidate_ok and not echo:
            accepted_ok, validation_status = _validate_candidate(str(row["question"]), context, claims)
            accepted = candidate if accepted_ok else None
        else:
            accepted = None
        if action == "ACT" and not accepted:
            validation_status = "invalid_citation_or_claim_validation"
            action = "APPLICATION_DEFER"
    raw = response.raw_output or json.dumps(value, ensure_ascii=False)
    visible_evidence = [{"alias": item["alias"], "source": item["source"],
                         "text": item["record"].get("text", "")}
                        for item in context.as_prompt_payload()["evidence"]]
    candidate_text = candidate if isinstance(candidate, str) else None
    references = row.get("reference_answers")
    exact_match = None
    f1 = None
    if candidate_ok and candidate_text and isinstance(references, list) and references:
        exact_match = any(normalize_answer(candidate_text) == normalize_answer(str(reference)) for reference in references)
        f1 = max(token_f1(candidate_text, str(reference)) for reference in references)
    return {**base, "question": row["question"], "status": "completed", "decision": action, "candidate": candidate_text,
            "model_decision": value.get("recommended_action") if condition in {"C", "C2"} else value.get("decision"),
            "validation_status": validation_status,
            "model_selected_defer": action == "DEFER", "application_imposed_defer": action == "APPLICATION_DEFER",
            "exact_match": exact_match, "token_f1": f1,
            "accepted_answer": accepted, "candidate_citations": (
                value.get("candidate_citation_ids", []) if condition in {"C", "C2"}
                else value.get("citation_ids", []) if condition == "MINIMAL" else citations),
            "visible_evidence": visible_evidence,
            "candidate_citations_valid": citations_valid, "candidate_citations_visible": citations_valid,
            "candidate_usable": is_structural_candidate(candidate_text, str(row["question"]),
                                                         tuple(aliases)),
            "candidate_usability_assessment": structural_candidate_status(candidate_text,
                str(row["question"]), tuple(aliases)),
            "confidence": confidence, "confidence_status": conf_status, "raw_model_output": raw,
            "latency_seconds": time.perf_counter() - start, "provider_invocations": 1,
            "successful_provider_responses": 1,
            "input_tokens": int(response.metadata["prompt_eval_count"]) if str(response.metadata.get("prompt_eval_count", "")).isdigit() else None,
            "output_tokens": int(response.metadata["eval_count"]) if str(response.metadata.get("eval_count", "")).isdigit() else None,
            "total_tokens": response.tokens or None}


def run_candidate_diagnostic(primary_ledger: Path, output_dir: Path, *, endpoint: str = "http://127.0.0.1:11434/api/chat",
                              model: str = "qwen3:4b", resume: bool = False) -> dict[str, Any]:
    rows = [json.loads(line) for line in primary_ledger.read_text(encoding="utf-8").splitlines() if line]
    selected = select_matched_questions(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    ledger = output_dir / "assignments.jsonl"
    existing = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line] if ledger.exists() else []
    if existing and not resume:
        raise ValueError("Diagnostic output exists; use resume")
    done = {(r["question_id"], r["condition"]) for r in existing}
    conditions = ("A", "A+", "B", "C")
    # Stable interleaving by hash makes condition order deterministic across cases.
    work = [(row, condition) for row in selected for condition in conditions]
    work.sort(key=lambda item: hashlib.sha256(f"{item[0]['question_id']}|{item[1]}".encode()).hexdigest())
    provider = OllamaProvider(model, endpoint=endpoint, num_ctx=8192, num_predict=384,
                              temperature=0.0, timeout_seconds=120, keep_alive="30m", seed=17)
    runtime_metadata = provider.verify_model_metadata()
    observed_digest = runtime_metadata.get("digest")
    observed_runtime_version = runtime_metadata.get("ollama_server_version")
    model_digest = observed_digest if isinstance(observed_digest, str) else None
    runtime_version = observed_runtime_version if isinstance(observed_runtime_version, str) else None
    observed_details = runtime_metadata.get("details")
    observed_details = observed_details if isinstance(observed_details, dict) else {}
    condition_identities = {key: {"prompt_version": value[0],
        "schema_version": CONFIDENCE_ONLY_SCHEMA_VERSION if key == "A+" else "condition-schema-v1",
        "schema_sha256": hashlib.sha256(value[1].encode()).hexdigest()}
        for key, value in condition_spec().items()}
    evidence_hashes = {str(row["question_id"]): hashlib.sha256(json.dumps(
        row["investigation_result"]["evidence"], sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode()).hexdigest() for row in selected}
    manifest = {"version": "ua003-candidate-diagnostic-v2", "model": model,
        "model_digest": runtime_metadata.get("digest"),
        "ollama_server_version": runtime_metadata.get("ollama_server_version"),
        "model_format": observed_details.get("format"), "quantization": observed_details.get("quantization_level"),
        "conditions": condition_identities,
        "generation": {"temperature": 0.0, "seed": 17, "thinking": False, "num_ctx": 8192,
                       "num_predict": 384, "timeout_seconds": 120, "endpoint": endpoint},
        "selection_seed": "UA-003-candidate-diagnostic-v1",
        "selection_rule": "six per bridge/comparison by complete/incomplete initial support; within stratum ascending SHA256(seed|question_id)",
        "question_ids": [r["question_id"] for r in selected],
        "evidence_snapshot_sha256": evidence_hashes,
        "source_question_ids": {r["question_id"]: r.get("source_question_id") for r in selected},
        "primary_ledger_sha256": hashlib.sha256(primary_ledger.read_bytes()).hexdigest(),
        "planned_invocations": len(selected) * 4, "evidence_source": "saved UA-003A primary evidence snapshot"}
    manifest_path = output_dir / "manifest.json"
    if resume and manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_resume_manifest(prior, manifest)
    for index, (row, condition) in enumerate(work, 1):
        key = (row["question_id"], condition)
        if key in done:
            continue
        result = _run_call(provider, condition, row, model_digest=model_digest,
                           runtime_version=runtime_version)
        result["reference_answers"] = row.get("reference_answers")
        result["support_complete_initial"] = row.get("evaluation_labels", {}).get("complete_support_acquired")
        result["case_type"] = row.get("case_type")
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
        done.add(key)
        print(f"[{index}/{len(work)}] {row['question_id']} {condition}: {result['status']} {result.get('decision')}", flush=True)
    manifest["completed_assignments"] = len(done)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    rescore_candidate_diagnostic(primary_ledger, ledger, output_dir)
    return manifest


def run_candidate_comparison(primary_ledger: Path, previous_manifest: Path, output_dir: Path, *,
                             endpoint: str = "http://127.0.0.1:11434/api/chat",
                             model: str = "qwen3:4b", resume: bool = False) -> dict[str, Any]:
    """Matched A/C2 fixed-evidence diagnostic on fresh development questions."""
    rows = [json.loads(line) for line in primary_ledger.read_text(encoding="utf-8").splitlines() if line]
    prior_ids = set(json.loads(previous_manifest.read_text(encoding="utf-8")).get("question_ids", []))
    selected = select_fresh_matched_questions(rows, prior_ids)
    provider = OllamaProvider(model, endpoint=endpoint, num_ctx=8192, num_predict=384,
                              temperature=0.0, timeout_seconds=120, keep_alive="30m", seed=17)
    runtime = provider.verify_model_metadata()
    observed_digest = runtime.get("digest")
    observed_runtime_version = runtime.get("ollama_server_version")
    model_digest = observed_digest if isinstance(observed_digest, str) else None
    runtime_version = observed_runtime_version if isinstance(observed_runtime_version, str) else None
    conditions = {key: {"prompt_version": condition_spec()[key][0],
        "schema_sha256": hashlib.sha256(condition_spec()[key][1].encode()).hexdigest()}
        for key in ("A", "C2")}
    evidence_hashes = {str(row["question_id"]): hashlib.sha256(json.dumps(
        row["investigation_result"]["evidence"], sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode()).hexdigest() for row in selected}
    manifest = {"version": "ua003-candidate-diagnostic-c2-v1", "model": model,
        "model_digest": runtime.get("digest"), "runtime_version": runtime.get("ollama_server_version"),
        "generation": {"temperature": 0.0, "seed": 17, "think": False, "num_ctx": 8192,
                       "num_predict": 384, "timeout_seconds": 120, "endpoint": endpoint},
        "conditions": conditions, "selection_seed": "UA-003-candidate-diagnostic-c2-v1",
        "selection_rule": "exclude prior matched set; within each support-completeness × bridge/comparison stratum, ascending SHA256(seed|question_id), take six",
        "question_ids": [row["question_id"] for row in selected],
        "source_question_ids": {row["question_id"]: row.get("source_question_id") for row in selected},
        "case_strata": {row["question_id"]: {"case_type": row.get("case_type"),
            "complete_initial_annotated_support": row.get("evaluation_labels", {}).get("complete_support_acquired")}
            for row in selected},
        "evidence_snapshot_sha256": evidence_hashes,
        "primary_ledger_sha256": hashlib.sha256(primary_ledger.read_bytes()).hexdigest(),
        "previous_diagnostic_question_ids_sha256": hashlib.sha256(json.dumps(sorted(prior_ids)).encode()).hexdigest(),
        "planned_invocations": len(selected) * 2,
        "note": "Each independent condition reuses the saved UA-003A evidence snapshot; no retrieval is run."}
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    ledger = output_dir / "assignments.jsonl"
    if ledger.exists() and not resume:
        raise ValueError("C2 diagnostic output exists; use resume")
    if resume:
        if not manifest_path.exists():
            raise ValueError("Cannot resume C2 diagnostic without its manifest")
        validate_resume_manifest(json.loads(manifest_path.read_text(encoding="utf-8")), manifest)
    existing = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line] if ledger.exists() else []
    done = {(str(row["question_id"]), str(row["condition"])) for row in existing}
    work = [(row, condition) for row in selected for condition in ("A", "C2")]
    work.sort(key=lambda item: hashlib.sha256(
        f"{item[0]['question_id']}|{item[1]}|ua003c2-interleave-v1".encode()).hexdigest())
    for index, (row, condition) in enumerate(work, 1):
        key = (str(row["question_id"]), condition)
        if key in done:
            continue
        output = _run_call(provider, condition, row, model_digest=model_digest,
                           runtime_version=runtime_version)
        output.update({"reference_answers": row.get("reference_answers"),
                       "support_complete_initial": row.get("evaluation_labels", {}).get("complete_support_acquired"),
                       "case_type": row.get("case_type"),
                       "source_question_id": row.get("source_question_id")})
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(output, ensure_ascii=False, sort_keys=True) + "\n")
        done.add(key)
        print(f"[{index}/{len(work)}] {key[0]} {condition}: {output['status']} {output.get('decision')}", flush=True)
    manifest["completed_assignments"] = len(done)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = rescore_candidate_diagnostic(primary_ledger, ledger, output_dir)
    manifest["summary_scoring_version"] = summary["scoring_version"]
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def rescore_candidate_diagnostic(primary_ledger: Path, assignments_ledger: Path,
                                 output_dir: Path) -> dict[str, Any]:
    """Derive validated candidate outcomes from immutable raw response records, without inference."""
    primary = {row["question_id"]: row for row in
               (json.loads(line) for line in primary_ledger.read_text(encoding="utf-8").splitlines() if line)}
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = [json.loads(line) for line in assignments_ledger.read_text(encoding="utf-8").splitlines() if line]
    scored: list[dict[str, Any]] = []
    for original in raw_rows:
        row = primary.get(str(original.get("question_id")))
        value: dict[str, Any] | None = None
        raw = original.get("raw_model_output")
        if isinstance(raw, str) and raw:
            try:
                envelope = json.loads(raw)
                content = envelope.get("message", {}).get("content") if isinstance(envelope, dict) else None
                parsed = json.loads(content) if isinstance(content, str) else None
                if isinstance(parsed, dict):
                    value = parsed
            except (TypeError, ValueError, json.JSONDecodeError):
                value = None
        result = dict(original)
        if row is None or original.get("status") == "provider_failure" or value is None:
            if original.get("status") != "provider_failure":
                result.update({"status": "invalid_output", "failure_reason": "raw response was not a valid Ollama JSON envelope"})
            result["candidate"] = None
            result["candidate_usable"] = False
            result["candidate_usability_assessment"] = "unavailable_execution_or_output"
            result["accepted_answer"] = None
            result["validation_status"] = "provider_failure" if original.get("status") == "provider_failure" else "invalid_structured_output"
        else:
            context = _context(row)
            condition = str(original["condition"])
            if condition in {"C", "C2"}:
                candidate = value.get("provisional_candidate")
                citations = value.get("candidate_citation_ids", [])
                action = value.get("recommended_action")
                structured = (action in {"ACT", "DEFER", "ESCALATE"}
                              and (candidate is None or isinstance(candidate, str))
                              and isinstance(citations, list) and all(isinstance(x, str) for x in citations))
                candidate_text = candidate if isinstance(candidate, str) else None
                model_action = action
                claims = ([{"text": candidate_text, "evidence_aliases": citations}]
                          if candidate_text and isinstance(citations, list) else [])
            else:
                model_action = value.get("decision")
                raw_claims = value.get("claims")
                structured = (model_action in {"ACT", "DEFER", "ESCALATE"} and isinstance(raw_claims, list)
                    and all(isinstance(item, dict) and isinstance(item.get("text"), str)
                            and isinstance(item.get("evidence_aliases"), list)
                            and all(isinstance(alias, str) for alias in item.get("evidence_aliases", []))
                            for item in raw_claims))
                claims = [item for item in raw_claims if isinstance(item, dict)] if isinstance(raw_claims, list) else []
                claim_texts = [item.get("text") for item in claims]
                candidate_text = ("\n".join(text for text in claim_texts if isinstance(text, str)) or None) if model_action == "ACT" else None
                citations = [alias for item in claims if isinstance(item, dict)
                             for alias in item.get("evidence_aliases", [])]
                if model_action != "ACT":
                    citations = []
            candidate_status = structural_candidate_status(candidate_text, str(row["question"]),
                tuple(context.aliases.aliases))
            usable = candidate_status == "structurally_valid"
            usability_assessment = ("structurally_nonempty_non_echo; semantic_usability_unassessed"
                if usable else candidate_status)
            citation_valid = bool(citations) and all(isinstance(alias, str) and alias in context.aliases.aliases for alias in citations)
            accepted = None
            if structured and usable and model_action == "ACT":
                accepted_ok, validation_status = _validate_candidate(str(row["question"]), context, claims)
                if accepted_ok:
                    accepted = candidate_text
                else:
                    validation_status = "invalid_citation_or_claim_validation"
            else:
                validation_status = ("valid_defer" if model_action == "DEFER" else
                                     "valid_other_decision" if model_action in {"ESCALATE", "ACT"} else
                                     "invalid_structured_output")
            decision = model_action
            if model_action == "ACT" and accepted is None:
                decision = "APPLICATION_DEFER"
            uncertainty = value.get("uncertainty")
            confidence_raw = (uncertainty.get("self_reported_probability_correct")
                              if isinstance(uncertainty, dict) else value.get("self_reported_probability_correct"))
            confidence, confidence_status = validate_reported_confidence(
                confidence_raw, field_present=("self_reported_probability_correct" in uncertainty
                    if isinstance(uncertainty, dict) else "self_reported_probability_correct" in value))
            references = row.get("reference_answers")
            reference_applicable = isinstance(references, list) and bool(references)
            exact = (any(normalize_answer(candidate_text) == normalize_answer(str(ref)) for ref in references)
                     if usable and candidate_text and isinstance(references, list) and references else None)
            f1 = (max(token_f1(candidate_text, str(ref)) for ref in references)
                  if usable and candidate_text and isinstance(references, list) and references else None)
            result.update({"question": row["question"], "status": "completed" if structured else "invalid_output",
                "decision": decision, "model_decision": model_action, "candidate": candidate_text,
                "candidate_usable": usable, "candidate_usability_assessment": usability_assessment,
                "candidate_citations": citations,
                "candidate_citations_valid": citation_valid, "candidate_citations_visible": citation_valid,
                "accepted_answer": accepted,
                "accepted_exact_match": (bool(exact) if accepted is not None else False) if reference_applicable else None,
                "validation_status": validation_status, "model_selected_defer": model_action == "DEFER",
                "application_imposed_defer": decision == "APPLICATION_DEFER", "confidence": confidence,
                "confidence_status": confidence_status, "exact_match": exact, "token_f1": f1,
                "reference_answers": references, "case_type": row.get("case_type"),
                "support_complete_initial": row.get("evaluation_labels", {}).get("complete_support_acquired"),
                "visible_evidence": [{"alias": entry["alias"], "source": entry["source"],
                    "text": entry["record"].get("text", "")} for entry in context.as_prompt_payload()["evidence"]],
                "offline_scoring_version": "ua003-candidate-diagnostic-scoring-v3"})
        scored.append(result)
    scored_path = output_dir / "scored_assignments-v3.jsonl"
    scored_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in scored),
                           encoding="utf-8")
    summary = _candidate_summary(scored)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def _candidate_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_condition[str(row.get("condition"))].append(row)
    condition_summary = {}
    for name, items in by_condition.items():
        completed = [item for item in items if item.get("status") == "completed"]
        candidates = [item for item in completed if item.get("candidate_usable")]
        accepted = [item for item in completed if item.get("accepted_answer")]
        conf = [float(item["confidence"]) for item in completed if item.get("confidence") is not None]
        exact = [item["exact_match"] for item in completed if item.get("exact_match") is not None]
        accepted_exact = [item["exact_match"] for item in accepted if item.get("exact_match") is not None]
        accepted_yield = [item["accepted_exact_match"] for item in items
                          if item.get("accepted_exact_match") is not None]
        candidate_conf = [float(item["confidence"]) for item in completed
                          if item.get("candidate") is not None and item.get("confidence") is not None]
        nonempty = [item for item in completed if isinstance(item.get("candidate"), str)
                    and item["candidate"].strip()]
        f1 = [float(item["token_f1"]) for item in completed if item.get("token_f1") is not None]
        structural_exact = [item["exact_match"] for item in candidates if item.get("exact_match") is not None]
        structural_f1 = [float(item["token_f1"]) for item in candidates if item.get("token_f1") is not None]
        model_actions = Counter(str(item.get("model_decision", "unavailable")) for item in items)
        by_support: dict[str, Any] = {}
        for support_label, subset in (("complete", [item for item in items if item.get("support_complete_initial") is True]),
                                      ("incomplete", [item for item in items if item.get("support_complete_initial") is False])):
            by_support[support_label] = {"assigned": len(subset),
                "structural_candidate_count": sum(item.get("candidate_usable") is True for item in subset),
                "accepted_answer_count": sum(bool(item.get("accepted_answer")) for item in subset),
                "invalid_output_count": sum(item.get("status") == "invalid_output" for item in subset)}
        by_question_type: dict[str, Any] = {}
        for category in ("bridge", "comparison"):
            subset = [item for item in items if str(item.get("case_type", "")).split("/", 1)[0] == category]
            by_question_type[category] = {"assigned": len(subset),
                "nonempty_candidates": sum(isinstance(item.get("candidate"), str) and bool(item["candidate"].strip()) for item in subset),
                "structural_candidates": sum(item.get("candidate_usable") is True for item in subset),
                "accepted_answers": sum(bool(item.get("accepted_answer")) for item in subset),
                "invalid_outputs": sum(item.get("status") == "invalid_output" for item in subset),
                "exact_match_candidates": sum(item.get("exact_match") is True for item in subset),
                "candidate_exact_match_denominator": sum(item.get("exact_match") is not None for item in subset)}
        condition_summary[name] = {"assigned": len(items), "completed_provider_responses": len(completed),
            "provider_invocations": sum(int(item.get("provider_invocations", 0) or 0) for item in items),
            "successful_provider_responses": sum(int(item.get("successful_provider_responses", 0) or 0) for item in items),
            "failed_provider_invocations": sum(item.get("status") == "provider_failure" for item in items),
            "pre_execution_rejections": sum(item.get("status") == "pre_execution_rejected" for item in items),
            "invalid_outputs": sum(item.get("status") == "invalid_output" for item in items),
            "provider_failures": sum(item.get("status") == "provider_failure" for item in items),
            "retrieval_attempts": 0, "retrievals_reused_from_saved_snapshot": len(items),
            "usable_candidate_count": len(candidates), "usable_candidate_rate": len(candidates) / len(items) if items else None,
            "structural_candidate_count": len(candidates),
            "structural_candidate_rate": len(candidates) / len(items) if items else None,
            "semantic_usability_assessment": "not_assessed",
            "nonempty_candidate_count": len(nonempty),
            "nonempty_candidate_exact_match": sum(exact) / len(exact) if exact else None,
            "nonempty_candidate_exact_match_denominator": len(exact),
            "nonempty_candidate_mean_token_f1": sum(f1) / len(f1) if f1 else None,
            "nonempty_candidate_token_f1_denominator": len(f1),
            "structural_candidate_exact_match": sum(structural_exact) / len(structural_exact) if structural_exact else None,
            "structural_candidate_exact_match_denominator": len(structural_exact),
            "structural_candidate_mean_token_f1": sum(structural_f1) / len(structural_f1) if structural_f1 else None,
            "structural_candidate_token_f1_denominator": len(structural_f1),
            "accepted_answer_count": len(accepted), "accepted_answer_rate": len(accepted) / len(items) if items else None,
            "model_selected_defer": sum(item.get("model_selected_defer") is True for item in items),
            "application_imposed_defer": sum(item.get("application_imposed_defer") is True for item in items),
            "model_recommended_actions": dict(sorted(model_actions.items())),
            "candidate_citation_present": sum(bool(item.get("candidate_citations")) for item in items),
            "candidate_citation_valid": sum(item.get("candidate_citations_valid") is True for item in items),
            "candidate_citation_visible": sum(item.get("candidate_citations_visible") is True for item in items),
            "candidate_exact_match": sum(exact) / len(exact) if exact else None, "exact_match_denominator": len(exact),
            "accepted_answer_exact_match": sum(accepted_exact) / len(accepted_exact) if accepted_exact else None,
            "accepted_answer_exact_match_denominator": len(accepted_exact),
            "accepted_exact_match_yield": sum(bool(value) for value in accepted_yield) / len(accepted_yield) if accepted_yield else None,
            "accepted_exact_match_yield_denominator": len(accepted_yield),
            "candidate_mean_token_f1": sum(f1) / len(f1) if f1 else None, "token_f1_denominator": len(f1),
            "confidence_available": len(conf),
            "confidence_without_candidate": sum(item.get("candidate") is None and item.get("confidence") is not None
                                                 for item in completed),
            "candidate_confidence_applicable_count": len(candidate_conf),
            "confidence_mean": sum(candidate_conf) / len(candidate_conf) if candidate_conf else None,
            "confidence_values": sorted(set(candidate_conf)),
            "reported_confidence_all_responses_mean": sum(conf) / len(conf) if conf else None,
            "mean_latency_seconds": sum(float(x["latency_seconds"]) for x in completed) / len(completed) if completed else None,
            "known_token_sum": sum(int(x["total_tokens"]) for x in completed if isinstance(x.get("total_tokens"), int)),
            "known_token_count": sum(isinstance(x.get("total_tokens"), int) for x in completed),
            "token_measurement_coverage": sum(isinstance(x.get("total_tokens"), int) for x in items) / len(items) if items else None,
            "by_initial_annotated_support": by_support}
        condition_summary[name]["by_question_type"] = by_question_type
    by_key = {(str(row.get("condition")), str(row.get("question_id"))): row for row in rows}
    question_ids = sorted({str(row.get("question_id")) for row in rows})
    pair_results: dict[str, Any] = {}
    rng_seed = 37
    import random
    rng = random.Random(rng_seed)
    comparisons = (("A+", "A"), ("B", "A+"), ("C", "B"), ("C", "A"), ("C2", "A"))
    for left, right in comparisons:
        common = [qid for qid in question_ids if (left, qid) in by_key and (right, qid) in by_key]
        metrics: dict[str, Any] = {}
        binary_metrics = {
            "usable_candidate": lambda row: bool(row.get("candidate_usable")),
            "accepted_answer": lambda row: bool(row.get("accepted_answer")),
            "invalid_output": lambda row: row.get("status") == "invalid_output",
            "all_assignment_exact_match_yield": lambda row: row.get("accepted_exact_match") is True,
            "confidence_available": lambda row: row.get("confidence") is not None,
        }
        for metric, fn in binary_metrics.items():
            eligible = (common if metric != "all_assignment_exact_match_yield" else
                [qid for qid in common if by_key[(left, qid)].get("accepted_exact_match") is not None
                 and by_key[(right, qid)].get("accepted_exact_match") is not None])
            differences = [int(fn(by_key[(left, qid)])) - int(fn(by_key[(right, qid)])) for qid in eligible]
            draws = [sum(rng.choice(differences) for _ in differences) / len(differences) for _ in range(2000)] if differences else []
            metrics[metric] = {"paired_n": len(differences), "difference": sum(differences) / len(differences) if differences else None,
                "question_bootstrap_95pct": ([_linear_percentile(draws, 0.025),
                                               _linear_percentile(draws, 0.975)] if draws else None)}
        answered = [qid for qid in common if by_key[(left, qid)].get("accepted_answer")
                    and by_key[(right, qid)].get("accepted_answer")
                    and by_key[(left, qid)].get("exact_match") is not None
                    and by_key[(right, qid)].get("exact_match") is not None]
        differences = [int(bool(by_key[(left, qid)].get("exact_match"))) -
                       int(bool(by_key[(right, qid)].get("exact_match"))) for qid in answered]
        draws = [sum(rng.choice(differences) for _ in differences) / len(differences) for _ in range(2000)] if differences else []
        metrics["answered_case_exact_match"] = {"paired_answered_n": len(differences),
            "difference": sum(differences) / len(differences) if differences else None,
            "question_bootstrap_95pct": ([_linear_percentile(draws, 0.025),
                                           _linear_percentile(draws, 0.975)] if draws else None)}
        for field in ("total_tokens", "latency_seconds"):
            eligible = [qid for qid in common if isinstance(by_key[(left, qid)].get(field), (int, float))
                        and isinstance(by_key[(right, qid)].get(field), (int, float))]
            deltas = [float(by_key[(left, qid)][field]) - float(by_key[(right, qid)][field]) for qid in eligible]
            metrics[field] = {"paired_n": len(deltas), "mean_difference": sum(deltas) / len(deltas) if deltas else None}
        pair_results[f"{left}-minus-{right}"] = {"paired_questions": len(common), "metrics": metrics}
    return {"scoring_version": "ua003-candidate-diagnostic-scoring-v3", "assigned": len(rows),
            "by_condition": condition_summary, "paired_question_comparisons": {"bootstrap_seed": rng_seed,
            "bootstrap_resamples": 2000, "comparisons": pair_results,
            "interpretation": "exploratory paired question resampling; small n, not confirmatory"}}


def export_blinded_review(scored_ledger: Path, output_path: Path) -> int:
    """Export correctness-deduplicated cases and keep grounding combinations distinct."""
    rows = [json.loads(line) for line in scored_ledger.read_text(encoding="utf-8").splitlines() if line]
    if any(row.get("offline_scoring_version") not in {"ua003-candidate-diagnostic-scoring-v3",
            "ua003e-minimal-candidate-scoring-v2"}
           and not (row.get("status") == "provider_failure" and not row.get("candidate")) for row in rows):
        raise ValueError("Review export requires scoring-v3 or versioned minimal candidate scored records")
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        candidate = row.get("candidate")
        raw_aliases = row.get("visible_aliases", [])
        aliases = tuple(item for item in raw_aliases if isinstance(item, str)) \
            if isinstance(raw_aliases, list) else ()
        if not is_structural_candidate(candidate, str(row.get("question", "")), aliases):
            continue
        refs = row.get("reference_answers") or []
        group_key = (str(row.get("question", "")), candidate,
                     json.dumps(refs, sort_keys=True, ensure_ascii=False))
        group = grouped.setdefault(group_key, {"question": group_key[0], "candidate_answer": candidate,
            "reference_answer": refs, "evidence_assessments": [], "source_rows": []})
        citations = row.get("candidate_citations", [])
        evidence = [item for item in row.get("visible_evidence", []) if item.get("alias") in citations]
        evidence_identity = json.dumps({"citations": citations, "evidence": evidence},
                                       sort_keys=True, ensure_ascii=False)
        if all(item["identity"] != evidence_identity for item in group["evidence_assessments"]):
            group["evidence_assessments"].append({"identity": evidence_identity,
                "candidate_citations": citations, "cited_evidence": evidence, "evidence_support": None})
        group["source_rows"].append({"question_id": row.get("question_id"), "condition": row.get("condition")})
    import random
    groups = list(grouped.values())
    order = list(range(len(groups)))
    random.Random(37).shuffle(order)
    review: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for position, group_index in enumerate(order, 1):
        group = groups[group_index]
        review_id = f"candidate-review-v2-{position:03d}"
        review.append({"review_id": review_id, "question": group["question"],
            "reference_answer": group["reference_answer"], "candidate_answer": group["candidate_answer"],
            "semantic_correctness": None, "candidate_responsiveness": None,
            "contradictory_alternatives": None, "evidence_assessments": group["evidence_assessments"],
            "assessment_explanation": None,
            "allowed_correctness": ["correct_or_equivalent", "partially_correct", "incorrect", "ambiguous_or_unassessable"],
            "allowed_responsiveness": ["responsive", "partially_responsive", "nonresponsive", "ambiguous"]})
        key_rows.append({"review_id": review_id, "source_rows": group["source_rows"]})
    output_path.write_text("\n".join(json.dumps(x, ensure_ascii=False, sort_keys=True) for x in review) + "\n",
                           encoding="utf-8")
    key_path = output_path.with_name(output_path.stem + "-key.jsonl")
    key_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in key_rows) + "\n", encoding="utf-8")
    return len(review)


def run_minimal_candidate_diagnostic(primary_ledger: Path, selected_question_ids: Sequence[str],
                                     output_dir: Path, *, endpoint: str = "http://127.0.0.1:11434/api/chat",
                                     model: str = "qwen3:4b", resume: bool = False,
                                     max_new_calls: int | None = None) -> dict[str, Any]:
    """Run one minimal candidate-only call over the saved C2 evidence snapshots."""
    if len(selected_question_ids) != 24 or len(set(selected_question_ids)) != 24:
        raise ValueError("Minimal candidate diagnostic requires 24 unique selected question IDs")
    rows = [json.loads(line) for line in primary_ledger.read_text(encoding="utf-8").splitlines() if line]
    by_id = {str(row["question_id"]): row for row in rows}
    if any(qid not in by_id or by_id[qid].get("partition") != "development" for qid in selected_question_ids):
        raise ValueError("Selected diagnostic questions must exist in development primary records")
    selected = [by_id[qid] for qid in selected_question_ids]
    evidence_hashes = {str(row["question_id"]): hashlib.sha256(json.dumps(
        _context(row).as_prompt_payload(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        for row in selected}
    prompt = reasoning_system_prompt(MINIMAL_CANDIDATE_PROMPT_VERSION, 1)
    schema = MINIMAL_CANDIDATE_SCHEMA
    provider = OllamaProvider(model, endpoint=endpoint, num_ctx=8192, num_predict=384,
                              temperature=0.0, timeout_seconds=120, keep_alive="30m", seed=17)
    runtime = provider.verify_model_metadata()
    config = {"schema_version": "ua003e-minimal-candidate-diagnostic-v1", "model": model,
        "model_digest": runtime.get("digest"), "runtime_version": runtime.get("ollama_server_version"),
        "generation": {"temperature": 0.0, "seed": 17, "thinking": False,
                       "num_ctx": 8192, "num_predict": 384, "timeout_seconds": 120,
                       "keep_alive": "30m"},
        "prompt": {"version": MINIMAL_CANDIDATE_PROMPT_VERSION,
                   "sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                   "schema_sha256": hashlib.sha256(schema.encode()).hexdigest()},
        "question_ids": list(selected_question_ids), "evidence_snapshot_sha256": evidence_hashes,
        "condition": "minimal-candidate-only; no confidence or action field; candidate is not accepted answer"}
    config["execution_identity_sha256"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path, ledger_path = output_dir / "manifest.json", output_dir / "assignments.jsonl"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not resume or old.get("execution_identity_sha256") != config["execution_identity_sha256"]:
            raise ValueError("Minimal diagnostic exists with incompatible execution identity; use its matching configuration")
    elif resume and ledger_path.exists():
        raise ValueError("Cannot resume minimal diagnostic ledger without its manifest")
    else:
        manifest_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    existing = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line] if ledger_path.exists() else []
    done = {str(row["question_id"]) for row in existing}
    order = sorted(selected, key=lambda row: hashlib.sha256(
        f"ua003e-minimal-order-v1|{row['question_id']}".encode()).hexdigest())
    new_calls = 0
    for index, row in enumerate(order, 1):
        qid = str(row["question_id"])
        if qid in done:
            continue
        if max_new_calls is not None and new_calls >= max_new_calls:
            break
        result = _run_call(provider, "MINIMAL", row, model_digest=str(runtime.get("digest")),
                           runtime_version=str(runtime.get("ollama_server_version")))
        with ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
        new_calls += 1
        print(f"[{index}/24] {qid}: {result.get('status')} candidate={bool(result.get('candidate_usable'))}", flush=True)
    results = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line]
    candidate_rows = [row for row in results if row.get("status") == "completed"]
    summary = {"schema_version": "ua003e-minimal-candidate-summary-v1", "assigned": len(selected),
        "completed": len(results), "condition": config["condition"], "model": model,
        "model_digest": runtime.get("digest"), "prompt": config["prompt"],
        "nonempty_candidates": sum(isinstance(row.get("candidate"), str) and bool(row["candidate"].strip())
                                    for row in candidate_rows),
        "structural_candidates": sum(row.get("candidate_usable") is True for row in candidate_rows),
        "null_candidates": sum(row.get("candidate") is None for row in candidate_rows),
        "question_echoes": sum(row.get("validation_status") == "candidate_observation_question_echo" for row in candidate_rows),
        "valid_citation_candidates": sum(row.get("candidate_citations_valid") is True for row in candidate_rows),
        "provider_failures": sum(row.get("status") == "provider_failure" for row in results),
        "invalid_outputs": sum(row.get("status") == "invalid_output" for row in results),
        "exact_match_candidate_count": sum(row.get("exact_match") is True for row in candidate_rows),
        "mean_candidate_token_f1": (sum(float(row["token_f1"]) for row in candidate_rows
            if isinstance(row.get("token_f1"), (int, float))) /
            max(1, sum(isinstance(row.get("token_f1"), (int, float)) for row in candidate_rows))),
        "known_tokens": sum(int(row.get("total_tokens") or 0) for row in results),
        "token_usage_known_count": sum(isinstance(row.get("total_tokens"), int) for row in results),
        "mean_latency_seconds": (sum(float(row.get("latency_seconds", 0)) for row in results) / max(1, len(results))),
        "by_question_type": {category: {"n": sum(str(row.get("case_type", "")).split("/", 1)[0] == category
            for row in selected), "structural_candidates": sum(row.get("candidate_usable") is True
            and str(row.get("case_type", "")).split("/", 1)[0] == category for row in candidate_rows)}
            for category in ("bridge", "comparison")}}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def rescore_minimal_candidate_diagnostic(primary_ledger: Path, assignments_ledger: Path,
                                         output_dir: Path) -> dict[str, Any]:
    """Offline structural/citation scoring of preserved minimal-contract responses."""
    primary = {str(row["question_id"]): row for row in
        (json.loads(line) for line in primary_ledger.read_text(encoding="utf-8").splitlines() if line)}
    raw_rows = [json.loads(line) for line in assignments_ledger.read_text(encoding="utf-8").splitlines() if line]
    output_dir.mkdir(parents=True, exist_ok=True)
    scored: list[dict[str, Any]] = []
    for raw_row in raw_rows:
        qid = str(raw_row.get("question_id", ""))
        primary_row = primary.get(qid)
        row = dict(raw_row)
        if primary_row is None:
            row.update({"candidate_usable": False, "candidate_status": "missing_question_record",
                        "exact_match": None, "token_f1": None})
            scored.append(row)
            continue
        context = _context(primary_row)
        aliases = tuple(context.aliases.aliases)
        output_value: dict[str, Any] | None = None
        raw_output = raw_row.get("raw_model_output")
        if isinstance(raw_output, str) and raw_output:
            try:
                envelope = json.loads(raw_output)
                content = envelope.get("message", {}).get("content") if isinstance(envelope, dict) else None
                parsed = json.loads(content) if isinstance(content, str) else None
                if isinstance(parsed, dict):
                    output_value = parsed
            except (TypeError, ValueError, json.JSONDecodeError):
                output_value = None
        if output_value is None:
            row.update({"candidate_usable": False, "candidate_status": "invalid_or_unavailable_response",
                        "exact_match": None, "token_f1": None,
                        "offline_scoring_version": "ua003e-minimal-candidate-scoring-v2"})
            scored.append(row)
            continue
        candidate = output_value.get("candidate")
        citations_raw = output_value.get("citation_ids", [])
        citations = [value for value in citations_raw if isinstance(value, str)] \
            if isinstance(citations_raw, list) else []
        question = str(primary_row["question"])
        candidate_status = structural_candidate_status(candidate, question, aliases)
        usable = candidate_status == "structurally_valid"
        citation_valid = bool(citations) and all(value in set(aliases) for value in citations)
        references = primary_row.get("reference_answers")
        exact = None
        f1 = None
        if usable and isinstance(candidate, str) and isinstance(references, list) and references:
            exact = any(normalize_answer(candidate) == normalize_answer(str(reference)) for reference in references)
            f1 = max(token_f1(candidate, str(reference)) for reference in references)
        row.update({"question": question, "candidate": candidate,
            "candidate_citations": citations, "candidate_usable": usable,
            "candidate_status": candidate_status, "candidate_citations_valid": citation_valid,
            "exact_match": exact, "token_f1": f1,
            "reference_answers": references, "case_type": primary_row.get("case_type"),
            "offline_scoring_version": "ua003e-minimal-candidate-scoring-v2"})
        scored.append(row)
    if len(scored) != len(raw_rows):
        raise AssertionError("Offline scoring changed assignment count")
    score_path = output_dir / "scored_assignments-v2.jsonl"
    score_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in scored),
                          encoding="utf-8")
    statuses = Counter(str(row.get("candidate_status")) for row in scored)
    structural = [row for row in scored if row.get("candidate_usable") is True]
    references = [row for row in structural if isinstance(row.get("exact_match"), bool)]
    summary = {"schema_version": "ua003e-minimal-candidate-rescore-summary-v2",
        "assignments": len(scored), "candidate_statuses": dict(sorted(statuses.items())),
        "structural_candidates": len(structural), "candidate_em": sum(row["exact_match"] is True for row in references) / len(references) if references else None,
        "candidate_em_denominator": len(references),
        "all_assignment_em_yield": sum(row.get("exact_match") is True for row in scored) / len(scored) if scored else None,
        "mean_candidate_token_f1": statistics.fmean(float(row["token_f1"]) for row in structural
            if isinstance(row.get("token_f1"), (int, float))) if any(isinstance(row.get("token_f1"), (int, float)) for row in structural) else None,
        "token_f1_denominator": sum(isinstance(row.get("token_f1"), (int, float)) for row in structural),
        "inference_performed": False, "raw_assignments_preserved": True,
        "scoring_version": "ua003e-minimal-candidate-scoring-v2"}
    (output_dir / "summary-v2.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def summarise_minimal_candidate_comparison(historical_scored_ledger: Path, minimal_ledger: Path,
                                           output_path: Path, *, bootstrap_seed: int = 37003,
                                           bootstrap_resamples: int = 2000) -> dict[str, Any]:
    """Paired offline A/C2 versus minimal candidate comparison on matched questions."""
    historical = [json.loads(line) for line in historical_scored_ledger.read_text(encoding="utf-8").splitlines() if line]
    minimal = [json.loads(line) for line in minimal_ledger.read_text(encoding="utf-8").splitlines() if line]
    historical_by = {(str(row["condition"]), str(row["question_id"])): row for row in historical}
    minimal_by = {str(row["question_id"]): row for row in minimal}
    common = sorted({qid for _, qid in historical_by} & set(minimal_by))
    if len(common) != 24 or not all((condition, qid) in historical_by
                                    for condition in ("A", "C2") for qid in common):
        raise ValueError("Expected 24 matched A, C2 and minimal question records")

    def normalized(condition: str, qid: str) -> dict[str, Any]:
        row = historical_by[(condition, qid)] if condition != "MINIMAL" else minimal_by[qid]
        question = str(row.get("question", ""))
        candidate = row.get("candidate")
        aliases = row.get("visible_aliases", [])
        structural = is_structural_candidate(candidate, question,
            tuple(item for item in aliases if isinstance(item, str)) if isinstance(aliases, list) else ())
        return {"candidate": candidate if isinstance(candidate, str) else None,
            "structural": structural, "exact": bool(row.get("exact_match")) if structural else False,
            "candidate_status": (str(row.get("candidate_status")) if condition == "MINIMAL" else
                "question_echo" if isinstance(candidate, str) and normalize_answer(candidate) == normalize_answer(question) else
                "bare_evidence_alias" if isinstance(candidate, str) and isinstance(aliases, list)
                    and candidate.strip() in {item for item in aliases if isinstance(item, str)} else
                "structurally_valid" if structural else "null_or_unavailable"),
            "f1": float(row["token_f1"]) if structural and isinstance(row.get("token_f1"), (int, float)) else None,
            "citation_valid": bool(row.get("candidate_citations_valid")) if structural else False,
            "case_type": str(row.get("case_type") or minimal_by.get(qid, {}).get("case_type", "unknown")),
            "tokens": row.get("total_tokens"), "latency": row.get("latency_seconds"),
            "status": row.get("status")}

    conditions = {condition: [normalized(condition, qid) for qid in common]
                  for condition in ("A", "C2", "MINIMAL")}
    summaries: dict[str, Any] = {}
    for name, records in conditions.items():
        structurals = [row for row in records if row["structural"]]
        summaries[name] = {"n": len(records), "nonempty_candidates": sum(
            isinstance(row["candidate"], str) and bool(row["candidate"].strip()) for row in records),
            "structural_candidates": len(structurals), "structural_rate": len(structurals) / len(records),
            "question_echoes": sum(row["candidate_status"] == "question_echo" for row in records),
            "bare_evidence_aliases": sum(row["candidate_status"] == "bare_evidence_alias" for row in records),
            "null_candidates": sum(row["candidate"] is None for row in records),
            "valid_citation_candidates": sum(row["citation_valid"] for row in structurals),
            "candidate_exact_match_yield": sum(row["exact"] for row in records) / len(records),
            "structural_candidate_em": sum(row["exact"] for row in structurals) / len(structurals)
                if structurals else None,
            "structural_candidate_mean_token_f1": sum(row["f1"] for row in structurals
                if isinstance(row["f1"], (int, float))) / max(1, sum(isinstance(row["f1"], (int, float))
                for row in structurals)),
            "f1_denominator": sum(isinstance(row["f1"], (int, float)) for row in structurals),
            "provider_failures": sum(row["status"] == "provider_failure" for row in records),
            "invalid_outputs": sum(row["status"] == "invalid_output" for row in records),
            "known_tokens": sum(int(row["tokens"] or 0) for row in records),
            "token_usage_known": sum(isinstance(row["tokens"], int) for row in records),
            "mean_latency_seconds": sum(float(row["latency"] or 0) for row in records) / len(records),
            "by_question_type": {category: {"n": sum(row["case_type"].split("/", 1)[0] == category for row in records),
                "structural_candidates": sum(row["structural"] and row["case_type"].split("/", 1)[0] == category
                                             for row in records)} for category in ("bridge", "comparison")}}
    import random
    rng = random.Random(bootstrap_seed)
    paired: dict[str, Any] = {}
    for other in ("A", "C2"):
        diffs: dict[str, list[float]] = {"structural_availability": [],
            "candidate_exact_match_yield": [], "candidate_token_f1_yield": []}
        left, right = conditions["MINIMAL"], conditions[other]
        point = {}
        for metric in diffs:
            def value(row: Mapping[str, Any]) -> float:
                if metric == "structural_availability":
                    return float(row["structural"])
                if metric == "candidate_exact_match_yield":
                    return float(row["exact"])
                return float(row["f1"] or 0.0)
            values = [value(a) - value(b) for a, b in zip(left, right, strict=True)]
            point[metric] = sum(values) / len(values)
            for _ in range(bootstrap_resamples):
                indexes = [rng.randrange(len(common)) for _ in common]
                diffs[metric].append(sum(values[index] for index in indexes) / len(indexes))
        paired[f"MINIMAL-minus-{other}"] = {metric: {"paired_n": len(common), "difference": point[metric],
            "question_bootstrap_95pct": [_linear_percentile(diffs[metric], .025),
                                         _linear_percentile(diffs[metric], .975)]}
            for metric in diffs}
    result = {"schema_version": "ua003e-minimal-comparison-scoring-v1", "paired_questions": len(common),
        "by_condition": summaries, "paired_comparisons": {"seed": bootstrap_seed,
            "resamples": bootstrap_resamples, "unit": "question", "comparisons": paired},
        "accepted_answer_comparison": "not applicable: minimal condition has no action or acceptance field",
        "semantic_correctness_assessed": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
