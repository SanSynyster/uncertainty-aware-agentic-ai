"""Persist local-model experiment results and construct blinded review exports."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import tempfile
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .local_llm_evaluation import (
    ACQUISITION_FEASIBILITY_METRIC_SCHEMA_VERSION,
    PROTOCOL_PATH,
    _canonical_id,
    load_protocol,
    run_acquisition_feasibility,
    run_paired_local_model,
)
from .provenance import git_commit_sha, git_worktree_dirty

ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = ROOT / "evaluations" / "local_llm_runs"
RUN_RESULT_FILENAME = "raw_result.json"
PACKET_DIRECTORY = "reviewer_packet"
PACKET_FILENAME = "claim_review.json"
ANSWER_KEY_FILENAME = "answer_key.json"
MANIFEST_FILENAME = "run_manifest.json"


class BlindedExportError(RuntimeError):
    """A defensible blinded packet could not be constructed from recorded visibility."""


_TRANSACTION_LABEL = re.compile(r"\bT-\d+\b")


def _opaque_case_alias() -> str:
    """Generate an opaque case alias without encoding case or arm order."""
    return f"case-{secrets.token_hex(16)}"


def _reviewer_question(question: str, alias: str) -> str:
    """Redact transaction labels while preserving all other question text."""
    return _TRANSACTION_LABEL.sub(alias, question)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _json_bytes(value: Any) -> bytes:
    def validate(item: Any, active: set[int]) -> None:
        if item is None or isinstance(item, (str, bool, int)):
            return
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("non-finite floats are not strict JSON values")
            return
        if isinstance(item, dict):
            identity = id(item)
            if identity in active:
                raise ValueError("circular mapping is not a strict JSON value")
            active.add(identity)
            try:
                if any(not isinstance(key, str) for key in item):
                    raise TypeError("strict JSON object keys must be strings")
                for child in item.values():
                    validate(child, active)
            finally:
                active.remove(identity)
            return
        if isinstance(item, (list, tuple)):
            identity = id(item)
            if identity in active:
                raise ValueError("circular sequence is not a strict JSON value")
            active.add(identity)
            try:
                for child in item:
                    validate(child, active)
            finally:
                active.remove(identity)
            return
        raise TypeError(f"{type(item).__name__} is not a strict JSON value")

    validate(value, set())
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _atomic_write(path: Path, payload: bytes, *, mode: int = 0o600) -> None:
    """Write within a newly-created run directory and atomically replace the target."""
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        temp_path.unlink(missing_ok=True)
        raise


def _write_json(path: Path, value: Any) -> str:
    payload = _json_bytes(value)
    _atomic_write(path, payload)
    return hashlib.sha256(payload).hexdigest()


def _git_commit_sha() -> str:
    return git_commit_sha(ROOT)


def _git_worktree_dirty() -> bool | None:
    """Return only a dirty bit; never persist Git status paths or contents."""
    return git_worktree_dirty(ROOT)


def _new_run_directory(runs_root: Path, started_at: str) -> tuple[str, Path]:
    runs_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    timestamp = started_at.replace(":", "").replace("-", "")
    for _ in range(8):
        run_id = f"{timestamp}_{secrets.token_hex(8)}"
        run_dir = runs_root / run_id
        try:
            run_dir.mkdir(mode=0o700, exist_ok=False)
        except FileExistsError:
            continue
        return run_id, run_dir
    raise FileExistsError("unable to allocate a unique local pilot run directory")


def _protocol_provenance(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = load_protocol(protocol_path)
    actual_hash = hashlib.sha256(Path(protocol_path).read_bytes()).hexdigest()
    return protocol, {
        "protocol_id": protocol["protocol_id"],
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": actual_hash,
    }


def _evidence_by_id(protocol: dict[str, Any]) -> dict[str, dict[str, str]]:
    records: dict[str, dict[str, str]] = {}
    for case in protocol["cases"]:
        for evidence in case["evidence"]:
            canonical = _canonical_id(case, evidence["record_key"])
            if canonical in records:
                raise BlindedExportError("canonical evidence identifier is duplicated in experiment protocol")
            records[canonical] = {"record_key": evidence["record_key"], "text": evidence["text"]}
    return records


def _claim_identity(claim: dict[str, Any]) -> tuple[str, frozenset[str]]:
    text = claim.get("text")
    citations = claim.get("canonical_evidence_ids")
    if not isinstance(text, str) or not isinstance(citations, (list, tuple)):
        raise BlindedExportError("claim text or citations are missing or malformed")
    if any(not isinstance(value, str) for value in citations):
        raise BlindedExportError("claim contains a malformed evidence identifier")
    # Citation order and repeated references do not change identity. The packet
    # still preserves the original citation sequence and duplicates.
    return text, frozenset(citations)


def _arm_reasoning_calls(arm: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract calls from acquisition-round rows, skipping trailing retrievals.

    Completed output is identified by fields written only after the reasoner
    returned. Failed provider attempts are identified by their post-call error
    marker and pre-inference-rejection flag. The initial empty visibility tuple
    in every acquisition row is never used to decide whether a call occurred.
    """
    rounds = arm.get("rounds")
    if not isinstance(rounds, list):
        raise BlindedExportError("arm is missing recorded reasoning-call provenance")
    calls: list[dict[str, Any]] = []
    for round_index, round_row in enumerate(rounds):
        if not isinstance(round_row, dict):
            raise BlindedExportError("malformed reasoning round in result")
        completed_output = "provider_finish_reason" in round_row or "actual_prompt_tokens" in round_row
        failed_attempt = (
            round_row.get("possible_provider_context_overflow_or_truncation") is True
            and round_row.get("pre_inference_prompt_budget_rejected") is not True
        )
        if not completed_output and not failed_attempt:
            continue
        if completed_output and round_row.get("invalid_model_output_failure"):
            status = "invalid_or_truncated_output"
        elif completed_output:
            status = "valid_output"
        elif round_row.get("generation_limit_truncated") or round_row.get("invalid_model_output_failure"):
            status = "invalid_or_truncated_output"
        else:
            status = "provider_failure"
        if completed_output:
            visibility_field = "model_visible_evidence_ids"
            visibility_provenance = "model_visible_evidence_ids_after_completed_reasoning_call"
        elif status == "invalid_or_truncated_output":
            visibility_field = "prompt_evidence_candidate_ids"
            visibility_provenance = "serialized_prompt_ids_for_invalid_or_truncated_model_response"
        else:
            # The provider request was attempted, but transport failure does
            # not prove the host model received the serialized prompt.
            visibility_field = None
            visibility_provenance = "provider_request_attempted_delivery_unconfirmed"
        visible = round_row.get(visibility_field) if visibility_field else []
        claims = round_row.get("claims", [])
        if not isinstance(visible, (list, tuple)) or any(not isinstance(item, str) for item in visible):
            raise BlindedExportError("reasoning call lacks recorded visibility evidence identifiers")
        if not isinstance(claims, (list, tuple)) or any(not isinstance(claim, dict) for claim in claims):
            raise BlindedExportError("malformed model claims in reasoning round")
        calls.append({
            "selected_reasoning_round": round_row.get("round", round_index + 1),
            "visibility_provenance": visibility_provenance,
            "visibility_ids": set(visible),
            "visibility_ids_ordered": list(visible),
            "claims": list(claims) if completed_output else [],
            "model_output_status": status,
            "completed_output": completed_output,
            "round_row": round_row,
        })
    provider_calls = arm.get("provider_http_calls")
    if not isinstance(provider_calls, int) or isinstance(provider_calls, bool) or provider_calls < 0:
        raise BlindedExportError("arm lacks a valid recorded provider request count")
    if len(calls) != provider_calls:
        raise BlindedExportError("recorded reasoning-call provenance does not match provider request count")
    if not calls and provider_calls == 0:
        return [{
            "selected_reasoning_round": None,
            "visibility_provenance": "no_reasoning_call_recorded",
            "visibility_ids": set(),
            "visibility_ids_ordered": [],
            "claims": [],
            "model_output_status": "no_reasoning_call",
            "completed_output": False,
            "round_row": None,
        }]
    return calls


def _assert_complete_paired_result(result: dict[str, Any], protocol: dict[str, Any]) -> None:
    expected_cases = {
        case["case_id"]: case for case in protocol["cases"]
        if case.get("fixture_type") == "comparative_quality"
    }
    pairs = result.get("cases")
    if not isinstance(pairs, list) or len(pairs) != len(expected_cases) or len(expected_cases) != 6:
        raise RuntimeError("completed pilot must contain exactly six comparative-quality cases")
    seen: set[str] = set()
    for pair in pairs:
        if not isinstance(pair, dict):
            raise RuntimeError("completed pilot contains a malformed paired case")
        case_id = pair.get("case_id")
        if not isinstance(case_id, str) or case_id not in expected_cases or case_id in seen:
            raise RuntimeError("completed pilot case set does not match the six frozen cases")
        if pair.get("fixture_type") != "comparative_quality":
            raise RuntimeError("completed pilot contains a non-comparative fixture")
        seen.add(case_id)
        if pair.get("expected_decision") != expected_cases[case_id].get("expected_decision"):
            raise RuntimeError("completed pilot contains a changed expected outcome")
        for name, rounds in (("single_pass", 1), ("iterative", 2)):
            arm = pair.get(name)
            if not isinstance(arm, dict) or arm.get("max_acquisition_rounds") != rounds:
                raise RuntimeError("completed pilot is missing a correctly configured paired arm")
    if seen != set(expected_cases):
        raise RuntimeError("completed pilot case set is incomplete")


def _available_result_counts(result: Any) -> tuple[int | None, int | None, dict[str, int | None]]:
    cases = result.get("cases") if isinstance(result, dict) else None
    pairs = cases if isinstance(cases, list) else []
    arms = [arm for pair in pairs if isinstance(pair, dict)
            for name in ("single_pass", "iterative")
            if isinstance((arm := pair.get(name)), dict)]
    call_counts = [arm.get("provider_http_calls") for arm in arms]
    valid_counts = [value for value in call_counts
                    if isinstance(value, int) and not isinstance(value, bool) and value >= 0]
    counts = {
        "total": sum(valid_counts) if arms and len(valid_counts) == len(arms) else None,
        "known_arm_total": sum(valid_counts) if valid_counts else None,
        "arms_with_recorded_count": len(valid_counts),
        "arms_observed": len(arms),
    }
    return (len(pairs) if isinstance(cases, list) else None,
            len(arms) if isinstance(cases, list) else None, counts)


def build_blinded_review_artifacts(
    result: dict[str, Any], protocol: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create an allowlisted reviewer packet and separate scoring key.

    Evidence is joined from the experiment protocol only by IDs explicitly
    recorded as visible in the exact reasoning round associated with claims.
    """
    if not isinstance(result, dict) or not isinstance(result.get("cases"), list):
        raise BlindedExportError("result has no paired case records")
    by_case = {case["case_id"]: case for case in protocol["cases"]}
    evidence = _evidence_by_id(protocol)
    packet_items: list[dict[str, Any]] = []
    key_items: list[dict[str, Any]] = []
    case_aliases: dict[str, str] = {}
    question_alias_mappings: list[dict[str, Any]] = []

    for pair in result["cases"]:
        if not isinstance(pair, dict) or pair.get("case_id") not in by_case:
            raise BlindedExportError("result case does not map to an experiment protocol case")
        case = by_case[pair["case_id"]]
        case_id = pair["case_id"]
        if case_id not in case_aliases:
            alias = _opaque_case_alias()
            case_aliases[case_id] = alias
            identifiers = sorted(set(_TRANSACTION_LABEL.findall(case["question"])))
            question_alias_mappings.append({
                "opaque_case_id": alias,
                "case_id": case_id,
                "original_question": case["question"],
                "identifier_aliases": {identifier: alias for identifier in identifiers},
            })
        opaque_case_id = case_aliases[case_id]
        for arm_name in ("single_pass", "iterative"):
            arm = pair.get(arm_name)
            if not isinstance(arm, dict):
                raise BlindedExportError(f"result is missing {arm_name} arm")
            top_claims = arm.get("claims")
            if not isinstance(top_claims, list) or any(not isinstance(claim, dict) for claim in top_claims):
                raise BlindedExportError("arm has malformed final claim records")
            call_records = _arm_reasoning_calls(arm)
            top_signature = Counter(_claim_identity(claim) for claim in top_claims)
            if top_claims:
                matching_call = None
                for call in reversed(call_records):
                    if not call["completed_output"]:
                        continue
                    if Counter(_claim_identity(claim) for claim in call["claims"]) == top_signature:
                        matching_call = call
                        break
                if matching_call is None:
                    raise BlindedExportError("final claims do not match any completed reasoning-call record")

            for call in call_records:
                call_visible = call["visibility_ids"]
                opaque_arm_id = uuid.uuid4().hex
                item_id = uuid.uuid4().hex
                visible_order = call["visibility_ids_ordered"]
                evidence_aliases = {canonical: f"E{index + 1}-{secrets.token_hex(3)}"
                                    for index, canonical in enumerate(visible_order)}
                visible_evidence = []
                for canonical in visible_order:
                    content = evidence.get(canonical)
                    if content is None:
                        raise BlindedExportError("recorded visible evidence ID is absent from the experiment protocol")
                    visible_evidence.append({"evidence_id": evidence_aliases[canonical],
                                             "text": content["text"]})

                blinded_claims = []
                for claim in call["claims"]:
                    text, _identity = _claim_identity(claim)
                    citation_ids = claim["canonical_evidence_ids"]
                    if not set(citation_ids) <= call_visible:
                        raise BlindedExportError("claim cites evidence not recorded as visible to its reasoning call")
                    # Unknown references are an error, never silently dropped.
                    if any(canonical not in evidence for canonical in citation_ids):
                        raise BlindedExportError("claim cites an unknown evidence identifier")
                    blinded_claims.append({
                        "text": text,
                        "cited_evidence_ids": [evidence_aliases[cid] for cid in citation_ids],
                    })

                last_call = call is call_records[-1]
                final_model_decision = (
                    arm.get("proposed_decision")
                    if last_call and call["completed_output"]
                    and arm.get("termination_reason") in {"decision_act", "decision_defer", "decision_escalate"}
                    else None
                )
                item = {
                    "review_item_id": item_id,
                    "opaque_case_id": opaque_case_id,
                    "opaque_arm_id": opaque_arm_id,
                    "question": _reviewer_question(case["question"], opaque_case_id),
                    "model_output_status": call["model_output_status"],
                    "model_decision": final_model_decision,
                    "claims": blinded_claims,
                    "visible_evidence": visible_evidence,
                }
                if not blinded_claims:
                    item["review_status"] = "no_claim_submitted"
                packet_items.append(item)

                key_items.append({
                    "review_item_id": item_id,
                    "opaque_case_id": opaque_case_id,
                    "opaque_arm_id": opaque_arm_id,
                    "case_id": case["case_id"],
                    "arm": arm_name,
                    "selected_reasoning_round": call["selected_reasoning_round"],
                    "is_last_reasoning_call": last_call,
                    "visibility_provenance": call["visibility_provenance"],
                    "model_output_status": call["model_output_status"],
                    "expected_decision": pair.get("expected_decision"),
                    "proposed_decision": arm.get("proposed_decision") if final_model_decision is not None else None,
                    "controller_final_decision": arm.get("controller_final_decision"),
                    "decision_correct": arm.get("decision_correct"),
                    "full_case_correctness": arm.get("full_case_correctness"),
                    "visible_evidence_justification": arm.get("visible_evidence_justification"),
                    "correctness_justification_class": arm.get("correctness_justification_class"),
                    "termination_reason": arm.get("termination_reason"),
                    "termination_class": arm.get("termination_class"),
                    "canonical_visible_evidence_ids": sorted(call_visible),
                    "canonical_evidence_id_by_opaque_id": {alias: canonical for canonical, alias in evidence_aliases.items()},
                })

    secrets.SystemRandom().shuffle(packet_items)

    packet = {"packet_schema_version": 1, "items": packet_items}
    answer_key = {
        "answer_key_schema_version": 1,
        "question_alias_mappings": question_alias_mappings,
        "items": key_items,
    }
    return packet, answer_key


def _provenance(result: dict[str, Any], protocol: dict[str, Any], protocol_meta: dict[str, Any],
                run_id: str, started_at: str, commit_sha: str, worktree_dirty: bool | None) -> dict[str, Any]:
    cases = result.get("cases") if isinstance(result, dict) else None
    pairs = cases if isinstance(cases, list) else []
    case_count, arm_count, request_counts = _available_result_counts(result)
    effective = [{"case_id": pair.get("case_id"), arm_name: pair[arm_name].get("effective_configuration")}
                 for pair in pairs if isinstance(pair, dict)
                 for arm_name in ("single_pass", "iterative")
                 if isinstance(pair.get(arm_name), dict)]
    model = result.get("model", {}) if isinstance(result, dict) else {}
    return {
        "run_id": run_id,
        "started_at_utc": started_at,
        "completed_at_utc": None,
        "status": "running",
        "git_commit_sha": commit_sha,
        "git_worktree_dirty": worktree_dirty,
        **protocol_meta,
        "model_name": model.get("id", protocol["model_configuration"].get("expected_model")),
        "model_digest": model.get("digest", protocol["model_configuration"].get("expected_digest")),
        "runtime_configuration": protocol["model_configuration"],
        "effective_runtime_configuration_by_arm": effective,
        "case_count": case_count,
        "arm_count": arm_count,
        "inference_request_counts": request_counts,
        "output_artifact_sha256": {},
    }


def persist_paired_local_model(protocol_path: Path = PROTOCOL_PATH) -> Path:
    """Run the configured API and persist raw, blinded, and key artifacts locally.

    For development tests, monkeypatch this module's ``run_paired_local_model``
    with a fake callable. No network access is performed by this wrapper itself;
    only the delegated live API performs its configured metadata and inference
    requests.
    """
    started_at = _utc_now()
    protocol, protocol_meta = _protocol_provenance(Path(protocol_path))
    commit_sha = _git_commit_sha()
    worktree_dirty = _git_worktree_dirty()
    run_id, run_dir = _new_run_directory(RUNS_ROOT, started_at)
    manifest = {
        "run_id": run_id, "started_at_utc": started_at, "completed_at_utc": None,
        "status": "running", "git_commit_sha": commit_sha,
        "git_worktree_dirty": worktree_dirty,
        **protocol_meta,
        "model_name": protocol["model_configuration"]["expected_model"],
        "model_digest": protocol["model_configuration"].get("expected_digest"),
        "runtime_configuration": protocol["model_configuration"],
        "effective_runtime_configuration_by_arm": [],
        "case_count": None, "arm_count": None,
        "inference_request_counts": {"total": None, "known_arm_total": None,
                                     "arms_with_recorded_count": 0, "arms_observed": 0},
        "output_artifact_sha256": {},
    }
    _write_json(run_dir / MANIFEST_FILENAME, manifest)
    try:
        result = run_paired_local_model(
            protocol_path=Path(protocol_path),
            expected_digest=protocol["model_configuration"].get("expected_digest"),
        )
        if not isinstance(result, dict):
            raise TypeError("paired runner returned a non-object result")
        try:
            raw_hash = _write_json(run_dir / RUN_RESULT_FILENAME, result)
        except (TypeError, ValueError) as serialization_error:
            try:
                diagnostic = repr(result)
            except Exception as repr_error:  # pragma: no cover - hostile __repr__ fallback
                diagnostic = f"<repr failed: {type(repr_error).__name__}>"
            complete_diagnostic_bytes = diagnostic.encode("utf-8", errors="replace")
            diagnostic_truncated = len(complete_diagnostic_bytes) > 65536
            diagnostic_bytes = complete_diagnostic_bytes[:65536]
            diagnostic = diagnostic_bytes.decode("utf-8", errors="ignore")
            fallback = {
                "preservation_status": "diagnostic_only_not_lossless",
                "complete_scientific_result": False,
                "source_type": f"{type(result).__module__}.{type(result).__qualname__}",
                "serialization_error": f"{type(serialization_error).__name__}: {serialization_error}"[:1024],
                "diagnostic_truncated": diagnostic_truncated,
                "bounded_repr": diagnostic,
            }
            fallback_hash = _write_json(run_dir / "raw_result_diagnostic.json", fallback)
            case_count, arm_count, request_counts = _available_result_counts(result)
            manifest["case_count"] = case_count
            manifest["arm_count"] = arm_count
            manifest["inference_request_counts"] = request_counts
            manifest["raw_result_preservation"] = "diagnostic_only_not_lossless"
            manifest["output_artifact_sha256"]["raw_result_diagnostic.json"] = fallback_hash
            raise RuntimeError("runner result was not strict-JSON serializable; diagnostic only was preserved") from serialization_error
        manifest["output_artifact_sha256"][RUN_RESULT_FILENAME] = raw_hash
        artifact_hashes = manifest["output_artifact_sha256"]
        manifest.update(_provenance(result, protocol, protocol_meta, run_id, started_at, commit_sha, worktree_dirty))
        manifest["output_artifact_sha256"] = artifact_hashes
        manifest["raw_result_preservation"] = "complete_strict_json"

        returned_model = result.get("model")
        if (result.get("protocol_id") != protocol_meta["protocol_id"]
                or result.get("protocol_sha256") != hashlib.sha256(Path(protocol_path).read_bytes()).hexdigest()
                or not isinstance(returned_model, dict)
                or returned_model.get("id") != protocol["model_configuration"]["expected_model"]
                or not isinstance(returned_model.get("digest"), str)
                or (protocol["model_configuration"].get("expected_digest") is not None
                    and returned_model.get("digest") != protocol["model_configuration"].get("expected_digest"))):
            raise RuntimeError("runner result provenance does not match the selected protocol and model")

        _assert_complete_paired_result(result, protocol)
        packet, answer_key = build_blinded_review_artifacts(result, protocol)
        packet_dir = run_dir / PACKET_DIRECTORY
        packet_dir.mkdir(mode=0o700, exist_ok=False)
        packet_hash = _write_json(packet_dir / PACKET_FILENAME, packet)
        answer_hash = _write_json(run_dir / ANSWER_KEY_FILENAME, answer_key)
        manifest["output_artifact_sha256"][f"{PACKET_DIRECTORY}/{PACKET_FILENAME}"] = packet_hash
        manifest["output_artifact_sha256"][ANSWER_KEY_FILENAME] = answer_hash
        manifest["status"] = "completed"
        manifest["completed_at_utc"] = _utc_now()
        _write_json(run_dir / MANIFEST_FILENAME, manifest)
        return run_dir
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["completed_at_utc"] = _utc_now()
        manifest["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        _write_json(run_dir / MANIFEST_FILENAME, manifest)
        raise


def persist_acquisition_feasibility(protocol_path: Path = PROTOCOL_PATH) -> Path:
    """Persist the acquisition-feasibility run locally without a blinded export."""
    from .local_llm_evaluation import (
        ACQUISITION_PROTOCOL_PATH,
        run_acquisition_dry_run,
    )
    preflight = run_acquisition_dry_run()
    if not preflight["dry_run_passed"]:
        raise RuntimeError("acquisition feasibility offline preflight failed")
    started_at = _utc_now()
    commit_sha = _git_commit_sha()
    dirty = _git_worktree_dirty()
    run_id, run_dir = _new_run_directory(RUNS_ROOT / "acquisition_feasibility", started_at)
    manifest = {
        "run_id": run_id, "started_at_utc": started_at, "completed_at_utc": None,
        "status": "running", "git_commit_sha": commit_sha, "git_worktree_dirty": dirty,
        "feasibility_metric_schema_version": ACQUISITION_FEASIBILITY_METRIC_SCHEMA_VERSION,
        "acquisition_protocol_file": ACQUISITION_PROTOCOL_PATH.name,
        "acquisition_protocol_sha256": preflight.get(
            "acquisition_protocol_sha256",
            hashlib.sha256(ACQUISITION_PROTOCOL_PATH.read_bytes()).hexdigest(),
        ),
        "parent_protocol_file": PROTOCOL_PATH.name,
        "parent_protocol_sha256": hashlib.sha256(Path(protocol_path).read_bytes()).hexdigest(),
        "model_name": load_protocol(protocol_path)["model_configuration"]["expected_model"],
        "model_digest": load_protocol(protocol_path)["model_configuration"].get("expected_digest"),
        "runtime_configuration": load_protocol(protocol_path)["model_configuration"],
        "prompt_version": preflight["prompt_version"],
        "prompt_template_sha256": preflight["prompt_template_sha256"],
        "stage_b_rubric_path": preflight["stage_b_rubric_path"],
        "stage_b_rubric_version": preflight["stage_b_rubric_version"],
        "stage_b_rubric_sha256": preflight["stage_b_rubric_sha256"],
        "case_count": 6, "treatment_arm_count": 6,
        "historical_baseline_reproduction_count": 0,
        "generation_request_count": None, "artifact_sha256": {},
    }
    _write_json(run_dir / MANIFEST_FILENAME, manifest)
    try:
        result = run_acquisition_feasibility(
            expected_digest=load_protocol(protocol_path)["model_configuration"].get("expected_digest"),
            protocol_path=protocol_path,
        )
        raw_hash = _write_json(run_dir / RUN_RESULT_FILENAME, result)
        manifest["artifact_sha256"][RUN_RESULT_FILENAME] = raw_hash
        manifest["generation_request_count"] = result.get("generation_request_count")
        returned_model = result.get("model")
        if isinstance(returned_model, dict):
            manifest["model_name"] = returned_model.get("id", manifest["model_name"])
            manifest["model_digest"] = returned_model.get("digest")
            manifest["ollama_server_version"] = returned_model.get("ollama_server_version")
        gate_passed = result.get("feasibility_gate", {}).get("passed")
        manifest["status"] = ("stopped_no_go" if result.get("execution_status") == "stopped_no_go" else
                              "completed_go" if gate_passed is True else
                              "completed_no_go" if gate_passed is False else
                              "completed_pending_review")
        manifest["execution_status"] = result.get("execution_status")
        manifest["feasibility_gate"] = result.get("feasibility_gate")
        manifest["completed_at_utc"] = _utc_now()
        _write_json(run_dir / MANIFEST_FILENAME, manifest)
        return run_dir
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["failure"] = f"{type(exc).__name__}: {exc}"[:2048]
        manifest["completed_at_utc"] = _utc_now()
        _write_json(run_dir / MANIFEST_FILENAME, manifest)
        raise
