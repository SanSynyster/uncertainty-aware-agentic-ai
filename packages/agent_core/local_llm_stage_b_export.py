"""Create a minimal, offline Stage B blinded request-assessment packet.

The exporter reads one frozen acquisition run and the approved v5 protocol. It
has no provider/network dependency and never invokes the experiment runner.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import local_llm_blinded_reexport as redaction
from .local_llm_evaluation import (
    ACQUISITION_PROTOCOL_PATH,
    PROTOCOL_PATH,
    STAGE_B_RUBRIC_PATH,
    _canonical_id,
    load_acquisition_protocol,
    load_protocol,
    validate_protocol,
)

EXPORT_VERSION = "stage-b-request-assessment-v1"
RUN_ROOT = Path(__file__).resolve().parents[2] / "evaluations" / "local_llm_runs" / "acquisition_feasibility"
RUBRIC_PATH = STAGE_B_RUBRIC_PATH


class StageBExportError(RuntimeError):
    """A safe, trace-grounded blinded Stage B packet cannot be constructed."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False) + "\n").encode("utf-8")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _opaque_alpha_token(length: int = 24) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    return "".join(secrets.choice(alphabet) for _ in range(length))


def _fresh_transaction_aliases(labels: set[str]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    used: set[str] = set()
    for label in sorted(labels):
        while True:
            candidate = f"reference-{_opaque_alpha_token()}"
            if candidate not in used:
                break
        aliases[label] = candidate
        used.add(candidate)
    return aliases


def _fresh_assessment_id(existing: set[str]) -> str:
    while True:
        value = f"assessment-{secrets.token_hex(16)}"
        if value not in existing:
            return value


def _transaction_labels(texts: list[str]) -> set[str]:
    """Find explicit and contextually clear numeric transaction labels."""
    labels: set[str] = set()
    for text in texts:
        for match in redaction._LABEL.finditer(text):
            labels.add(f"T-{match.group(1)}")
        for match in redaction._BARE_ID.finditer(text):
            before = text[max(0, match.start() - 48):match.start()]
            after = text[match.end():min(len(text), match.end() + 48)]
            identifier_context = bool(
                redaction._IDENTIFIER_CONTEXT_BEFORE.search(before)
                or redaction._IDENTIFIER_CONTEXT_AFTER.search(after)
                or redaction._IDENTIFIER_CURRENCY_CONTEXT.search(before[-48:])
            )
            numeric_context = bool(
                redaction._CURRENCY_PREFIX.search(before[-16:])
                or redaction._MEASUREMENT_UNIT_AFTER.match(after)
            )
            if identifier_context and not numeric_context:
                labels.add(f"T-{match.group('number')}")
    return labels


def _redact(text: str, aliases: dict[str, str]) -> str:
    try:
        return redaction._redact_text(text, aliases)
    except (redaction.BlindedReexportError, TypeError) as exc:
        raise StageBExportError("review text could not be safely redacted") from exc


def _contains_forbidden_identity(packet: dict[str, Any], protocol: dict[str, Any],
                                 acquisition: dict[str, Any]) -> bool:
    forbidden = {str(case["case_id"]).casefold() for case in protocol["cases"]}
    forbidden.update(str(value).casefold() for value in acquisition.get("primary_targets", []))
    optional = acquisition.get("optional_target")
    if isinstance(optional, str):
        forbidden.add(optional.casefold())
    for role in acquisition.get("case_roles", []):
        forbidden.update(str(value).casefold() for value in role.get("useful_target_record_keys", []))
    for value in redaction._walk_strings(packet):
        folded = value.casefold()
        if redaction._LABEL.search(value):
            return True
        if any(re.search(rf"(?<![a-z0-9]){re.escape(identity)}(?![a-z0-9])", folded)
               for identity in forbidden):
            return True
    return False


def _validate_sources(
    run_dir: Path, *, protocol_path: Path = PROTOCOL_PATH,
    acquisition_protocol_path: Path = ACQUISITION_PROTOCOL_PATH,
    rubric_path: Path = RUBRIC_PATH,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, str]]:
    if not run_dir.is_dir():
        raise StageBExportError("source run directory is unavailable")
    manifest_bytes = (run_dir / "run_manifest.json").read_bytes()
    raw_bytes = (run_dir / "raw_result.json").read_bytes()
    manifest_hash, raw_hash = _sha256(manifest_bytes), _sha256(raw_bytes)
    rubric_bytes = Path(rubric_path).read_bytes()
    rubric_hash = _sha256(rubric_bytes)
    try:
        manifest = json.loads(manifest_bytes)
        raw = json.loads(raw_bytes)
        rubric = rubric_bytes.decode("utf-8")
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise StageBExportError("frozen source contains malformed JSON or rubric text") from exc
    if (manifest.get("run_id") != run_dir.name
            or manifest.get("status") not in {"completed_go", "completed_no_go", "completed_pending_review"}
            or manifest.get("execution_status") != "completed"
            or manifest.get("failure") is not None
            or raw.get("execution_status") != "completed"
            or raw.get("inference_performed") is not True
            or manifest.get("artifact_sha256", {}).get("raw_result.json") != raw_hash
            or manifest.get("generation_request_count") != raw.get("generation_request_count")
            or not isinstance(raw.get("generation_request_count"), int)
            or raw["generation_request_count"] < 0
            or raw.get("acquisition_protocol_sha256") != manifest.get("acquisition_protocol_sha256")
            or raw.get("parent_protocol_sha256") != manifest.get("parent_protocol_sha256")
            or raw.get("prompt_template_sha256") != manifest.get("prompt_template_sha256")
            or manifest.get("stage_b_rubric_sha256") != rubric_hash):
        raise StageBExportError("run completion, provenance, or authorized request-budget validation failed")
    if manifest.get("protocol_deviations") or raw.get("protocol_deviations"):
        raise StageBExportError("source run records protocol deviations")
    baseline = raw.get("baseline_reproduction")
    if (not isinstance(baseline, dict)
            or (baseline.get("passed") is not True and baseline.get("skipped") is not True)
            or (baseline.get("passed") is True and (
                not isinstance(baseline.get("checks"), dict) or not baseline["checks"]
                or not all(value is True for value in baseline["checks"].values())
            ))):
        raise StageBExportError("historical baseline metadata is malformed or failed")
    protocol = load_protocol(Path(protocol_path))
    validation = validate_protocol(protocol, Path(protocol_path))
    _verify_protocol_identities(manifest, raw, Path(protocol_path), Path(acquisition_protocol_path))
    if not validation["dry_run_passed"]:
        raise StageBExportError("parent experiment protocol failed validation")
    expected_cases = {case["case_id"] for case in protocol["cases"]
                      if case.get("fixture_type") == "comparative_quality"}
    case_results = raw.get("case_results")
    if not isinstance(case_results, list) or len(case_results) != len(expected_cases) \
            or {row.get("result", {}).get("case_id") for row in case_results
                if isinstance(row, dict) and isinstance(row.get("result"), dict)} != expected_cases:
        raise StageBExportError("completed run does not contain exactly the frozen treatment cases")
    if (not isinstance(manifest.get("model_name"), str)
            or not isinstance(manifest.get("model_digest"), str)
            or not isinstance(manifest.get("runtime_configuration", manifest.get("approved_runtime_configuration")), dict)
            or manifest.get("stage_b_rubric_sha256") != rubric_hash):
        raise StageBExportError("recorded model, runtime, or rubric provenance is incomplete")
    for row in case_results:
        result = row["result"]
        if result.get("configuration_capture_complete") is not True \
                or result.get("configuration_missing_fields") not in ([], None):
            raise StageBExportError("one or more treatment runtime configurations were incompletely captured")
    load_acquisition_protocol(Path(acquisition_protocol_path))
    if "stage-b-request-appropriateness-v1" not in rubric:
        raise StageBExportError("Stage B rubric identity mismatch")
    return manifest, raw, protocol, {
        "run_manifest.json": manifest_hash,
        "raw_result.json": raw_hash,
        "stage_b_rubric": rubric_hash,
    }


def _verify_protocol_identities(
    manifest: dict[str, Any], raw: dict[str, Any],
    parent_protocol_path: Path, acquisition_protocol_path: Path,
) -> None:
    identities = (
        ("parent", parent_protocol_path, "parent_protocol_sha256"),
        ("acquisition", acquisition_protocol_path, "acquisition_protocol_sha256"),
    )
    for label, path, key in identities:
        actual = _sha256(path.read_bytes())
        if actual != manifest.get(key) or actual != raw.get(key):
            raise StageBExportError(f"{label} protocol content does not match run provenance")


def build_stage_b_packet(
    raw: dict[str, Any], protocol: dict[str, Any], acquisition: dict[str, Any],
    *, assessment_ids: dict[str, str], transaction_aliases_by_case: dict[str, dict[str, str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build packet and restricted mapping deterministically from supplied mappings."""
    case_rows = raw.get("case_results")
    if not isinstance(case_rows, list):
        raise StageBExportError("case results are missing or malformed")
    cases = {case.get("case_id"): case for case in protocol.get("cases", []) if isinstance(case, dict)}
    comparative_ids = {case["case_id"] for case in cases.values()
                       if case.get("fixture_type") == "comparative_quality"}
    if len(case_rows) != len(comparative_ids):
        raise StageBExportError("source does not contain exactly the frozen treatment cases")
    source_by_case: dict[str, dict[str, Any]] = {}
    for row in case_rows:
        if not isinstance(row, dict) or not isinstance(row.get("result"), dict):
            raise StageBExportError("treatment source row is incomplete")
        result = row["result"]
        case_id = result.get("case_id")
        if case_id not in comparative_ids or case_id in source_by_case:
            raise StageBExportError("treatment source case identity is missing, duplicate, or unexpected")
        source_by_case[case_id] = result
    if set(source_by_case) != comparative_ids:
        raise StageBExportError("one or more frozen treatment cases are missing")

    packet_items: list[dict[str, Any]] = []
    restricted_items: dict[str, Any] = {}
    for case_id in comparative_ids:
        case = cases[case_id]
        result = source_by_case[case_id]
        rounds = result.get("rounds")
        if not isinstance(rounds, list) or not rounds or not isinstance(rounds[0], dict):
            raise StageBExportError("first reasoning-call trace is missing")
        call = rounds[0]
        proposal = call.get("model_proposal")
        request_values = call.get("requested_evidence")
        # Only a completed first reasoning call that actually proposed acquisition
        # and emitted one parsed request is assessable under the frozen rubric.
        if proposal != "ACQUIRE_INFORMATION":
            if request_values not in (None, [], ()):
                raise StageBExportError("request text is inconsistent with the recorded model proposal")
            continue
        if call.get("reasoning_status") != "completed" or call.get("attempted") is not True \
                or call.get("completed") is not True:
            continue
        if (not isinstance(request_values, list) or len(request_values) != 1
                or not isinstance(request_values[0], str) or not request_values[0].strip()):
            raise StageBExportError("completed acquisition proposal has no single exact request string")
        request = request_values[0]
        visible = call.get("model_visible_evidence_ids")
        alias_rows = call.get("reasoning_alias_map")
        if not isinstance(visible, list) or not visible or not all(isinstance(v, str) for v in visible):
            raise StageBExportError("request call lacks recorded model-visible evidence")
        if not isinstance(alias_rows, list) or not alias_rows:
            raise StageBExportError("request call lacks evidence visibility provenance")
        alias_map: list[tuple[str, str]] = []
        for pair in alias_rows:
            if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(v, str) for v in pair):
                raise StageBExportError("reasoning alias provenance is malformed")
            alias_map.append((pair[0], pair[1]))
        if [canonical for _, canonical in alias_map] != visible or len({a for a, _ in alias_map}) != len(alias_map):
            raise StageBExportError("visible evidence and reasoning-call alias provenance disagree")
        evidence_by_key: dict[str, str] = {}
        for evidence in case.get("evidence", []):
            if not isinstance(evidence, dict) or not isinstance(evidence.get("record_key"), str) \
                    or not isinstance(evidence.get("text"), str) or evidence["record_key"] in evidence_by_key:
                raise StageBExportError("approved case evidence is malformed or duplicated")
            evidence_by_key[evidence["record_key"]] = evidence["text"]
        key_by_canonical = {_canonical_id(case, key): key for key in evidence_by_key}
        if set(visible) - set(key_by_canonical):
            raise StageBExportError("reasoning call visibility references evidence outside its frozen case")
        visible_texts = [evidence_by_key[key_by_canonical[canonical]] for _, canonical in alias_map]
        question = case.get("question")
        if not isinstance(question, str) or not question.strip():
            raise StageBExportError("frozen case question is missing")

        known_labels = _transaction_labels([question, *visible_texts])
        case_aliases = transaction_aliases_by_case.get(case_id)
        if not isinstance(case_aliases, dict) or set(case_aliases) != known_labels:
            raise StageBExportError("restricted transaction aliases do not exactly cover visible source text")
        redacted_question = _redact(question, case_aliases)
        redacted_evidence = [_redact(text, case_aliases) for text in visible_texts]
        # This single approved transformation changes only transaction labels;
        # the exact source request remains in the frozen raw result artifact.
        redacted_request = _redact(request, case_aliases)
        assessment_id = assessment_ids.get(f"{case_id}|round:1")
        if not isinstance(assessment_id, str) or not re.fullmatch(r"assessment-[0-9a-f]{32}", assessment_id):
            raise StageBExportError("opaque assessment identifier is missing or malformed")
        item = {
            "assessment_id": assessment_id,
            "question": redacted_question,
            "visible_evidence": [{"text": text} for text in redacted_evidence],
            "requested_evidence": redacted_request,
        }
        packet_items.append(item)
        restricted_items[assessment_id] = {
            "case_id": case_id,
            "round_number": call.get("round"),
            "reasoning_status": call.get("reasoning_status"),
            "model_visible_evidence_ids": list(visible),
            "reasoning_alias_map": alias_map,
            "transaction_aliases": case_aliases,
            "raw_request_sha256": _sha256(request.encode("utf-8")),
            "request_trace_field": "rounds[0].requested_evidence[0]",
        }
    if len({item["assessment_id"] for item in packet_items}) != len(packet_items):
        raise StageBExportError("assessment IDs are duplicated")
    packet_items.sort(key=lambda item: item["assessment_id"])
    packet = {"items": packet_items}
    if _contains_forbidden_identity(packet, protocol, acquisition):
        raise StageBExportError("review packet leakage audit found an original identifier")
    # Ensure no contextual numeric transaction identifier remains after redaction.
    for text in redaction._walk_strings(packet):
        try:
            if redaction._redact_text(text, {}, fail_ambiguous=False) != text:
                raise StageBExportError("review packet contains an unresolved transaction identifier")
        except redaction.BlindedReexportError as exc:
            raise StageBExportError("review packet contains an unresolved transaction identifier") from exc
    return packet, {"items": restricted_items}


def _write_private(path: Path, payload: bytes) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=".stage-b-", dir=path.parent)
    temp = Path(temp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
        temp.unlink()
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        temp.unlink(missing_ok=True)
        raise


def export_stage_b_packet(
    source_run: str | Path, output_parent: str | Path = RUN_ROOT, *,
    protocol_path: Path = PROTOCOL_PATH,
    acquisition_protocol_path: Path = ACQUISITION_PROTOCOL_PATH,
    rubric_path: Path = RUBRIC_PATH,
) -> dict[str, Any]:
    """Export the frozen run into a new private reviewer packet and owner mapping."""
    run_dir = Path(source_run).resolve()
    manifest, raw, protocol, source_hashes = _validate_sources(
        run_dir, protocol_path=protocol_path,
        acquisition_protocol_path=acquisition_protocol_path, rubric_path=rubric_path,
    )
    acquisition = load_acquisition_protocol(acquisition_protocol_path)
    if Path(output_parent).resolve() == run_dir or run_dir in Path(output_parent).resolve().parents:
        raise StageBExportError("export destination must be separate from frozen source artifacts")
    parent = Path(output_parent).resolve()
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if parent.stat().st_mode & 0o077:
        raise StageBExportError("export parent directory is accessible to group or other users")
    staging = Path(tempfile.mkdtemp(prefix=".stage-b-staging-", dir=parent))
    os.chmod(staging, 0o700)
    try:
        reviewer_dir = staging / "reviewer_packet"
        restricted_dir = staging / "restricted_owner"
        reviewer_dir.mkdir(mode=0o700)
        restricted_dir.mkdir(mode=0o700)
        assessment_ids: dict[str, str] = {}
        labels_by_case: dict[str, set[str]] = {}
        all_labels: set[str] = set()
        protocol_cases = {c["case_id"]: c for c in protocol["cases"]}
        for row in raw["case_results"]:
            result = row["result"]
            cid = result["case_id"]
            call = result.get("rounds", [{}])[0]
            if call.get("model_proposal") != "ACQUIRE_INFORMATION" \
                    or call.get("reasoning_status") != "completed":
                continue
            case = protocol_cases[cid]
            request_values = call.get("requested_evidence")
            if (not isinstance(request_values, list) or len(request_values) != 1
                    or not isinstance(request_values[0], str) or not request_values[0].strip()):
                raise StageBExportError("completed acquisition proposal has no single exact request string")
            visible = call.get("model_visible_evidence_ids", [])
            if not isinstance(visible, list):
                raise StageBExportError("request call visibility provenance is malformed")
            by_id = {_canonical_id(case, record["record_key"]): record["text"] for record in case["evidence"]}
            request = request_values[0]
            texts = [case["question"], *(by_id[value] for value in visible if value in by_id), request]
            labels = _transaction_labels(texts)
            labels_by_case[cid] = labels
            all_labels.update(labels)
        used_assessment_ids: set[str] = set()
        for cid in labels_by_case:
            assessment_ids[f"{cid}|round:1"] = _fresh_assessment_id(used_assessment_ids)
            used_assessment_ids.add(assessment_ids[f"{cid}|round:1"])
        global_aliases = _fresh_transaction_aliases(all_labels)
        transaction_aliases = {
            cid: {label: global_aliases[label] for label in labels}
            for cid, labels in labels_by_case.items()
        }
        packet, mapping = build_stage_b_packet(
            raw, protocol, acquisition, assessment_ids=assessment_ids,
            transaction_aliases_by_case=transaction_aliases,
        )
        packet_bytes = _json_bytes(packet)
        packet_hash = _sha256(packet_bytes)
        mapping_value = {
            "export_version": EXPORT_VERSION,
            "source_run_id": manifest["run_id"],
            "source_git_commit_sha": manifest["git_commit_sha"],
            "source_artifact_sha256": source_hashes,
            "acquisition_protocol_sha256": manifest.get("acquisition_protocol_sha256"),
            "parent_protocol_sha256": manifest.get("parent_protocol_sha256"),
            "rubric_sha256": manifest.get("stage_b_rubric_sha256"),
            "exported_at_utc": _utc_now(),
            "reviewer_packet_sha256": packet_hash,
            **mapping,
        }
        mapping_bytes = _json_bytes(mapping_value)
        report_value = {
            "export_version": EXPORT_VERSION,
            "source_artifact_sha256": source_hashes,
            "stage_b_rubric_sha256": manifest.get("stage_b_rubric_sha256"),
            "reviewer_packet_sha256": packet_hash,
            "restricted_mapping_sha256": _sha256(mapping_bytes),
            "assessment_item_count": len(packet["items"]),
            "allowlist_passed": True,
            "hidden_identity_leakage_audit_passed": True,
            "transaction_label_leakage_audit_passed": True,
            "visible_evidence_provenance_audit_passed": True,
            "post_request_evidence_excluded": True,
            "source_artifacts_unchanged": True,
        }
        report_bytes = _json_bytes(report_value)
        _write_private(reviewer_dir / "assessment.json", packet_bytes)
        _write_private(restricted_dir / "mapping.json", mapping_bytes)
        # Re-read and independently validate the serialized reviewer artifact.
        serialized_packet = json.loads((reviewer_dir / "assessment.json").read_bytes())
        if serialized_packet != packet or _contains_forbidden_identity(serialized_packet, protocol, acquisition):
            raise StageBExportError("serialized reviewer packet failed its final leakage audit")
        for text in redaction._walk_strings(serialized_packet):
            if redaction._redact_text(text, {}, fail_ambiguous=False) != text:
                raise StageBExportError("serialized packet contains unresolved transaction identifiers")
        current_json_hashes = {
            name: _sha256((run_dir / name).read_bytes())
            for name in source_hashes if name.endswith(".json")
        }
        expected_json_hashes = {
            name: value for name, value in source_hashes.items() if name.endswith(".json")
        }
        if current_json_hashes != expected_json_hashes:
            raise StageBExportError("frozen source artifacts changed during export")
        _write_private(staging / "export_verification.json", report_bytes)
        # Output directory name is random and does not carry run, case, or outcome identity.
        destination = parent / f"stage-b-review-v1-{secrets.token_hex(12)}"
        redaction._rename_directory_noreplace(staging, destination)
        return {
            "reviewer_packet_path": destination / "reviewer_packet" / "assessment.json",
            "reviewer_packet_sha256": packet_hash,
            "restricted_mapping_path": destination / "restricted_owner" / "mapping.json",
            "restricted_mapping_sha256": _sha256(mapping_bytes),
            "assessment_item_count": len(packet["items"]),
            "verification_report_path": destination / "export_verification.json",
            "export_directory": destination,
        }
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
