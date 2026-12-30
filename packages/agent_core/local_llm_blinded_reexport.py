"""Create a separately versioned, identifier-redacted review export.

This module operates only on persisted run artifacts. It has no provider or
network dependencies and never invokes the experiment runner.
"""
from __future__ import annotations

import ctypes
import errno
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

from .local_llm_evaluation import (
    HISTORICAL_PROTOCOL_SHA256,
    PROTOCOL_PATH,
    _canonical_id,
    _protocol_integrity,
    load_protocol,
)


class BlindedReexportError(RuntimeError):
    """Source artifacts cannot support a faithful blinded re-export."""


SOURCE_FILES = (
    "raw_result.json",
    "run_manifest.json",
    "reviewer_packet/claim_review.json",
    "answer_key.json",
)
REEXPORT_DIRECTORY = "redacted_review_reexport_v1"
_HYPHEN = r"\-\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
_LABEL = re.compile(rf"(?<![A-Za-z0-9])T(?:[{_HYPHEN}])?(\d{{3,}})(?!\d)", re.IGNORECASE)
_BARE_ID = re.compile(r"(?<![A-Za-z0-9])(?P<number>\d{3,})(?!\d)")
_MEASUREMENT_UNIT_AFTER = re.compile(
    r"^\s*(?:%|percent(?:age)?\b|basis points?\b|years?\b|months?\b|days?\b|hours?\b|"
    r"minutes?\b|seconds?\b|kg\b|g\b|mg\b|lb\b|lbs\b|cm\b|mm\b|km\b|miles?\b|"
    r"meters?\b|liters?\b|ml\b|dollars?\b|euros?\b|pounds?\b|shares?\b|units?\b|"
    r"participants?\b|subjects?\b|trials?\b|samples?\b|observations?\b|patients?\b|"
    r"records\b|transactions\b|cases\b)",
    re.IGNORECASE,
)
_CURRENCY_PREFIX = re.compile(r"(?:[$€£¥]\s*|\b(?:USD|EUR|GBP|JPY)\s*)$", re.IGNORECASE)
_IDENTIFIER_CURRENCY_CONTEXT = re.compile(
    r"(?:transaction|txn|record|invoice|case|reference|ref|transfer)\s*"
    r"(?:number|no\.?|#|id)?\s*[:#-]?\s*(?:[$€£¥]|USD|EUR|GBP|JPY)\s*$",
    re.IGNORECASE,
)
_IDENTIFIER_CONTEXT_BEFORE = re.compile(
    r"(?:transaction|txn|record|invoice|case|reference|ref|transfer)\s*"
    r"(?:number|no\.?|#|id)?\s*[:#-]?\s*$",
    re.IGNORECASE,
)
_IDENTIFIER_CONTEXT_AFTER = re.compile(
    r"^\s*(?:transaction|txn|record|invoice|case|reference|ref|transfer)\b",
    re.IGNORECASE,
)
_ITEM_FIELDS = {
    "review_item_id", "opaque_case_id", "opaque_arm_id", "question",
    "model_output_status", "evidence_visibility_status", "model_decision",
    "claims", "visible_evidence", "review_status",
}


def _load_approved_evidence() -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    protocol = load_protocol(PROTOCOL_PATH)
    valid, reason, actual_hash = _protocol_integrity(
        protocol, PROTOCOL_PATH, require_derived_fields=True,
    )
    if not valid or actual_hash != HISTORICAL_PROTOCOL_SHA256:
        raise BlindedReexportError(f"approved protocol integrity failed: {reason}")
    evidence: dict[str, dict[str, str]] = {}
    case_for_evidence: dict[str, str] = {}
    for case in protocol["cases"]:
        for row in case["evidence"]:
            canonical = _canonical_id(case, row["record_key"])
            evidence[canonical] = {"case_id": case["case_id"], "text": row["text"]}
            case_for_evidence[canonical] = case["case_id"]
    return evidence, case_for_evidence


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BlindedReexportError(f"invalid source artifact: {path.name}") from exc


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False) + "\n").encode("utf-8")


def _atomic_exclusive_write(path: Path, payload: bytes, mode: int) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=".export-", dir=path.parent)
    temp = Path(temp_name)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # Target is inside a freshly-created export directory and must not exist.
        os.link(temp, path)
        temp.unlink()
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        temp.unlink(missing_ok=True)
        raise


def _rename_directory_noreplace(source: Path, destination: Path) -> None:
    """Atomically publish a directory without replacing any existing path."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = libc.renameat2
    except (AttributeError, OSError):
        renameat2 = None
    if renameat2 is not None:
        renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                              ctypes.c_char_p, ctypes.c_uint)
        renameat2.restype = ctypes.c_int
        result = renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), 1)
        if result == 0:
            return
        error = ctypes.get_errno()
        if error not in (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP):
            if error == errno.EEXIST:
                raise FileExistsError(destination)
            raise OSError(error, os.strerror(error), str(destination))
    if destination.exists():
        raise FileExistsError(destination)
    os.rename(source, destination)


def _git_sha(repo: Path) -> str:
    from .provenance import git_commit_sha
    return git_commit_sha(repo)


def _walk_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _walk_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_strings(child)


def _canonical_label(value: str) -> str | None:
    match = _LABEL.fullmatch(value)
    return f"T-{match.group(1)}" if match else None


def _redact_text(text: str, aliases: dict[str, str], *, fail_ambiguous: bool = True) -> str:
    """Redact explicit labels and contextually clear bare identifier forms."""
    canonical_aliases: dict[str, str] = {}
    for label, alias in aliases.items():
        canonical = _canonical_label(label)
        if canonical is None:
            raise BlindedReexportError("restricted identifier mapping contains malformed labels")
        canonical_aliases[canonical] = alias

    replacements: list[tuple[int, int, str]] = []
    explicit_spans = []
    for match in _LABEL.finditer(text):
        canonical = f"T-{match.group(1)}"
        if canonical not in canonical_aliases:
            raise BlindedReexportError("review text contains an unmapped transaction identifier")
        replacements.append((match.start(), match.end(), canonical_aliases[canonical]))
        explicit_spans.append((match.start(), match.end()))
    suffix_aliases = {label[2:]: alias for label, alias in canonical_aliases.items()}
    for match in _BARE_ID.finditer(text):
        if any(start < match.end() and match.start() < end for start, end in explicit_spans):
            continue
        number = match.group("number")
        alias = suffix_aliases.get(number)
        before = text[max(0, match.start() - 48):match.start()]
        after = text[match.end():min(len(text), match.end() + 48)]
        identifier_context = bool(_IDENTIFIER_CONTEXT_BEFORE.search(before) or
                                  _IDENTIFIER_CONTEXT_AFTER.search(after))
        # Only immediately adjacent units or currency marks count as numeric
        # context. Earlier measurements in the sentence cannot mask an ID.
        numeric_context = bool(_CURRENCY_PREFIX.search(before[-16:]) or
                               _MEASUREMENT_UNIT_AFTER.match(after))
        identifier_currency_context = bool(_IDENTIFIER_CURRENCY_CONTEXT.search(before[-48:]))
        identifier_context = identifier_context or identifier_currency_context
        if identifier_context and numeric_context:
            raise BlindedReexportError("identifier and measurement contexts conflict")
        if alias is None:
            if identifier_context and not numeric_context:
                raise BlindedReexportError("contextual transaction identifier is absent from restricted mapping")
            continue
        if identifier_context and not numeric_context:
            replacements.append((match.start(), match.end(), alias))
        if numeric_context:
            continue
        if not identifier_context and fail_ambiguous:
            raise BlindedReexportError("bare number may be an unmarked transaction identifier")
    redacted = text
    for start, end, value in sorted(replacements, reverse=True):
        redacted = redacted[:start] + value + redacted[end:]
    return redacted
def _assert_packet_shape(packet: Any, key_items: dict[str, dict[str, Any]]) -> None:
    if not isinstance(packet, dict) or set(packet) != {"items", "packet_schema_version"}:
        raise BlindedReexportError("source reviewer packet has unexpected top-level fields")
    if not isinstance(packet["items"], list):
        raise BlindedReexportError("source reviewer packet items are malformed")
    seen: set[str] = set()
    for item in packet["items"]:
        if not isinstance(item, dict) or not set(item) <= _ITEM_FIELDS:
            raise BlindedReexportError("source reviewer item has unreviewed fields")
        item_id = item.get("review_item_id")
        if not isinstance(item_id, str) or item_id in seen or item_id not in key_items:
            raise BlindedReexportError("review item identity is missing or inconsistent")
        seen.add(item_id)
        if item.get("opaque_case_id") != key_items[item_id].get("opaque_case_id") or \
                item.get("opaque_arm_id") != key_items[item_id].get("opaque_arm_id"):
            raise BlindedReexportError("review item does not match restricted item mapping")
        if not isinstance(item.get("question"), str) or not isinstance(item.get("claims"), list) \
                or not isinstance(item.get("visible_evidence"), list):
            raise BlindedReexportError("review item lacks required content")
        evidence_ids = []
        for evidence in item["visible_evidence"]:
            if not isinstance(evidence, dict) or set(evidence) != {"evidence_id", "text"} \
                    or not all(isinstance(evidence.get(k), str) for k in ("evidence_id", "text")):
                raise BlindedReexportError("visible evidence record is malformed")
            evidence_ids.append(evidence["evidence_id"])
        if len(evidence_ids) != len(set(evidence_ids)):
            raise BlindedReexportError("visible evidence identifiers are duplicated")
        mapping = key_items[item_id].get("canonical_evidence_id_by_opaque_id")
        if not isinstance(mapping, dict) or set(mapping) != set(evidence_ids):
            raise BlindedReexportError("visible evidence does not match recorded call visibility")
        visible = key_items[item_id].get("canonical_visible_evidence_ids")
        if not isinstance(visible, list) or set(mapping.values()) != set(visible):
            raise BlindedReexportError("restricted visibility provenance is inconsistent")
        for claim in item["claims"]:
            if not isinstance(claim, dict) or set(claim) != {"text", "cited_evidence_ids"} \
                    or not isinstance(claim.get("text"), str) \
                    or not isinstance(claim.get("cited_evidence_ids"), list):
                raise BlindedReexportError("claim record is malformed")
            if any(cid not in mapping for cid in claim["cited_evidence_ids"]):
                raise BlindedReexportError("claim cites evidence absent from its recorded prompt")
    if seen != set(key_items):
        raise BlindedReexportError("review packet and restricted key item sets differ")


def _verify_recorded_prompt_visibility(raw: dict[str, Any], packet: dict[str, Any],
                                       key_items: dict[str, dict[str, Any]],
                                       aliases: dict[str, str]) -> None:
    raw_cases = raw.get("cases")
    if not isinstance(raw_cases, list):
        raise BlindedReexportError("raw result case records are malformed")
    pairs = {pair.get("case_id"): pair for pair in raw_cases if isinstance(pair, dict)}
    if len(pairs) != len(raw_cases):
        raise BlindedReexportError("raw result contains duplicate or malformed case records")
    protocol_evidence, evidence_case = _load_approved_evidence()
    packet_by_id = {item["review_item_id"]: item for item in packet["items"]}
    grouped: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
    for item_id, key in key_items.items():
        group_key = (key.get("case_id"), key.get("arm"))
        grouped.setdefault(group_key, []).append((item_id, key))

    for (case_id, arm_name), indexed_keys in grouped.items():
        pair = pairs.get(case_id)
        arm = pair.get(arm_name) if isinstance(pair, dict) else None
        if not isinstance(arm, dict) or not isinstance(arm.get("rounds"), list):
            raise BlindedReexportError("raw result lacks the recorded reasoning call")
        calls = []
        for index, row in enumerate(arm["rounds"]):
            if not isinstance(row, dict):
                raise BlindedReexportError("raw reasoning round is malformed")
            completed = "provider_finish_reason" in row or "actual_prompt_tokens" in row
            failed_attempt = (
                row.get("possible_provider_context_overflow_or_truncation") is True
                and row.get("pre_inference_prompt_budget_rejected") is not True
            )
            if not completed and not failed_attempt:
                continue
            if completed:
                status = "invalid_or_truncated_output" if row.get("invalid_model_output_failure") else "valid_output"
                visibility_field = "model_visible_evidence_ids"
                provenance = "model_visible_evidence_ids_after_completed_reasoning_call"
            elif row.get("generation_limit_truncated") or row.get("invalid_model_output_failure"):
                status = "invalid_or_truncated_output"
                visibility_field = "prompt_evidence_candidate_ids"
                provenance = "serialized_prompt_ids_for_invalid_or_truncated_model_response"
            else:
                status = "provider_failure"
                visibility_field = None
                provenance = "provider_request_attempted_delivery_unconfirmed"
            visible_ids = row.get(visibility_field, []) if visibility_field else []
            claims = row.get("claims", []) if completed else []
            if not isinstance(visible_ids, list) or any(not isinstance(value, str) for value in visible_ids):
                raise BlindedReexportError("raw reasoning call lacks visibility identifiers")
            if not isinstance(claims, list) or any(not isinstance(claim, dict) for claim in claims):
                raise BlindedReexportError("raw reasoning call has malformed claims")
            calls.append({
                "round": row.get("round", index + 1), "status": status,
                "provenance": provenance, "visible_ids": visible_ids,
                "claims": claims,
            })
        recorded_count = arm.get("provider_http_calls")
        if not isinstance(recorded_count, int) or isinstance(recorded_count, bool) or recorded_count != len(calls):
            raise BlindedReexportError("reasoning-call records disagree with provider request count")
        expected_count = len(calls) if calls else 1
        if len(indexed_keys) != expected_count:
            raise BlindedReexportError("answer key does not represent every reasoning call")
        indexed_keys.sort(key=lambda item: item[1].get("selected_reasoning_round") or 0)
        if not calls:
            calls = [{"round": None, "status": "no_reasoning_call",
                      "provenance": "no_reasoning_call_recorded", "visible_ids": [], "claims": []}]

        for call_index, ((item_id, key), call) in enumerate(zip(indexed_keys, calls)):
            item = packet_by_id[item_id]
            if key.get("selected_reasoning_round") != call["round"] or \
                    key.get("is_last_reasoning_call") is not (call_index == len(calls) - 1):
                raise BlindedReexportError("selected reasoning-call identity is inconsistent")
            if key.get("visibility_provenance") != call["provenance"]:
                raise BlindedReexportError("reasoning-call visibility provenance is inconsistent")
            if key.get("model_output_status") != call["status"] or \
                    item.get("model_output_status") != call["status"]:
                raise BlindedReexportError("reasoning-call status is inconsistent")
            if item.get("evidence_visibility_status") is not None and \
                    item.get("evidence_visibility_status") != _visibility_label(call["provenance"]):
                raise BlindedReexportError("reviewer visibility label is inconsistent")
            if set(call["visible_ids"]) != set(key.get("canonical_visible_evidence_ids", [])):
                raise BlindedReexportError("answer key visibility differs from the recorded model request")

            opaque_to_canonical = key["canonical_evidence_id_by_opaque_id"]
            if len(set(opaque_to_canonical.values())) != len(opaque_to_canonical) or \
                    set(opaque_to_canonical.values()) != set(call["visible_ids"]):
                raise BlindedReexportError("review evidence differs from the recorded model request")
            for evidence in item["visible_evidence"]:
                canonical = opaque_to_canonical[evidence["evidence_id"]]
                protocol_row = protocol_evidence.get(canonical)
                if protocol_row is None or evidence_case[canonical] != case_id:
                    raise BlindedReexportError("review evidence is not part of this case's approved prompt")
                expected_text = _redact_text(protocol_row["text"], aliases)
                if evidence["text"] != expected_text:
                    raise BlindedReexportError("review evidence text differs from approved serialized content")

            canonical_to_opaque = {canonical: opaque for opaque, canonical in opaque_to_canonical.items()}
            expected_claims = []
            for claim in call["claims"]:
                text = claim.get("text")
                citations = claim.get("canonical_evidence_ids")
                if not isinstance(text, str) or not isinstance(citations, list) or \
                        any(citation not in canonical_to_opaque for citation in citations):
                    raise BlindedReexportError("recorded claim has missing or non-visible citations")
                expected_claims.append({
                    "text": _redact_text(text, aliases),
                    "cited_evidence_ids": [canonical_to_opaque[citation] for citation in citations],
                })
            if item["claims"] != expected_claims:
                raise BlindedReexportError("review claims or ordered citations differ from generating call")


def _visibility_label(provenance: str) -> str:
    return {
        "model_visible_evidence_ids_after_completed_reasoning_call": "confirmed_model_visible",
        "serialized_prompt_ids_for_invalid_or_truncated_model_response": "serialized_prompt_invalid_or_truncated_response",
        "provider_request_attempted_delivery_unconfirmed": "delivery_unconfirmed",
        "no_reasoning_call_recorded": "no_reasoning_call",
    }.get(provenance, "invalid_provenance")


def export_redacted_review(source_run: str | Path) -> Path:
    """Persist a new redacted reviewer packet and restricted mapping sidecar.

    Original run artifacts are opened read-only. Existing export directories
    cause failure; no original file is replaced.
    """
    run = Path(source_run).resolve()
    if not run.is_dir():
        raise BlindedReexportError("source run directory is unavailable")
    source_hashes = {name: _sha(run / name) for name in SOURCE_FILES}
    raw = _read_json(run / "raw_result.json")
    manifest = _read_json(run / "run_manifest.json")
    packet = _read_json(run / "reviewer_packet/claim_review.json")
    answer = _read_json(run / "answer_key.json")
    if manifest.get("run_id") != run.name or manifest.get("status") != "completed":
        raise BlindedReexportError("source run manifest identity or completion status is invalid")
    expected_hashes = manifest.get("output_artifact_sha256") if isinstance(manifest, dict) else None
    if not isinstance(expected_hashes, dict):
        raise BlindedReexportError("run manifest lacks original output artifact hashes")
    for name in ("raw_result.json", "reviewer_packet/claim_review.json", "answer_key.json"):
        if expected_hashes.get(name) != source_hashes[name]:
            raise BlindedReexportError(f"source artifact hash differs from original run manifest: {name}")
    key_items_list = answer.get("items") if isinstance(answer, dict) else None
    if not isinstance(key_items_list, list):
        raise BlindedReexportError("restricted answer key is malformed")
    key_items = {item.get("review_item_id"): item for item in key_items_list
                 if isinstance(item, dict) and isinstance(item.get("review_item_id"), str)}
    if len(key_items) != len(key_items_list):
        raise BlindedReexportError("restricted answer key contains duplicate or malformed items")
    _assert_packet_shape(packet, key_items)

    alias_mappings = answer.get("question_alias_mappings")
    if not isinstance(alias_mappings, list):
        raise BlindedReexportError("original question mapping is unavailable")
    questions: dict[str, str] = {}
    original_identifiers: set[str] = set()
    for entry in alias_mappings:
        if not isinstance(entry, dict) or not isinstance(entry.get("opaque_case_id"), str) \
                or not isinstance(entry.get("original_question"), str) \
                or not isinstance(entry.get("identifier_aliases"), dict):
            raise BlindedReexportError("original question mapping is malformed")
        case_alias = entry["opaque_case_id"]
        if case_alias in questions:
            raise BlindedReexportError("question mapping contains duplicate case aliases")
        questions[case_alias] = entry["original_question"]
        canonical_keys = {_canonical_label(label) for label in entry["identifier_aliases"]}
        if None in canonical_keys:
            raise BlindedReexportError("restricted identifier mapping contains malformed labels")
        original_identifiers.update(canonical_keys)
        question_probe = {label: f"ALIAS{chr(97 + index)}X"
                          for index, label in enumerate(sorted(canonical_keys))}
        redacted_probe = _redact_text(entry["original_question"], question_probe)
        question_labels = {label for label, alias in question_probe.items() if alias in redacted_probe}
        if question_labels != canonical_keys:
            raise BlindedReexportError("restricted question and identifier mapping disagree")
    if not original_identifiers:
        original_identifiers.update(f"T-{digits}" for text in _walk_strings(packet)
                                    for digits in _LABEL.findall(text))
    if not original_identifiers:
        raise BlindedReexportError("no transaction identifier mapping is available")
    if any(_canonical_label(label) != label for label in original_identifiers):
        raise BlindedReexportError("restricted identifier mapping contains malformed labels")

    # Confirm that the restricted original question is the one recorded in the
    # raw effective configuration for this case, not merely a sidecar rewrite.
    raw_cases = raw.get("cases") if isinstance(raw, dict) else None
    if not isinstance(raw_cases, list):
        raise BlindedReexportError("raw result lacks case records for question verification")
    raw_question_by_case: dict[str, str] = {}
    for pair in raw_cases:
        if not isinstance(pair, dict) or not isinstance(pair.get("case_id"), str):
            raise BlindedReexportError("raw result case records are malformed")
        for arm_name in ("single_pass", "iterative"):
            arm = pair.get(arm_name)
            config = arm.get("effective_configuration") if isinstance(arm, dict) else None
            question = config.get("question") if isinstance(config, dict) else None
            if isinstance(question, str):
                previous = raw_question_by_case.setdefault(pair["case_id"], question)
                if previous != question:
                    raise BlindedReexportError("paired arms have inconsistent recorded questions")
    for row in key_items.values():
        case_alias = row.get("opaque_case_id")
        case_id = row.get("case_id")
        if case_alias not in questions or raw_question_by_case.get(case_id) != questions[case_alias]:
            raise BlindedReexportError("restricted question does not match raw runtime provenance")

    labels_seen = {f"T-{digits}" for text in _walk_strings(packet) for digits in _LABEL.findall(text)}
    if not labels_seen <= original_identifiers:
        raise BlindedReexportError("review packet contains an unmapped transaction identifier")
    aliases = {}
    for label in sorted(original_identifiers):
        alias = f"ref-{secrets.token_hex(16)}"
        while _BARE_ID.search(alias):
            alias = f"ref-{secrets.token_hex(16)}"
        aliases[label] = alias
    if len(set(aliases.values())) != len(aliases):
        raise BlindedReexportError("random alias collision")

    redacted_items = []
    for source_item in packet["items"]:
        item = json.loads(json.dumps(source_item))
        case_id = item["opaque_case_id"]
        if case_id not in questions:
            raise BlindedReexportError("review item lacks its restricted original question")
        item["question"] = questions[case_id]
        def redact(text: str) -> str:
            return _redact_text(text, aliases)
        item["question"] = redact(item["question"])
        provenance = key_items[item["review_item_id"]].get("visibility_provenance")
        if provenance == "model_visible_evidence_ids_after_completed_reasoning_call":
            item["evidence_visibility_status"] = "confirmed_model_visible"
        elif provenance == "serialized_prompt_ids_for_invalid_or_truncated_model_response":
            item["evidence_visibility_status"] = "serialized_prompt_invalid_or_truncated_response"
        elif provenance == "provider_request_attempted_delivery_unconfirmed":
            item["evidence_visibility_status"] = "delivery_unconfirmed"
        elif provenance == "no_reasoning_call_recorded":
            item["evidence_visibility_status"] = "no_reasoning_call"
        else:
            raise BlindedReexportError("unknown evidence visibility provenance")
        if isinstance(item.get("model_decision"), str):
            item["model_decision"] = redact(item["model_decision"])
        for claim in item["claims"]:
            claim["text"] = redact(claim["text"])
        for evidence in item["visible_evidence"]:
            evidence["text"] = redact(evidence["text"])
        redacted_items.append(item)
    new_packet = {"packet_schema_version": 4, "items": redacted_items}
    if any(_LABEL.search(text) for text in _walk_strings(new_packet)):
        raise BlindedReexportError("transaction identifier remains in reviewer-facing export")
    for item in new_packet["items"]:
        content = [item.get("question"), item.get("model_decision")]
        content.extend(claim.get("text") for claim in item["claims"])
        content.extend(evidence.get("text") for evidence in item["visible_evidence"])
        for text in content:
            if isinstance(text, str) and _redact_text(text, aliases) != text:
                raise BlindedReexportError("contextually clear identifier remains in reviewer-facing export")
    if any(key in {"expected_decision", "decision_correct", "full_case_correctness",
                   "visible_evidence_justification", "correctness_justification_class"}
           for item in new_packet["items"] for key in item):
        raise BlindedReexportError("unblinded scoring field found in reviewer packet")

    # Reversibility check: each textual change is only a transaction-label substitution.
    source_by_id = {item["review_item_id"]: item for item in packet["items"]}
    for item in new_packet["items"]:
        src = source_by_id[item["review_item_id"]]
        for field in ("model_decision",):
            before, after = src.get(field), item.get(field)
            if isinstance(before, str) and isinstance(after, str) and \
                    _redact_text(before, aliases) != after:
                # Decisions did not exist in the first export's question remap path.
                raise BlindedReexportError("model decision was unexpectedly altered")
        for before, after in zip(src["claims"], item["claims"]):
            if _redact_text(before["text"], aliases) != after["text"]:
                raise BlindedReexportError("claim text changed beyond identifier redaction")
            if before["cited_evidence_ids"] != after["cited_evidence_ids"]:
                raise BlindedReexportError("claim citation relationship changed")
        for before, after in zip(src["visible_evidence"], item["visible_evidence"]):
            if before["evidence_id"] != after["evidence_id"] or \
                    _redact_text(before["text"], aliases) != after["text"]:
                raise BlindedReexportError("evidence content or identity changed unexpectedly")

    _verify_recorded_prompt_visibility(raw, new_packet, key_items, aliases)

    export_time = datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    export_root = run / REEXPORT_DIRECTORY
    lock_path = run / f".{REEXPORT_DIRECTORY}.lock"
    if export_root.exists():
        raise FileExistsError(export_root)
    stage = Path(tempfile.mkdtemp(prefix=".redacted-export-staging-", dir=run))
    os.chmod(stage, 0o700)
    reviewer_stage = stage / "reviewer_packet"
    restricted_stage = stage / "restricted_mapping"
    published = False
    lock_fd: int | None = None
    try:
        reviewer_stage.mkdir(mode=0o700)
        os.chmod(reviewer_stage, 0o700)
        restricted_stage.mkdir(mode=0o700)
        os.chmod(restricted_stage, 0o700)
        packet_payload = _json_bytes(new_packet)
        mapping = {
            "mapping_schema_version": 1,
            "source_run_id": manifest.get("run_id"),
            "exported_at_utc": export_time,
            "opaque_identifier_aliases": aliases,
            "opaque_case_original_questions": questions,
            "review_item_case_arm_mapping": {
                item_id: {"case_id": row.get("case_id"), "arm": row.get("arm"),
                         "opaque_case_id": row.get("opaque_case_id"),
                         "opaque_arm_id": row.get("opaque_arm_id")}
                for item_id, row in key_items.items()
            },
        }
        mapping_payload = _json_bytes(mapping)
        packet_hash = hashlib.sha256(packet_payload).hexdigest()
        mapping_hash = hashlib.sha256(mapping_payload).hexdigest()
        _atomic_exclusive_write(reviewer_stage / "claim_review.json", packet_payload, 0o600)
        _atomic_exclusive_write(restricted_stage / "redaction_mapping.json", mapping_payload, 0o600)
        metadata = {
            "export_version": "redacted-review-reexport-v1",
            "source_run_id": manifest.get("run_id"),
            "source_artifact_sha256": source_hashes,
            "exported_at_utc": export_time,
            "redaction_policy": "Replace each T-### token in reviewer-visible textual fields with one random per-token ref alias; retain model claims, citations, evidence and call status; include no scoring or expected outcome fields.",
            "corrected_packet_sha256": packet_hash,
            "restricted_mapping_sha256": mapping_hash,
            "git_commit_sha": _git_sha(Path(__file__).resolve().parents[2]),
            "redacted_representation_of_original_model_output": True,
            "packet_aliases_are_not_confidential_from_restricted_mapping_readers": True,
        }
        _atomic_exclusive_write(stage / "export_manifest.json", _json_bytes(metadata), 0o600)

        # Recheck the immutable inputs after reading and validation, before any
        # export can become visible at its final path.
        if {name: _sha(run / name) for name in SOURCE_FILES} != source_hashes:
            raise BlindedReexportError("source artifacts changed during export validation")
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        if export_root.exists():
            raise FileExistsError(export_root)
        _rename_directory_noreplace(stage, export_root)
        published = True
        parent_fd = os.open(run, os.O_RDONLY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
        return export_root
    except BaseException:
        if published and export_root.exists():
            shutil.rmtree(export_root)
        if stage.exists():
            shutil.rmtree(stage)
        raise
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
            lock_path.unlink(missing_ok=True)
