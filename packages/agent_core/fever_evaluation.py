"""Local FEVER review-packet export and evaluator-only three-arm scoring."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

VERDICTS = {"SUPPORTS", "REFUTES", "NOT ENOUGH INFO"}
ARMS = ("fixed_k", "adaptive_kf", "fixed_b")
REVIEW_GUIDANCE = (
    "Assess only whether the exact visible sentences support the final claim verdict. "
    "Do not infer evaluator truth or facts from omitted evidence. A missing or failed retrieval "
    "is not proof of absence. Citation existence is separate from citation support."
)
_EVIDENCE_MARKERS = (
    "Evidence sentences (ranked):\n",
    "Initial evidence sentences (ranked):\n",
    "All visible evidence sentences in first-seen order:\n",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evidence_alias(document_id: str) -> str:
    return "E" + hashlib.sha256(document_id.encode("utf-8")).hexdigest()[:12]


def _document_id(page_title: str, sentence_id: int) -> str:
    return f"{page_title}::sentence:{sentence_id}"


def _parse_request_evidence(user_message: str) -> tuple[str, list[dict[str, Any]]]:
    claim_start = "Claim:\n"
    claim_ends = ("\n\nInitial retrieval query:\n", "\n\nInitial query:\n")
    claim_end = next((marker for marker in claim_ends if marker in user_message), None)
    if claim_start not in user_message or claim_end is None:
        raise ValueError("captured request is missing the frozen claim section")
    claim = user_message.split(claim_start, 1)[1].split(claim_end, 1)[0]
    evidence_start = next((marker for marker in _EVIDENCE_MARKERS if marker in user_message), None)
    if evidence_start is None:
        raise ValueError("captured request is missing a frozen evidence section")
    evidence_tail = user_message.split(evidence_start, 1)[1]
    endings = [position for marker in ("\n\nReturn ", "\n\nDecide whether ")
               if (position := evidence_tail.find(marker)) >= 0]
    evidence_block = evidence_tail[:min(endings)] if endings else evidence_tail
    if evidence_block == "(no matching sentences retrieved)":
        return claim, []
    records: list[dict[str, Any]] = []
    for block in evidence_block.split("\n\n"):
        lines = block.splitlines()
        if len(lines) != 4 or not lines[0].startswith("E"):
            raise ValueError("captured evidence rendering does not match the frozen sentence format")
        if not lines[1].startswith("page_title=") or not lines[2].startswith("sentence_id=") or not lines[3].startswith("text="):
            raise ValueError("captured evidence fields are malformed")
        alias = lines[0]
        page_title = json.loads(lines[1][len("page_title="):])
        sentence_id = int(lines[2][len("sentence_id="):])
        text = json.loads(lines[3][len("text="):])
        if not isinstance(page_title, str) or not isinstance(text, str) or evidence_alias(_document_id(page_title, sentence_id)) != alias:
            raise ValueError("captured evidence alias does not match its stable page/sentence identity")
        records.append({
            "alias": alias,
            "page_title": page_title,
            "sentence_id": sentence_id,
            "document_id": _document_id(page_title, sentence_id),
            "text": text,
        })
    return claim, records


def _packet_for_call(
    *,
    opaque_id: str,
    arm_name: str,
    arm_trace: Mapping[str, Any],
    request_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    calls = arm_trace.get("model_calls")
    if not isinstance(calls, list):
        raise ValueError("run trace has no model-call list")
    final = arm_trace.get("final")
    # Use the terminal call when it was transmitted, otherwise the latest
    # captured call (for example, a valid follow-up request followed by a
    # context-budget rejection before the final request was sent).
    final_call = next((call for call in reversed(calls) if call.get("request_sha256")), None)
    if final_call is None:
        raise ValueError("terminal model call is missing its request hash")
    request_hash = final_call.get("request_sha256")
    response_hash = final_call.get("response_sha256")
    if not isinstance(request_hash, str):
        raise ValueError("terminal model call is missing its request hash")
    request_path = request_dir / f"{request_hash}.json"
    if not request_path.is_file():
        raise ValueError("captured request bytes are missing")
    request_bytes = request_path.read_bytes()
    if sha256_bytes(request_bytes) != request_hash:
        raise ValueError("captured request hash verification failed")
    request = json.loads(request_bytes)
    messages = request.get("messages")
    if not isinstance(messages, list) or len(messages) != 2 or messages[1].get("role") != "user":
        raise ValueError("captured request message structure is invalid")
    claim, evidence = _parse_request_evidence(messages[1].get("content", ""))
    expected_visible_ids = final_call.get("visible_evidence_ids")
    visible_ids = [row["document_id"] for row in evidence]
    if visible_ids != expected_visible_ids:
        raise ValueError("captured visible evidence differs from the linked run trace")

    stage_by_id: dict[str, tuple[str, int]] = {}
    retrieval_calls = arm_trace.get("retrieval_calls", [])
    for call_index, retrieval in enumerate(retrieval_calls):
        stage = "initial" if call_index == 0 else "follow_up"
        for rank, document_id in enumerate(retrieval.get("returned_ids", []), start=1):
            if document_id in stage_by_id:
                raise ValueError("duplicate retrieved document prevents unambiguous provenance")
            stage_by_id[document_id] = (stage, rank)
    for row in evidence:
        if row["document_id"] not in stage_by_id:
            raise ValueError("visible sentence lacks retrieval-stage provenance")
        row["retrieval_stage"], row["rank_within_stage"] = stage_by_id[row["document_id"]]

    raw_response = final_call.get("raw_provider_response")
    structured = None
    if isinstance(raw_response, str) and raw_response:
        computed_response_hash = sha256_bytes(raw_response.encode("utf-8"))
        if not isinstance(response_hash, str) or computed_response_hash != response_hash:
            raise ValueError("captured provider response hash verification failed")
        try:
            response = json.loads(raw_response)
            message = response.get("message")
            structured = json.loads(message["content"]) if isinstance(message, dict) else None
        except (json.JSONDecodeError, KeyError, TypeError):
            structured = None
        if (structured is not None and "structured_output" in final_call
                and structured != final_call.get("structured_output")):
            raise ValueError("captured provider response differs from the traced structured output")
    elif response_hash is not None:
        raise ValueError("response hash exists without captured provider response bytes")
    if isinstance(final, dict) and final.get("mode") == "FINAL_VERDICT" and final_call is calls[-1]:
        if structured != final:
            raise ValueError("captured provider response does not match the terminal decision")
        if final.get("verdict") not in VERDICTS or not set(final.get("citations", [])).issubset({row["alias"] for row in evidence}):
            raise ValueError("final decision contains invalid verdict or non-visible citation")

    packet = {
        "claim": claim,
        "model_decision": ({
            "verdict": final["verdict"],
            "explanation": final["explanation"],
            "cited_aliases": final["citations"],
        } if isinstance(final, dict) and final.get("mode") == "FINAL_VERDICT" and final_call is calls[-1]
        else {"status": "no_valid_final_decision" if final_call is calls[-1] else "followup_requested_no_transmitted_final_request",
              "response": structured if structured is not None else None,
              "raw_provider_response": raw_response,
              "provider_failure": final_call.get("provider_failure"),
              "error": final_call.get("error")}),
        "evidence": [
            {key: row[key] for key in ("alias", "page_title", "sentence_id", "text", "retrieval_stage", "rank_within_stage")}
            for row in evidence
        ],
        "request_sha256": request_hash,
        "response_sha256": response_hash if isinstance(response_hash, str) else None,
        "review_guidance": REVIEW_GUIDANCE,
    }
    packet_key = {
        "opaque_id": opaque_id,
        "arm": arm_name,
        "request_sha256": request_hash,
        "response_sha256": response_hash if isinstance(response_hash, str) else None,
    }
    return packet, packet_key


def export_review_packets(
    run_results: Mapping[str, Any],
    request_dir: Path,
    output_dir: Path,
    *,
    packet_seed: int,
) -> dict[str, Any]:
    """Export and hash evaluator-free packets from exact captured model inputs."""
    if run_results.get("partition") != "evaluation":
        raise ValueError("review packet exporter accepts evaluation runs only")
    cases = run_results.get("results")
    if not isinstance(cases, list):
        raise ValueError("evaluation run trace has no result list")
    candidates: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
    unreviewable: list[dict[str, str]] = []
    for case in cases:
        opaque_id = case.get("opaque_id")
        arms = case.get("arms")
        if not isinstance(opaque_id, str) or not isinstance(arms, dict) or set(arms) != set(ARMS):
            raise ValueError("evaluation result is missing one or more frozen arms")
        for arm in ARMS:
            try:
                packet, key = _packet_for_call(
                    opaque_id=opaque_id, arm_name=arm, arm_trace=arms[arm], request_dir=request_dir,
                )
                candidates.append((opaque_id, arm, packet, key))
            except ValueError as exc:
                if "missing its request hash" not in str(exc):
                    raise
                unreviewable.append({"opaque_id": opaque_id, "arm": arm, "reason": str(exc)})
    expected = len(cases) * len(ARMS)
    if len(candidates) + len(unreviewable) != expected:
        raise ValueError("review packet and unreviewable counts do not match assigned case-arm pairs")
    random.Random(packet_seed).shuffle(candidates)
    packets: list[dict[str, Any]] = []
    packet_map: list[dict[str, Any]] = []
    for position, (_, _, packet, key) in enumerate(candidates, start=1):
        packet_id = f"P{position:03d}"
        packets.append({"packet_id": packet_id, **packet})
        packet_map.append({"packet_id": packet_id, **key})
    if output_dir.exists():
        raise FileExistsError("Refusing to overwrite frozen DEV-010C reviewer packets")
    output_dir.mkdir(parents=True, exist_ok=False)
    packets_path = output_dir / "review_packets.json"
    map_path = output_dir / "packet_map_private.json"
    unreviewable_path = output_dir / "unreviewable_runs_private.json"
    packets_path.write_text(json.dumps(packets, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    map_path.write_text(json.dumps(packet_map, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    unreviewable_path.write_text(json.dumps(unreviewable, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "protocol_id": "DEV-010C-FEVER-review-packets-v1",
        "partition": "evaluation",
        "packet_seed": packet_seed,
        "packet_count": len(packets),
        "unreviewable_arm_runs": len(unreviewable),
        "run_results_sha256": run_results.get("run_results_sha256"),
        "review_packets_sha256": sha256_file(packets_path),
        "private_packet_map_sha256": sha256_file(map_path),
        "unreviewable_runs_private_sha256": sha256_file(unreviewable_path),
        "claude_handoff_sha256": None,
    }
    handoff_path = output_dir / "CLAUDE_REVIEW_HANDOFF.md"
    handoff_path.write_text(
        "# DEV-010C blinded FEVER packet review\n\n"
        "Review only `review_packets.json`. Do not use FEVER IDs, labels, gold evidence, retrieval ranks from outside the packet, or other arm outcomes.\n\n"
        "For each packet, return one JSON record with `packet_id`, `visible_citation_exists` (boolean), "
        "`cited_evidence_support` (`supports`, `partial`, `irrelevant`, `contradicts`, or `unassessable`), "
        "`packet_evidence_adequacy` (`adequate`, `inadequate`, or `unassessable`), "
        "`unresolved_material_contradiction` (boolean), and a brief evidence-based rationale. "
        "Assess support for the stated claim and verdict using only packet evidence. A correct-looking verdict, "
        "citation presence, or absent retrieval is not itself evidence support. For NOT ENOUGH INFO, assess only "
        "whether the visible packet supports neither side; do not infer universal absence.\n\n"
        "Save judgments as `review_judgments.json` in this directory. Do not modify packets or their freeze manifest.\n",
        encoding="utf-8",
    )
    manifest["claude_handoff_sha256"] = sha256_file(handoff_path)
    manifest_path = output_dir / "freeze_manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def _int_or_none(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None


def _gold_doc_id(ref: Mapping[str, Any]) -> str:
    return _document_id(str(ref["page_title"]), int(ref["sentence_id"]))


def _paired_bootstrap_interval(deltas: Sequence[int], *, seed: int, samples: int = 20_000) -> list[float] | None:
    if not deltas:
        return None
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choice(deltas) for _ in deltas) / len(deltas)
        for _ in range(samples)
    )
    return [means[int(0.025 * (samples - 1))], means[int(0.975 * (samples - 1))]]


def _score_case_arm(case_result: Mapping[str, Any], truth: Mapping[str, Any]) -> dict[str, Any]:
    label = str(truth["label"])
    arm_trace = case_result
    calls = arm_trace.get("model_calls", [])
    retrieval_calls = arm_trace.get("retrieval_calls", [])
    final = arm_trace.get("final")
    valid = isinstance(final, dict) and final.get("mode") == "FINAL_VERDICT" and final.get("verdict") in VERDICTS
    verdict = final.get("verdict") if isinstance(final, dict) and valid else None
    citations = final.get("citations", []) if isinstance(final, dict) and valid else []
    initial_ids = list(retrieval_calls[0].get("returned_ids", [])) if retrieval_calls else []
    terminal_ids = [document_id for retrieval in retrieval_calls for document_id in retrieval.get("returned_ids", [])]
    duplicates = len(terminal_ids) - len(set(terminal_ids))
    gold_sets = [[_gold_doc_id(ref) for ref in evidence_set] for evidence_set in truth.get("gold_evidence_sets", [])]
    gold_union = {doc_id for evidence_set in gold_sets for doc_id in evidence_set}
    cited_doc_ids = {
        _document_id_from_alias
        for _document_id_from_alias in (
            doc_id for doc_id in set(terminal_ids)
            if evidence_alias(doc_id) in citations
        )
    }
    initial_complete_sets = sum(bool(set(evidence_set).issubset(set(initial_ids))) for evidence_set in gold_sets)
    terminal_complete_sets = sum(bool(set(evidence_set).issubset(set(terminal_ids))) for evidence_set in gold_sets)
    any_complete_terminal = terminal_complete_sets > 0
    label_correct = bool(valid and verdict == label)
    if label in {"SUPPORTS", "REFUTES"}:
        cited_gold = bool(cited_doc_ids & gold_union)
        support_proxy = bool(label_correct and any(
            set(evidence_set).issubset(set(terminal_ids))
            and bool(set(evidence_set) & cited_doc_ids)
            for evidence_set in gold_sets
        ))
        gold_coverage_applicable = True
    else:
        cited_gold = None
        support_proxy = bool(label_correct and not citations)
        gold_coverage_applicable = False

    adaptive_request = bool(calls and calls[0].get("valid") is True
                            and calls[0].get("structured_output", {}).get("mode") == "REQUEST_EVIDENCE")
    if len(retrieval_calls) > 1:
        expected_query = calls[0].get("structured_output", {}).get("follow_up_query") if calls else None
        if not adaptive_request or retrieval_calls[1].get("query") != expected_query:
            raise ValueError("follow-up retrieval is not attributable to the model's valid request")
    if len(set(terminal_ids)) != len(terminal_ids):
        raise ValueError("retrieval trace contains duplicate evidence records")
    followup_trace = retrieval_calls[1] if len(retrieval_calls) > 1 else None
    followup_ids = list(followup_trace.get("returned_ids", [])) if followup_trace else []
    followup_gold_ids = set(followup_ids) & gold_union
    query_attempted = adaptive_request and followup_trace is not None
    successful_followup = bool(query_attempted and followup_ids)
    retrieval_failed = bool(
        query_attempted and followup_trace is not None
        and str(followup_trace.get("status", "")).startswith("operational_failure")
    )
    retrieval_empty = bool(query_attempted and not followup_ids and not retrieval_failed)
    newly_complete_sets = sum(
        bool(set(evidence_set).issubset(set(terminal_ids)))
        and not bool(set(evidence_set).issubset(set(initial_ids)))
        for evidence_set in gold_sets
    )
    valid_calls = sum(call.get("valid") is True for call in calls)
    provider_failures = sum(bool(call.get("provider_failure")) for call in calls)
    invalid_outputs = sum(call.get("valid") is not True and not call.get("provider_failure") for call in calls)
    call_fallbacks = sum(bool(call.get("controller_fallback")) for call in calls)
    controller_fallbacks = call_fallbacks or int(bool(arm_trace.get("controller_fallback", False)))
    prompt_tokens = [_int_or_none(call.get("prompt_eval_count")) for call in calls]
    output_tokens = [_int_or_none(call.get("eval_count")) for call in calls]
    latencies = [call.get("latency_seconds") for call in calls if isinstance(call.get("latency_seconds"), (int, float))]
    retrieval_latencies = [
        call.get("latency_seconds") for call in retrieval_calls
        if isinstance(call.get("latency_seconds"), (int, float))
    ]
    return {
        "label": label,
        "verdict": verdict,
        "valid_final_decision": valid,
        "label_correct": label_correct,
        "gold_evidence_coverage_applicable": gold_coverage_applicable,
        "initial_complete_gold_sets": initial_complete_sets,
        "terminal_complete_gold_sets": terminal_complete_sets,
        "gold_evidence_sets_total": len(gold_sets),
        "complete_gold_set_case_coverage": any_complete_terminal if gold_coverage_applicable else None,
        "gold_sentence_ids_retrieved": len(set(terminal_ids) & gold_union) if gold_coverage_applicable else None,
        "gold_sentence_ids_total_unique": len(gold_union) if gold_coverage_applicable else None,
        "cited_gold_evidence": cited_gold,
        "citation_count": len(citations),
        "missing_citations_for_confident_model_verdict": bool(
            valid and verdict in {"SUPPORTS", "REFUTES"} and not citations
        ),
        "correct_label_with_gold_visibility_proxy": support_proxy,
        "semantic_evidence_support": None,
        "model_calls": len(calls),
        "valid_model_calls": valid_calls,
        "retrieval_calls": len(retrieval_calls),
        "initial_retrieved_count": len(initial_ids),
        "terminal_unique_retrieved_count": len(set(terminal_ids)),
        "duplicate_retrieved_records": duplicates,
        "adaptive_followup_requested": adaptive_request,
        "followup_query": followup_trace.get("query") if followup_trace else None,
        "followup_attempted": query_attempted,
        "followup_successful_nonempty": successful_followup,
        "followup_retrieval_failure": retrieval_failed,
        "followup_empty": retrieval_empty,
        "followup_new_gold_sentence_count": len(followup_gold_ids),
        "followup_newly_complete_gold_sets": newly_complete_sets,
        "provider_failures": provider_failures,
        "invalid_model_outputs": invalid_outputs,
        "controller_fallbacks": controller_fallbacks,
        "prompt_tokens_sum_known": sum(value for value in prompt_tokens if value is not None),
        "prompt_token_calls_missing": sum(value is None for value in prompt_tokens),
        "output_tokens_sum_known": sum(value for value in output_tokens if value is not None),
        "output_token_calls_missing": sum(value is None for value in output_tokens),
        "model_latency_seconds": sum(float(value) for value in latencies),
        "retrieval_latency_seconds": sum(float(value) for value in retrieval_latencies),
        "followup_improved_vs_fixed_k": None,
        "followup_improved_vs_fixed_b": None,
    }


def score_evaluation(
    run_results: Mapping[str, Any],
    evaluator_manifest: Mapping[str, Any],
    *,
    expected_opaque_ids: Sequence[str],
    reviewer_outcomes: Mapping[str, Mapping[str, Any]] | None = None,
    packet_map: Sequence[Mapping[str, Any]] | None = None,
    k: int = 5,
    f: int = 5,
    b: int = 10,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score correctness/retrieval metrics separately from blinded judgments."""
    if run_results.get("partition") != "evaluation":
        raise ValueError("scorer accepts evaluation runs only")
    manifest_rows = evaluator_manifest.get("evaluation_evaluator_items")
    results = run_results.get("results")
    if not isinstance(manifest_rows, list) or not isinstance(results, list):
        raise ValueError("evaluator manifest or run results have invalid structure")
    truth_by_opaque = {row["opaque_id"]: row for row in manifest_rows}
    run_by_opaque = {row["opaque_id"]: row for row in results}
    if len(truth_by_opaque) != len(manifest_rows) or len(run_by_opaque) != len(results):
        raise ValueError("duplicate anonymous claim IDs in manifest or run")
    expected = set(expected_opaque_ids)
    if set(truth_by_opaque) != expected or set(run_by_opaque) != expected:
        raise ValueError("assigned evaluation IDs differ from the frozen sample")
    packet_by_case_arm: dict[str, str] = {}
    if packet_map is not None:
        for row in packet_map:
            key = f"{row['opaque_id']}:{row['arm']}"
            if key in packet_by_case_arm or row["arm"] not in ARMS:
                raise ValueError("private packet map contains duplicate or invalid arm assignment")
            packet_by_case_arm[key] = row["packet_id"]
    reviewer_outcomes = reviewer_outcomes or {}
    if set(reviewer_outcomes) - set(packet_by_case_arm):
        raise ValueError("reviewer outcomes include case-arm pairs outside the frozen packet map")
    per_case: list[dict[str, Any]] = []
    for opaque_id in expected_opaque_ids:
        truth = truth_by_opaque[opaque_id]
        arms = run_by_opaque[opaque_id].get("arms")
        if not isinstance(arms, dict) or set(arms) != set(ARMS):
            raise ValueError("an assigned claim is missing one or more three-arm results")
        scored_arms = {arm: _score_case_arm(arms[arm], truth) for arm in ARMS}
        initial_by_arm = {
            arm: list(arms[arm].get("retrieval_calls", [{}])[0].get("returned_ids", []))
            if arms[arm].get("retrieval_calls") else []
            for arm in ARMS
        }
        if initial_by_arm["fixed_k"] != initial_by_arm["adaptive_kf"]:
            raise ValueError("Fixed-K and Adaptive do not share identical initial evidence")
        if initial_by_arm["fixed_b"][:k] != initial_by_arm["fixed_k"]:
            raise ValueError("Fixed-B retrieval does not preserve the frozen Fixed-K prefix")
        for arm_name, trace in arms.items():
            retrievals = trace.get("retrieval_calls", [])
            model_calls = trace.get("model_calls", [])
            counts = [len(call.get("returned_ids", [])) for call in retrievals]
            if arm_name in {"fixed_k", "fixed_b"} and (len(retrievals) != 1 or len(model_calls) != 1):
                raise ValueError("fixed retrieval arm must have exactly one retrieval and model call")
            if arm_name == "adaptive_kf" and (not 1 <= len(retrievals) <= 2 or not 1 <= len(model_calls) <= 2):
                raise ValueError("Adaptive run exceeds its frozen retrieval or model-call stage count")
            if arm_name in {"fixed_k", "adaptive_kf"} and counts and counts[0] > k:
                raise ValueError("initial retrieval exceeds frozen K cap")
            if arm_name == "fixed_b" and counts and (len(counts) != 1 or counts[0] > b):
                raise ValueError("Fixed-B retrieval exceeds its frozen one-call budget")
            if arm_name == "adaptive_kf":
                if len(retrievals) > 2 or (len(counts) > 1 and counts[1] > f):
                    raise ValueError("Adaptive retrieval exceeds frozen follow-up cap")
                if len(counts) > 1 and counts[0] + counts[1] > b:
                    raise ValueError("Adaptive retrieval exceeds frozen total B budget")
            outcome_key = f"{opaque_id}:{arm_name}"
            packet_id = packet_by_case_arm.get(outcome_key)
            review = reviewer_outcomes.get(outcome_key)
            scored_arms[arm_name]["review_packet_id"] = packet_id
            scored_arms[arm_name]["review_status"] = "reviewed" if review else "unreviewable" if packet_map is not None else "not_joined"
            scored_arms[arm_name]["reviewed_citation_exists"] = review.get("visible_citation_exists") if review else None
            scored_arms[arm_name]["reviewed_cited_evidence_support"] = review.get("cited_evidence_support") if review else None
            scored_arms[arm_name]["reviewed_packet_evidence_adequacy"] = review.get("packet_evidence_adequacy") if review else None
            unresolved = bool(review.get("unresolved_material_contradiction")) if review else None
            scored_arms[arm_name]["reviewed_unresolved_material_contradiction"] = unresolved
            if not scored_arms[arm_name]["label_correct"]:
                evidence_supported_correct: bool | None = False
            elif review is None or review.get("packet_evidence_adequacy") == "unassessable":
                evidence_supported_correct = None
            elif truth["label"] in {"SUPPORTS", "REFUTES"}:
                evidence_supported_correct = bool(
                    review.get("visible_citation_exists") is True
                    and review.get("cited_evidence_support") == "supports"
                    and review.get("packet_evidence_adequacy") == "adequate"
                    and unresolved is False
                )
            else:
                evidence_supported_correct = bool(
                    review.get("packet_evidence_adequacy") == "adequate" and unresolved is False
                )
            scored_arms[arm_name]["reviewed_evidence_supported_correct"] = evidence_supported_correct
            confident = scored_arms[arm_name]["verdict"] in {"SUPPORTS", "REFUTES"}
            if not confident or review is None or review.get("packet_evidence_adequacy") == "unassessable":
                unsupported_confident: bool | None = None
            else:
                if (review.get("packet_evidence_adequacy") == "inadequate"
                        or review.get("cited_evidence_support") in {"irrelevant", "contradicts"}
                        or unresolved is True):
                    unsupported_confident = True
                elif (review.get("packet_evidence_adequacy") == "adequate"
                      and review.get("visible_citation_exists") is True
                      and review.get("cited_evidence_support") == "supports"
                      and unresolved is False):
                    unsupported_confident = False
                else:
                    unsupported_confident = None
            scored_arms[arm_name]["reviewed_unsupported_confident_decision"] = unsupported_confident
        for arm in ARMS:
            scored_arms[arm]["followup_improved_vs_fixed_k"] = (
                scored_arms[arm]["label_correct"] and not scored_arms["fixed_k"]["label_correct"]
                if arm == "adaptive_kf" else None
            )
            scored_arms[arm]["followup_improved_vs_fixed_b"] = (
                scored_arms[arm]["label_correct"] and not scored_arms["fixed_b"]["label_correct"]
                if arm == "adaptive_kf" else None
            )
        per_case.append({"opaque_id": opaque_id, "label": truth["label"], "arms": scored_arms})

    denominator = len(expected)
    arm_summary: dict[str, Any] = {}
    for arm in ARMS:
        rows = [row["arms"][arm] for row in per_case]
        valid = sum(row["valid_final_decision"] for row in rows)
        correct = sum(row["label_correct"] for row in rows)
        positive = [row for row in rows if row["gold_evidence_coverage_applicable"]]
        set_total = sum(row["gold_evidence_sets_total"] for row in positive)
        complete_sets = sum(row["terminal_complete_gold_sets"] for row in positive)
        initial_complete_sets = sum(row["initial_complete_gold_sets"] for row in positive)
        gold_sentence_hits = sum(row["gold_sentence_ids_retrieved"] or 0 for row in positive)
        gold_sentence_total = sum(row["gold_sentence_ids_total_unique"] or 0 for row in positive)
        by_label = {}
        confusion = {actual: {predicted: 0 for predicted in (*sorted(VERDICTS), "INVALID")} for actual in sorted(VERDICTS)}
        for label in ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO"):
            group = [row for case in per_case if case["label"] == label for row in [case["arms"][arm]]]
            by_label[label] = {"correct": sum(row["label_correct"] for row in group), "assigned": len(group)}
            for row in group:
                predicted = row["verdict"] if row["verdict"] in VERDICTS else "INVALID"
                confusion[label][predicted] += 1
        arm_summary[arm] = {
            "assigned_claims": denominator,
            "valid_model_decisions": valid,
            "correct_labels": correct,
            "label_accuracy_all_assigned": correct / denominator if denominator else None,
            "label_accuracy_valid_decisions": correct / valid if valid else None,
            "label_accuracy_by_label": by_label,
            "three_way_confusion_counts_with_invalid_column": confusion,
            "gold_complete_case_coverage": {
                "covered_cases": sum(row["complete_gold_set_case_coverage"] is True for row in positive),
                "decidable_claims": len(positive),
                "complete_alternative_sets": complete_sets,
                "alternative_sets_total": set_total,
                "initial_complete_alternative_sets": initial_complete_sets,
            },
            "gold_sentence_retrieval_coverage": {
                "unique_gold_sentences_retrieved": gold_sentence_hits,
                "unique_gold_sentences_total": gold_sentence_total,
                "recall": gold_sentence_hits / gold_sentence_total if gold_sentence_total else None,
            },
            "correct_label_with_gold_visibility_proxy": {
                "count": sum(row["correct_label_with_gold_visibility_proxy"] for row in rows),
                "assigned": denominator,
                "note": "mechanical proxy only; not a substantive evidence-support judgment",
            },
            "semantic_evidence_supported_correctness": {
                "status": "NOT_JOINED" if not reviewer_outcomes else (
                    "COMPLETE" if all(row["reviewed_evidence_supported_correct"] is not None for row in rows)
                    else "PARTIALLY_REVIEWED"
                ),
                "confirmed_correct": sum(row["reviewed_evidence_supported_correct"] is True for row in rows),
                "determined": sum(row["reviewed_evidence_supported_correct"] is not None for row in rows),
                "pending": sum(row["reviewed_evidence_supported_correct"] is None for row in rows),
                "conservative_rate_all_assigned": sum(row["reviewed_evidence_supported_correct"] is True for row in rows) / denominator if denominator else None,
                "assigned": denominator,
            },
            "reviewed_unsupported_confident_decisions": {
                "count": sum(row["reviewed_unsupported_confident_decision"] is True for row in rows),
                "assessed": sum(row["reviewed_unsupported_confident_decision"] is not None for row in rows),
                "assigned": denominator,
            },
            "followup_requests": sum(row["adaptive_followup_requested"] for row in rows) if arm == "adaptive_kf" else None,
            "successful_followup_retrievals": sum(row["followup_successful_nonempty"] for row in rows) if arm == "adaptive_kf" else None,
            "unsuccessful_followup_retrievals": sum(row["followup_retrieval_failure"] or row["followup_empty"] for row in rows) if arm == "adaptive_kf" else None,
            "followup_new_gold_sentences": sum(row["followup_new_gold_sentence_count"] for row in rows) if arm == "adaptive_kf" else None,
            "followup_newly_complete_sets": sum(row["followup_newly_complete_gold_sets"] for row in rows) if arm == "adaptive_kf" else None,
            "model_calls": sum(row["model_calls"] for row in rows),
            "valid_model_calls": sum(row["valid_model_calls"] for row in rows),
            "retrieval_calls": sum(row["retrieval_calls"] for row in rows),
            "retrieved_unique_records": sum(row["terminal_unique_retrieved_count"] for row in rows),
            "duplicate_retrieved_records": sum(row["duplicate_retrieved_records"] for row in rows),
            "provider_failures": sum(row["provider_failures"] for row in rows),
            "invalid_model_outputs": sum(row["invalid_model_outputs"] for row in rows),
            "controller_fallbacks": sum(row["controller_fallbacks"] for row in rows),
            "input_tokens_known": sum(row["prompt_tokens_sum_known"] for row in rows),
            "input_token_calls_missing": sum(row["prompt_token_calls_missing"] for row in rows),
            "output_tokens_known": sum(row["output_tokens_sum_known"] for row in rows),
            "output_token_calls_missing": sum(row["output_token_calls_missing"] for row in rows),
            "model_latency_seconds": sum(row["model_latency_seconds"] for row in rows),
            "retrieval_latency_seconds": sum(row["retrieval_latency_seconds"] for row in rows),
            "missing_citations_for_confident_model_verdict": sum(
                row["missing_citations_for_confident_model_verdict"] for row in rows
            ),
        }
    pairs: dict[str, Any] = {}
    for comparator in ("fixed_k", "fixed_b"):
        deltas = [int(case["arms"]["adaptive_kf"]["label_correct"]) - int(case["arms"][comparator]["label_correct"]) for case in per_case]
        proxy_deltas = [int(case["arms"]["adaptive_kf"]["correct_label_with_gold_visibility_proxy"]) - int(case["arms"][comparator]["correct_label_with_gold_visibility_proxy"]) for case in per_case]
        transitions = Counter(
            (case["arms"][comparator]["label_correct"], case["arms"]["adaptive_kf"]["label_correct"])
            for case in per_case
        )
        pairs[f"adaptive_kf_vs_{comparator}"] = {
            "paired_label_accuracy_difference": sum(deltas) / denominator if denominator else None,
            "paired_label_accuracy_95pct_bootstrap_interval": _paired_bootstrap_interval(deltas, seed=20261113),
            "paired_gold_visibility_proxy_difference": sum(proxy_deltas) / denominator if denominator else None,
            "paired_gold_visibility_proxy_95pct_bootstrap_interval": _paired_bootstrap_interval(proxy_deltas, seed=20261114),
            "claim_transition_counts": {
                "both_wrong": transitions[(False, False)],
                "comparator_only_correct": transitions[(True, False)],
                "adaptive_only_correct": transitions[(False, True)],
                "both_correct": transitions[(True, True)],
            },
        }
        review_pairs = [
            (case["arms"]["adaptive_kf"]["reviewed_evidence_supported_correct"],
             case["arms"][comparator]["reviewed_evidence_supported_correct"])
            for case in per_case
        ]
        review_deltas = [int(adaptive) - int(base) for adaptive, base in review_pairs
                         if adaptive is not None and base is not None]
        review_transitions = Counter(
            (base, adaptive) for adaptive, base in review_pairs
            if adaptive is not None and base is not None
        )
        pairs[f"adaptive_kf_vs_{comparator}"].update({
            "paired_review_supported_correctness_difference": (
                sum(review_deltas) / len(review_deltas) if review_deltas else None
            ),
            "review_supported_pairs_assessed": len(review_deltas),
            "review_supported_pairs_pending": len(review_pairs) - len(review_deltas),
            "review_supported_transition_counts": {
                "both_not_supported_correct": review_transitions[(False, False)],
                "comparator_only_supported_correct": review_transitions[(True, False)],
                "adaptive_only_supported_correct": review_transitions[(False, True)],
                "both_supported_correct": review_transitions[(True, True)],
            },
            "paired_review_supported_correctness_95pct_bootstrap_interval": _paired_bootstrap_interval(
                review_deltas, seed=20261115,
            ),
        })
    adaptive_rows = [case["arms"]["adaptive_kf"] for case in per_case]
    summary = {
        "protocol_id": "DEV-010B-FEVER-v1",
        "assigned_claims": denominator,
        "semantic_review_status": "PENDING_BLINDED_REVIEW" if not reviewer_outcomes else "FROZEN_BLINDED_REVIEW_JOINED",
        "arms": arm_summary,
        "paired_comparisons": pairs,
        "adaptive_final_decision_improved_vs_fixed_k": sum(row["followup_improved_vs_fixed_k"] is True for row in adaptive_rows),
        "adaptive_final_decision_improved_vs_fixed_b": sum(row["followup_improved_vs_fixed_b"] is True for row in adaptive_rows),
        "paired_case_rows_are_local_private": True,
        "full_evidence_supported_correctness_status": (
            "FROZEN_BLINDED_REVIEW_JOINED" if reviewer_outcomes else "PENDING_BLINDED_REVIEW"
        ),
        "retrieval_caps": {"K": k, "F": f, "B": b},
    }
    return summary, per_case
