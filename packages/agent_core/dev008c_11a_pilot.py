"""Synthetic-only DEV-008C-11A exploratory retrieval pilot."""
from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .acquisition_retrieval_benchmark import (
    POLICY_A0,
    POLICY_A1,
    POLICY_A2,
    BenchmarkValidationError,
    canonical_jsonl_bytes,
    run_offline_benchmark,
    write_benchmark_artifacts,
)
from .contracts import DecisionAction, EvidenceReference
from .evidence_context import build_evidence_context
from .providers import LLMProvider
from .reasoning import (
    ACQUISITION_ELICITATION_PROMPT_VERSION,
    REASONING_PROVIDER_SCHEMA,
    EvidenceGroundedReasoner,
    build_reasoning_messages,
)
from .retrieval_bm25 import tokenize
from .validation import EvidenceValidator

PILOT_PROTOCOL_ID = "DEV-008C-11A"
PILOT_PROTOCOL_VERSION = "1.0.0"
PILOT_DATASET_VERSION = "synthetic-dev008c-11a-v1"
CASE_GENERATOR_VERSION = "dev008c-11a-case-generator-v1"
POLICIES = (POLICY_A0, POLICY_A1, POLICY_A2)
FAMILY_DEFINITIONS: tuple[Mapping[str, Any], ...] = (
    {"id": "authorization", "subject": "authorization", "fact": "final authorization outcome", "field": "final outcome",
     "values": ("approved", "denied", "pending", "conditionally approved"),
     "hard": ("preliminary authorization review", "authorization request received", "superseded authorization status")},
    {"id": "invoice", "subject": "invoice settlement", "fact": "final settlement status", "field": "final settlement",
     "values": ("paid", "partially paid", "unpaid", "reversed"),
     "hard": ("invoice amount amended", "payment instruction received", "superseded settlement notice")},
    {"id": "dispatch", "subject": "dispatch record", "fact": "final dispatch status", "field": "final dispatch",
     "values": ("released", "held", "rerouted", "cancelled"),
     "hard": ("dispatch window scheduled", "routing instruction received", "superseded dispatch notice")},
    {"id": "inspection", "subject": "inspection record", "fact": "final inspection result", "field": "final inspection",
     "values": ("passed", "failed", "incomplete", "reinspection required"),
     "hard": ("inspection appointment scheduled", "maintenance note received", "superseded inspection result")},
)
_SENTENCE_FORMS = (
    "{entity} {field} was {value} on {date}; synthetic reference {ref}.",
    "Record {ref} states that {entity} had {value} {field} on {date}.",
    "On {date}, the {field} entry for {entity} recorded {value} (reference {ref}).",
)


def _digest_jsonl(rows: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(canonical_jsonl_bytes(rows)).hexdigest()


def generate_pilot_inputs(seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Create deterministic 9/3 synthetic cases, corpora, and evaluator labels."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = random.Random(seed)
    cases: list[dict[str, Any]] = []
    corpus: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    # One no-answer case in each of the first three families; all other cases
    # are positive. This yields 9/3 while keeping four equally sized families.
    strata = [not (family_index < 3 and within_family == 0)
              for family_index in range(4) for within_family in range(3)]
    for ordinal, positive in enumerate(strata):
        family_index, within_family = divmod(ordinal, 3)
        family = FAMILY_DEFINITIONS[family_index]
        case_id = f"{rng.getrandbits(128):032x}"
        entity = f"Synthetic Entity {rng.choice(('Kestrel', 'Lumen', 'Morrow', 'Tern'))}-{rng.randrange(1000, 10000)}"
        fact_value = rng.choice(family["values"])
        fact_date = f"2025-{rng.randrange(1, 13):02d}-{rng.randrange(1, 28):02d}"
        question = f"Which {family['fact']} and date are recorded for {entity}?"
        dataset_version = PILOT_DATASET_VERSION

        summaries = [
            f"Profile note: {entity} is assigned to synthetic region {rng.choice(('amber', 'birch', 'cobalt', 'dune'))}.",
            f"Operations note: {entity} has a routine review window in {rng.choice(('March', 'June', 'September', 'December'))}.",
            f"Contact note: the synthetic register lists {entity} under channel {rng.choice(('north', 'east', 'south', 'west'))}.",
        ]
        record_roles: list[str] = ["visible", "visible", "visible"]
        if positive:
            target_ref = f"SYN-{rng.getrandbits(40):010x}"
            summaries.append(rng.choice(_SENTENCE_FORMS).format(
                entity=entity, field=family["field"], value=fact_value, date=fact_date, ref=target_ref,
            ))
            record_roles.append("target")

        # Three on-topic but non-supporting distractors. They share vocabulary
        # with the question while differing in entity, evidence type, or time.
        hard_forms = (
            "{other} {field} was {value} on {date}; synthetic reference {ref}.",
            "A {hard} for {entity} was logged on {date}; reference {ref}.",
            "A superseded {field} entry, not the final record for {entity}, listed {value} on {date}; reference {ref}.",
        )
        for hard_index in range(3):
            other = f"Synthetic Entity {rng.choice(('Quartz', 'Rowan', 'Solace', 'Umber'))}-{rng.randrange(1000, 10000)}"
            summaries.append(hard_forms[hard_index].format(
                other=other, entity=entity, field=family["field"], value=rng.choice(family["values"]),
                hard=family["hard"][hard_index], date=f"2024-{rng.randrange(1, 13):02d}-{rng.randrange(1, 28):02d}",
                ref=f"SYN-{rng.getrandbits(40):010x}",
            ))
            record_roles.append("hard_distractor")

        while len(summaries) < 24:
            summaries.append(
                f"Routine synthetic log {rng.randrange(100, 10000)} notes {entity} status {rng.choice(('checked', 'queued', 'archived', 'reviewed'))} on {fact_date}."
            )
            record_roles.append("neutral")

        rows = []
        row_roles = []
        for summary, role in zip(summaries, record_roles, strict=True):
            record_key = f"{rng.getrandbits(128):032x}"
            rows.append({
                "case_id": case_id,
                "record_key": record_key,
                "source": "synthetic-dev",
                "field": "summary",
                "snapshot_id": 1,
                "dataset_version": dataset_version,
                "indexed_record": {"summary": summary},
            })
            row_roles.append(role)
        ordered = sorted(zip(rows, row_roles, strict=True), key=lambda pair: pair[0]["record_key"])
        rows = [pair[0] for pair in ordered]
        row_roles = [pair[1] for pair in ordered]
        visible_keys = [row["record_key"] for row, role in zip(rows, row_roles, strict=True) if role == "visible"]
        visible_keys.sort()
        case = {
            "case_id": case_id,
            "scenario_family_id": str(family["id"]),
            "stratum": "positive" if positive else "no_answer",
            "question": question,
            "initially_visible_record_keys": visible_keys,
            "dataset_version": dataset_version,
            "observation_snapshot": 1,
            "allowed_snapshots": [1],
        }
        case["corpus_sha256"] = _digest_jsonl(rows)
        cases.append(case)
        corpus.extend(rows)
        for row, role in zip(rows, row_roles, strict=True):
            target = role == "target"
            labels.append({
                "case_id": case_id,
                "record_key": row["record_key"],
                "material_relevance": target,
                "new_relevant": target,
                "primary_target": target,
                "hard_distractor": role == "hard_distractor",
                "initially_visible": row["record_key"] in visible_keys,
            })
    cases.sort(key=lambda item: item["case_id"])
    corpus.sort(key=lambda item: (item["case_id"], item["record_key"]))
    labels.sort(key=lambda item: (item["case_id"], item["record_key"]))
    provenance = {
        "synthetic": True,
        "dataset_version": PILOT_DATASET_VERSION,
        "generator_version": CASE_GENERATOR_VERSION,
        "seed": seed,
        "case_manifest_sha256": _digest_jsonl(cases),
        "corpus_sha256": _digest_jsonl(corpus),
        "evaluator_labels_sha256": _digest_jsonl(labels),
    }
    return cases, corpus, labels, provenance


def generate_queries(
    cases: Sequence[Mapping[str, Any]], corpus: Sequence[Mapping[str, Any]],
    provider_for_case: Callable[[int], LLMProvider], *, model_digest: str,
    runtime_version: str, seed: int, generation_settings: Mapping[str, Any],
    on_attempt_start: Callable[[str, int, str, Mapping[str, Any]], None] | None = None,
    on_attempt_end: Callable[[str, Mapping[str, Any], str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str]]:
    """Generate at most one local acquisition request per case from visible rows only."""
    if len(cases) != 12:
        raise BenchmarkValidationError("DEV-008C-11A query generation requires exactly 12 cases")
    corpus_by_case: dict[str, list[Mapping[str, Any]]] = {}
    for row in corpus:
        corpus_by_case.setdefault(str(row["case_id"]), []).append(row)
    output: list[dict[str, Any]] = []
    raw_responses: dict[str, str] = {}
    rendered_prompts: dict[str, str] = {}
    for index, case in enumerate(cases):
        case_id = str(case["case_id"])
        rows = corpus_by_case.get(case_id, [])
        visible_keys = set(case["initially_visible_record_keys"])
        visible = [row for row in rows if row["record_key"] in visible_keys]
        if len(visible) != 3:
            raise BenchmarkValidationError(f"{case_id} must have exactly three visible records")
        references = tuple(EvidenceReference(
            row["source"], row["record_key"], row["field"], row["dataset_version"], row["snapshot_id"]
        ) for row in visible)
        context = build_evidence_context(
            references, tuple(row["indexed_record"] for row in visible),
            snapshot=int(case["observation_snapshot"]), dataset_version=str(case["dataset_version"]),
            tool_calls=1,
        )
        messages = build_reasoning_messages(
            str(case["question"]), context, ACQUISITION_ELICITATION_PROMPT_VERSION,
        )
        rendered_prompts[case_id] = json.dumps(
            {"messages": messages, "schema": REASONING_PROVIDER_SCHEMA},
            sort_keys=True, separators=(",", ":"),
        )
        reasoner = EvidenceGroundedReasoner(
            provider_for_case(index), validator=EvidenceValidator(), max_output_tokens=int(generation_settings["num_predict"]),
            prompt_variant=ACQUISITION_ELICITATION_PROMPT_VERSION,
        )
        raw = ""
        prompt_hash = hashlib.sha256(rendered_prompts[case_id].encode("utf-8")).hexdigest()
        attempt_metadata = {
            "case_id": case_id, "attempt": 1, "seed": seed + index,
            "model_digest": model_digest, "runtime_version": runtime_version,
            "generation_settings": dict(generation_settings), "prompt_sha256": prompt_hash,
            "prompt_ref": f"prompt_requests/{case_id}.json",
        }
        if on_attempt_start is not None:
            on_attempt_start(case_id, index, rendered_prompts[case_id], attempt_metadata)
        status, parsed_action, effective_query, reason_code = "provider_failure", None, None, "provider_failure"
        try:
            result = reasoner.reason(str(case["question"]), context, max_output_tokens=int(generation_settings["num_predict"]))
            raw = result.raw_output
            prompt_hash = result.rendered_prompt_sha256
            parsed_action = result.report.decision.value
            requested = result.report.requested_evidence
            if result.report.decision is DecisionAction.ACQUIRE_INFORMATION:
                if len(requested) != 1 or not requested[0].strip() or len(requested[0]) > 512 or not tokenize(requested[0]):
                    status, reason_code = "invalid_request", "acquisition_request_must_contain_one_valid_query"
                else:
                    status, effective_query, reason_code = "valid", requested[0].strip(), "valid_acquisition_request"
            else:
                status, reason_code = "no_request", "model_selected_non_acquisition_action"
        except (RuntimeError, ValueError, TypeError, OSError, TimeoutError, ConnectionError) as exc:
            raw = str(getattr(exc, "raw_output", ""))
            prompt_hash = str(getattr(exc, "rendered_prompt_sha256", "")) or prompt_hash
            stage = str(getattr(exc, "stage", ""))
            if stage and stage != "provider":
                status, reason_code = "invalid_request", "invalid_or_truncated_model_response"
            elif raw:
                status, reason_code = "invalid_request", "invalid_model_response"
            else:
                status = "provider_failure"
                reason_code = ("provider_connection_or_read_failure"
                               if isinstance(exc, (OSError, TimeoutError, ConnectionError))
                               else "provider_or_validation_failure")
        response_digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        raw_responses[case_id] = raw
        query_record = {
            "case_id": case_id,
            "query_status": status,
            "raw_response_sha256": response_digest,
            "raw_response_ref": f"raw_responses/{case_id}.json",
            "parsed_action": parsed_action,
            "effective_query": effective_query,
            "effective_query_sha256": hashlib.sha256(effective_query.encode("utf-8")).hexdigest() if effective_query is not None else None,
            "validation_reason_code": reason_code,
            "prompt_sha256": prompt_hash,
            "prompt_ref": f"prompt_requests/{case_id}.json",
            "model_digest": model_digest,
            "runtime_version": runtime_version,
            "seed": seed + index,
            "temperature": generation_settings["temperature"],
            "generation_settings": dict(generation_settings),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        output.append(query_record)
        if on_attempt_end is not None:
            on_attempt_end(case_id, query_record, raw)
    return output, raw_responses, rendered_prompts


def execute_pilot(
    *, cases: Sequence[Mapping[str, Any]], corpus: Sequence[Mapping[str, Any]],
    labels: Sequence[Mapping[str, Any]], queries: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any], run_manifest: Mapping[str, Any], output_dir: Path,
) -> dict[str, str]:
    """Run retrieval/evaluation only; the caller supplies separately generated queries."""
    traces, metrics = run_offline_benchmark(
        cases, corpus, labels, queries, mode="pilot", bootstrap_resamples=10_000,
        bootstrap_seed=int(run_manifest["seed"]),
    )
    return write_benchmark_artifacts(
        output_dir, protocol=protocol, run_manifest=run_manifest, case_manifest=cases,
        corpus=corpus, final_labels=labels, queries=queries, traces_by_policy=traces,
        metrics=metrics, mode="pilot", bootstrap_resamples=10_000,
        bootstrap_seed=int(run_manifest["seed"]),
    )
