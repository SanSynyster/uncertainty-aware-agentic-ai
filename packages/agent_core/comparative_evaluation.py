"""Paired, deterministic synthetic evaluation of one- and two-round retrieval."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from typing import Any

from .contracts import (
    AgentState,
    BudgetLedger,
    EvidenceReference,
    ExecutionContext,
    ResourceBudget,
)
from .controller import ExecutionController
from .orchestration import BM25InvestigationStrategy
from .providers import ProviderRequest, ProviderResponse
from .reasoning import EvidenceGroundedReasoner
from .retrieval_bm25 import BM25EvidenceTool, BM25Retriever
from .tools import ToolRegistry


@dataclass(frozen=True)
class Turn:
    decision: str
    claims: tuple[tuple[str, tuple[str, ...]], ...] = ()
    requested: tuple[str, ...] = ()
    tokens: int | None = None
    explanation: str = "synthetic fixture"


@dataclass(frozen=True)
class Case:
    case_id: str
    question: str
    records: tuple[tuple[str, dict[str, str]], ...]
    relevant_ids: frozenset[str] | None
    turns: tuple[Turn, ...]
    expected_decision: str
    expected_claims: tuple[tuple[str, tuple[str, ...]], ...] = ()
    max_tool_calls: int = 4
    top_k: int = 10
    context_records: int = 64
    tool_context_records: int = 64
    source: str = "synthetic.jsonl"
    field: str = "summary"
    dataset_version: str = "synthetic-v1"
    snapshot: int = 3
    allowed_snapshots: tuple[int, ...] = (3,)
    fixture_type: str = "controller_contract"


class ScriptedProvider:
    """Deterministic orchestration fixture; outcomes are authored, not model quality."""
    provider_id = "synthetic-scripted-provider-v1"
    model_id = "synthetic-script"

    def __init__(self, turns: tuple[Turn, ...]):
        self.turns = turns
        self.requests: list[ProviderRequest] = []
        self.index = 0

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        self.requests.append(request)
        turn = self.turns[min(self.index, len(self.turns) - 1)]
        self.index += 1
        return ProviderResponse(self.model_id, {
            "decision": turn.decision,
            "claims": [{"text": text, "evidence_aliases": list(aliases)} for text, aliases in turn.claims],
            "explanation": turn.explanation,
            "requested_evidence": list(turn.requested), "escalation_reason": "",
            "uncertainty": {"fixture": "scripted"},
        }, "stop", tokens=turn.tokens or 0, metadata={"fixture_usage": "reported" if turn.tokens is not None else "unknown"})


def _id(record_key: str) -> str:
    return f"synthetic.jsonl:{record_key}:summary:snapshot:3"


def _canonical_evidence_id(reference: EvidenceReference) -> str:
    """Use the complete identity carried by the validated reference."""
    return f"{reference.source}:{reference.record_key}:{reference.field}:snapshot:{reference.snapshot}"


def default_cases() -> tuple[Case, ...]:
    return (
        Case("sufficient_act", "alpha", (("a", {"summary": "alpha supported finding"}),), frozenset({_id("a")}),
             (Turn("ACT", (("Supported alpha", ("E1",)),), tokens=12),), "ACT", (("Supported alpha", (_id("a"),)),), fixture_type="comparative_quality"),
        Case("useful_followup", "alpha", (("a", {"summary": "alpha initial clue"}), ("b", {"summary": "beta corroboration"})), frozenset({_id("a"), _id("b")}),
             (Turn("ACQUIRE_INFORMATION", requested=("beta",), tokens=10), Turn("ACT", (("Beta corroborates", ("E2",)),), tokens=9)), "ACT", (("Beta corroborates", (_id("b"),)),), fixture_type="comparative_quality"),
        Case("duplicate_only", "alpha", (("a", {"summary": "alpha beta initial clue"}),), frozenset({_id("a")}),
             (Turn("ACQUIRE_INFORMATION", requested=("beta",)), Turn("ACT", (("Alpha finding", ("E1",)),))), "DEFER"),
        Case("tool_context_excludes", "alpha", (("a", {"summary": "alpha first"}), ("b", {"summary": "alpha second"})), frozenset({_id("a"), _id("b")}),
             (Turn("DEFER"),), "DEFER", tool_context_records=1),
        Case("accumulated_context_excludes", "alpha", (("a", {"summary": "alpha first"}), ("b", {"summary": "beta new"})), frozenset({_id("a"), _id("b")}),
             (Turn("ACQUIRE_INFORMATION", requested=("beta",)), Turn("ACT", (("Beta finding", ("E2",)),))), "DEFER", context_records=1),
        Case("no_match_defer", "absent", (("a", {"summary": "alpha"}),), frozenset(), (Turn("DEFER"),), "DEFER"),
        Case("budget_stops", "alpha", (("a", {"summary": "alpha"}), ("b", {"summary": "beta"})), frozenset({_id("a"), _id("b")}),
             (Turn("ACQUIRE_INFORMATION", requested=("beta",)), Turn("ACT")), "DEFER", max_tool_calls=1),
        Case("invalid_followup", "alpha", (("a", {"summary": "alpha"}),), frozenset({_id("a")}),
             (Turn("ACQUIRE_INFORMATION", requested=("   ",)),), "DEFER"),
        Case("repeated_terms", "suspicious transfer", (("a", {"summary": "suspicious transfer"}),), frozenset({_id("a")}),
             (Turn("ACQUIRE_INFORMATION", requested=("TRANSFER suspicious suspicious",)),), "DEFER"),
        Case("irrelevant_followup", "alpha", (("a", {"summary": "alpha clue"}), ("b", {"summary": "beta irrelevant"})), frozenset({_id("a")}),
             (Turn("ACQUIRE_INFORMATION", requested=("beta",)), Turn("ACT", (("Unsupported expectation", ("E2",)),))), "DEFER", fixture_type="comparative_quality"),
        Case("direct_defer", "alpha", (("a", {"summary": "alpha ambiguous"}),), frozenset({_id("a")}), (Turn("DEFER"),), "DEFER"),
    )


def _metric(case: Case, state: AgentState, trace: Any, provider: ScriptedProvider, elapsed: float) -> dict[str, Any]:
    summary = state.investigation_summary
    # This is intentionally the sole source of reasoning visibility.
    visible = summary.get("model_visible_evidence")
    visible_ids = tuple(visible.get("canonical_ids", ())) if isinstance(visible, dict) else None
    rounds = [dict(row) for row in summary.get("rounds", ())]
    final_claims = []
    for claim in state.decision_report.claims if state.decision_report else ():
        claim_ids = tuple(sorted(_canonical_evidence_id(ref) for ref in claim.references))
        first = {canonical: next((row.get("round") for row in rounds if canonical in row.get("model_visible_evidence_ids", ())), None) for canonical in claim_ids}
        final_claims.append({"text": claim.text, "canonical_evidence_ids": claim_ids, "first_visible_round": first})
    expected_claim_set: set[tuple[str, tuple[str, ...]]] = {(text, tuple(sorted(ids))) for text, ids in case.expected_claims}
    actual_claim_set: set[tuple[str, tuple[str, ...]]] = {
        (str(item["text"]), tuple(sorted(item["canonical_evidence_ids"]))) for item in final_claims
    }
    matched_expected = expected_claim_set & actual_claim_set
    missing_expected = expected_claim_set - actual_claim_set
    unexpected_actual = actual_claim_set - expected_claim_set
    expected_refs_by_text: dict[str, set[tuple[str, ...]]] = {}
    actual_refs_by_text: dict[str, set[tuple[str, ...]]] = {}
    for expected_text, expected_refs in expected_claim_set:
        expected_refs_by_text.setdefault(expected_text, set()).add(expected_refs)
    for actual_text, actual_refs in actual_claim_set:
        actual_refs_by_text.setdefault(actual_text, set()).add(actual_refs)
    incorrect_reference_texts = sorted(
        text for text in expected_refs_by_text.keys() & actual_refs_by_text.keys()
        if expected_refs_by_text[text].isdisjoint(actual_refs_by_text[text])
    )
    visible_id_set: set[str] = set(visible_ids or ())
    relevant = case.relevant_ids
    retrieved = summary.get("retrieved_evidence", {})
    acquired = summary.get("acquired_evidence", {})
    events = trace.events
    return {
        "decision": state.decision.value if state.decision else None,
        "termination_reason": summary.get("termination_reason"),
        "retrieval_rounds_attempted": sum(bool(row.get("attempted")) for row in rounds),
        "retrieval_rounds_completed": sum(bool(row.get("completed")) for row in rounds),
        "tool_calls": sum(event.event == "tool_call" for event in events),
        "reasoning_calls": summary.get("reasoning_invocation_count", len(provider.requests)),
        "unique_retrieved_evidence": retrieved.get("unique_count"),
        "unique_acquired_evidence": acquired.get("unique_count"),
        "unique_model_visible_evidence": len(visible_id_set) if visible_ids is not None else None,
        "model_visible_evidence_ids": sorted(visible_id_set) if visible_ids is not None else None,
        "per_round_new_visible_evidence": [list(row.get("per_round_new_visible_evidence_ids", ())) for row in rounds],
        "rounds": rounds,
        "final_claims": final_claims,
        "expected_decision_correct": state.decision is not None and state.decision.value == case.expected_decision,
        "expected_claims_exactly_supported": actual_claim_set == expected_claim_set,
        "claim_scoring": {
            "matched_expected_claims": [{"text": text, "canonical_evidence_ids": refs} for text, refs in sorted(matched_expected)],
            "missing_expected_claims": [{"text": text, "canonical_evidence_ids": refs} for text, refs in sorted(missing_expected)],
            "unexpected_extra_claims": [{"text": text, "canonical_evidence_ids": refs} for text, refs in sorted(unexpected_actual)],
            "correct_text_incorrect_evidence_references": [
                {"text": text, "expected_reference_sets": sorted(expected_refs_by_text[text]), "actual_reference_sets": sorted(actual_refs_by_text[text])}
                for text in incorrect_reference_texts
            ],
        },
        "evidence_coverage": (len(visible_id_set & set(relevant)) / len(relevant)) if visible_ids is not None and relevant else (1.0 if visible_ids is not None and relevant == frozenset() else None),
        "known_token_usage": summary.get("reported_reasoning_tokens", 0),
        "unknown_token_usage_count": summary.get("unknown_reasoning_usage_count", 0),
        "timing": {"synthetic_fixture_wall_clock_seconds": elapsed, "interpretation": "Python harness and deterministic fixture overhead; not model latency"},
    }


def _run_arm(case: Case, max_rounds: int, *, overrides: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    overrides = dict(overrides or {})
    refs = tuple(EvidenceReference(case.source, key, case.field, case.dataset_version, case.snapshot) for key, _ in case.records)
    records = tuple(record for _, record in case.records)
    retriever = BM25Retriever(refs, records, dataset_version=case.dataset_version, snapshot=case.snapshot,
                              k1=overrides.get("k1", 1.5), b=overrides.get("b", 0.75))
    tool = BM25EvidenceTool(retriever, case_id=case.case_id,
                            max_top_k=overrides.get("max_top_k", 10),
                            max_context_records=overrides.get("tool_context_records", case.tool_context_records),
                            max_context_bytes=overrides.get("tool_context_bytes", 12_000),
                            max_query_chars=overrides.get("max_query_chars", 512))
    registry = ToolRegistry()
    registry.register(tool)
    context = ExecutionContext(case.case_id, case.dataset_version, case.snapshot, case.allowed_snapshots,
                               labels_allowed=overrides.get("labels_allowed", False),
                               future_observations_allowed=overrides.get("future_observations_allowed", False))
    budget = ResourceBudget(max_iterations=overrides.get("max_iterations", 8),
                            max_tool_calls=overrides.get("max_tool_calls", case.max_tool_calls),
                            max_retries=overrides.get("max_retries", 2), max_tokens=overrides.get("max_tokens", 4000),
                            max_cost=overrides.get("max_cost", 1.0), max_seconds=overrides.get("max_seconds", 30),
                            acquisition_max_seconds=overrides.get("acquisition_max_seconds"),
                            reporting_reserve_seconds=overrides.get("reporting_reserve_seconds", 0.0),
                            reporting_max_seconds=overrides.get("reporting_max_seconds"))
    ledger = BudgetLedger(budget)
    state = AgentState(case.question, context, ledger)
    provider = ScriptedProvider(case.turns)
    reasoner = EvidenceGroundedReasoner(provider, max_output_tokens=overrides.get("max_output_tokens", 256))
    strategy = BM25InvestigationStrategy("bm25_evidence", case.case_id, case.question, reasoner,
                                         max_acquisition_rounds=max_rounds,
                                         max_reasoning_calls=overrides.get("max_reasoning_calls", 4),
                                         max_query_chars=overrides.get("strategy_max_query_chars", 512),
                                         top_k=overrides.get("top_k", case.top_k),
                                         max_context_records=overrides.get("context_records", case.context_records),
                                         max_context_bytes=overrides.get("context_bytes", 12_000))
    start = time.perf_counter()
    trace = ExecutionController(registry).run(state, strategy)
    elapsed = time.perf_counter() - start
    corpus_identity = [{"reference": {"source": ref.source, "record_key": ref.record_key, "field": ref.field,
                                       "dataset_version": ref.dataset_version, "snapshot": ref.snapshot,
                                       "as_of": ref.as_of, "lineage": ref.lineage}, "record": dict(record)}
                       for _, ref, record, _ in retriever._documents]
    provider_config = {"identity": provider.provider_id,
                       "model_id": provider.model_id, "scripted_turns": [asdict(turn) for turn in provider.turns]}
    effective = {
        "case_id": case.case_id, "initial_question": state.objective,
        "evidence_corpus_sha256": hashlib.sha256(json.dumps(corpus_identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "execution_permissions": asdict(context),
        "retrieval": {"dataset_version": retriever.dataset_version, "snapshot": retriever.snapshot,
                      "k1": retriever.k1, "b": retriever.b, "top_k": strategy.top_k,
                      "max_top_k": tool.max_top_k, "tool_context_records": tool.max_context_records,
                      "tool_context_bytes": tool.max_context_bytes, "max_query_chars": tool.max_query_chars},
        "reasoning_context": {"max_records": strategy.max_context_records, "max_bytes": strategy.max_context_bytes,
                              "max_query_chars": strategy.max_query_chars},
        "controller_budget": asdict(ledger.budget),
        "reasoning": {"max_reasoning_calls": strategy.max_reasoning_calls,
                      "max_output_tokens": reasoner.max_output_tokens},
        "provider": provider_config,
        "strategy": {"max_acquisition_rounds": strategy.max_acquisition_rounds},
    }
    return _metric(case, state, trace, provider, elapsed), effective


def _run(case: Case, max_rounds: int) -> dict[str, Any]:
    """Compatibility helper exposing case metrics without arm configuration."""
    return _run_arm(case, max_rounds)[0]


def _configuration_capture_status(configuration: dict[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Check that every comparison-relevant effective setting was captured."""
    required = {
        "case_id": ("case_id",),
        "initial_question": ("initial_question",),
        "evidence_corpus_sha256": ("evidence_corpus_sha256",),
        "execution_permissions": ("case_id", "dataset_version", "observation_snapshot", "allowed_snapshots", "labels_allowed", "future_observations_allowed"),
        "retrieval": ("dataset_version", "snapshot", "k1", "b", "top_k", "max_top_k", "tool_context_records", "tool_context_bytes", "max_query_chars"),
        "reasoning_context": ("max_records", "max_bytes", "max_query_chars"),
        "controller_budget": tuple(asdict(ResourceBudget()).keys()),
        "reasoning": ("max_reasoning_calls", "max_output_tokens"),
        "provider": ("identity", "model_id", "scripted_turns"),
        "strategy": ("max_acquisition_rounds",),
    }
    missing = []
    for section, keys in required.items():
        value = configuration.get(section)
        if isinstance(keys, tuple) and section not in {"execution_permissions", "retrieval", "reasoning_context", "controller_budget", "reasoning", "provider", "strategy"}:
            if section not in configuration:
                missing.append(section)
        elif not isinstance(value, dict):
            missing.append(section)
        else:
            missing.extend(f"{section}.{key}" for key in keys if key not in value)
    return not missing, tuple(missing)


def run_comparison(cases: tuple[Case, ...] | None = None, *,
                   arm_overrides: dict[str, dict[str, dict[str, Any]]] | None = None) -> dict[str, Any]:
    cases = default_cases() if cases is None else cases
    rows: list[dict[str, Any]] = []
    for case in cases:
        overrides = (arm_overrides or {}).get(case.case_id, {})
        single, single_config = _run_arm(case, 1, overrides=overrides.get("single_pass"))
        iterative, iterative_config = _run_arm(case, 2, overrides=overrides.get("iterative"))
        single_complete, single_missing = _configuration_capture_status(single_config)
        iterative_complete, iterative_missing = _configuration_capture_status(iterative_config)
        single_canonical = json.dumps(single_config, sort_keys=True, separators=(",", ":"))
        iterative_canonical = json.dumps(iterative_config, sort_keys=True, separators=(",", ":"))
        single_comparable, iterative_comparable = dict(single_config), dict(iterative_config)
        single_comparable["strategy"] = {k: v for k, v in single_config["strategy"].items() if k != "max_acquisition_rounds"}
        iterative_comparable["strategy"] = {k: v for k, v in iterative_config["strategy"].items() if k != "max_acquisition_rounds"}
        single_matched = json.dumps(single_comparable, sort_keys=True, separators=(",", ":"))
        iterative_matched = json.dumps(iterative_comparable, sort_keys=True, separators=(",", ":"))
        paired_verified = single_complete and iterative_complete and single_matched == iterative_matched
        single_hash = hashlib.sha256(single_canonical.encode()).hexdigest()
        iterative_hash = hashlib.sha256(iterative_canonical.encode()).hexdigest()
        single_matched_hash = hashlib.sha256(single_matched.encode()).hexdigest()
        iterative_matched_hash = hashlib.sha256(iterative_matched.encode()).hexdigest()
        c1, c2 = single["expected_decision_correct"], iterative["expected_decision_correct"]
        claim1, claim2 = single["expected_claims_exactly_supported"], iterative["expected_claims_exactly_supported"]
        rows.append({"case_id": case.case_id, "fixture_type": case.fixture_type,
                     "expectations": {"decision": case.expected_decision, "claims": case.expected_claims, "relevant_evidence_ids": sorted(case.relevant_ids) if case.relevant_ids is not None else None},
                     "paired_conditions_verified": paired_verified,
                     "configuration_capture": {"single_pass_complete": single_complete, "iterative_complete": iterative_complete,
                                                 "single_pass_missing_fields": single_missing, "iterative_missing_fields": iterative_missing},
                     "effective_configurations": {"single_pass": single_config, "iterative": iterative_config},
                     "canonical_configuration_json": {"single_pass": single_canonical, "iterative": iterative_canonical},
                     "configuration_sha256": {"single_pass": single_hash, "iterative": iterative_hash},
                     "paired_comparable_configuration_sha256": {"single_pass": single_matched_hash, "iterative": iterative_matched_hash},
                     "intentional_strategy_difference": "max_acquisition_rounds: 1 vs 2", "strategies": {"single_pass": single, "iterative": iterative},
                     "comparison": {"decision_correctness_change": "improved" if not c1 and c2 else "worsened" if c1 and not c2 else "unchanged", "claim_expectation_change": "improved" if not claim1 and claim2 else "worsened" if claim1 and not claim2 else "unchanged", "tool_call_delta": iterative["tool_calls"]-single["tool_calls"], "reasoning_call_delta": iterative["reasoning_calls"]-single["reasoning_calls"], "known_token_delta": iterative["known_token_usage"]-single["known_token_usage"], "unknown_token_usage_delta": iterative["unknown_token_usage_count"]-single["unknown_token_usage_count"], "evidence_coverage_delta": None if single["evidence_coverage"] is None or iterative["evidence_coverage"] is None else iterative["evidence_coverage"]-single["evidence_coverage"], "synthetic_fixture_wall_clock_seconds_delta": iterative["timing"]["synthetic_fixture_wall_clock_seconds"]-single["timing"]["synthetic_fixture_wall_clock_seconds"]}})
    improved = [r["case_id"] for r in rows if r["comparison"]["decision_correctness_change"] == "improved"]
    worsened = [r["case_id"] for r in rows if r["comparison"]["decision_correctness_change"] == "worsened"]
    return {"schema_version": "1.0", "evaluation_type": "synthetic_scripted_orchestration", "strategy_configs": {"single_pass": {"max_acquisition_rounds": 1}, "iterative": {"max_acquisition_rounds": 2}},
            "cases": rows, "aggregate": {"case_count": len(rows), "decision_correctness_improved_cases": improved, "decision_correctness_worsened_cases": worsened,
            "decision_correctness_unchanged_cases": [r["case_id"] for r in rows if r["comparison"]["decision_correctness_change"] == "unchanged"],
            "additional_tool_call_cases": [r["case_id"] for r in rows if r["comparison"]["tool_call_delta"] > 0],
            "additional_reasoning_call_cases": [r["case_id"] for r in rows if r["comparison"]["reasoning_call_delta"] > 0]},
            "limitations": ["Outcomes are scripted to exercise orchestration; they do not measure independent reasoning quality.", "Synthetic cases are small and do not support statistical significance or real-world fraud-detection claims.", "Token usage is reported only when configured by a fixture; timing includes local harness overhead, not model runtime.", "Evidence counts and coverage are not themselves investigation-quality scores."]}


def main() -> None:
    print(json.dumps(run_comparison(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
