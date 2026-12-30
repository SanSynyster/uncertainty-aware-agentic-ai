"""Synthetic-only contract tests for deterministic BM25 retrieval."""

from __future__ import annotations

import math

import pytest

from packages.agent_core.contracts import EvidenceReference, ExecutionContext
from packages.agent_core.retrieval_bm25 import BM25EvidenceTool, BM25Retriever


def reference(key: str, *, source: str = "fixture", snapshot: int = 5, version: str = "synthetic-v1") -> EvidenceReference:
    return EvidenceReference(source, key, "text", version, snapshot, lineage=(f"lineage-{key}",))


def retriever(entries, *, snapshot: int = 5, version: str = "synthetic-v1", **options) -> BM25Retriever:
    refs, records = zip(*entries, strict=True) if entries else ((), ())
    return BM25Retriever(refs, records, dataset_version=version, snapshot=snapshot, **options)


def test_bm25_ranks_relevant_records_and_respects_top_k() -> None:
    index = retriever([
        (reference("broad"), {"text": "account transfer routine"}),
        (reference("specific"), {"text": "account alert alert suspicious transfer"}),
        (reference("other"), {"text": "merchant settlement"}),
    ])
    results = index.retrieve("alert suspicious", top_k=1)
    assert len(results) == 1
    assert results[0].reference.record_key == "specific"
    assert results[0].document_id.endswith("specific:text:snapshot:5")
    single_document = retriever([(reference("numeric"), {"text": "term"})])
    assert single_document.retrieve("term")[0].score == pytest.approx(math.log1p(1 / 3))
    assert len(index.retrieve("account", top_k=2)) == 2
    assert index.retrieve("alert suspicious", top_k=0) == ()


def test_search_reports_total_matches_and_top_k_exclusions() -> None:
    index = retriever([
        (reference("a"), {"text": "signal one"}),
        (reference("b"), {"text": "signal two"}),
        (reference("c"), {"text": "signal three"}),
        (reference("other"), {"text": "unrelated"}),
    ])
    response = index.search("signal", top_k=2)
    assert response.total_matches == 3
    assert response.returned_count == 2
    assert response.excluded_by_top_k == 1
    zero = index.search("signal", top_k=0)
    assert (zero.total_matches, zero.returned_count, zero.excluded_by_top_k) == (3, 0, 3)
    assert index.retrieve("signal", top_k=2) == response.results


def test_ties_are_stable_by_canonical_evidence_identifier_and_repeatable() -> None:
    index = retriever([
        (reference("z"), {"text": "shared term"}),
        (reference("a"), {"text": "shared term"}),
    ])
    first = index.retrieve("shared")
    second = index.retrieve("shared")
    assert [row.document_id for row in first] == [row.document_id for row in second]
    assert [row.reference.record_key for row in first] == ["a", "z"]
    assert [row.score for row in first] == [row.score for row in second]


def test_duplicate_or_ambiguous_canonical_ids_are_rejected() -> None:
    same_id = reference("duplicate")
    ambiguous = EvidenceReference(
        same_id.source,
        same_id.record_key,
        same_id.field,
        same_id.dataset_version,
        same_id.snapshot,
        as_of="different timestamp",
        lineage=("different lineage",),
    )
    with pytest.raises(ValueError, match="duplicate or ambiguous"):
        retriever([(same_id, {"text": "one"}), (ambiguous, {"text": "one"})])


@pytest.mark.parametrize("k1", [0, -1, float("nan"), float("inf"), True, "1.5"])
def test_invalid_k1_is_rejected(k1) -> None:
    with pytest.raises(ValueError, match="k1"):
        retriever([], k1=k1)


@pytest.mark.parametrize("b", [-0.01, 1.01, float("nan"), float("inf"), True, "0.75"])
def test_invalid_b_is_rejected(b) -> None:
    with pytest.raises(ValueError, match="b must"):
        retriever([], b=b)


@pytest.mark.parametrize("k1,b", [(0.01, 0.0), (2.0, 1.0), (1.5, 0.75)])
def test_valid_bm25_parameters_are_numeric_and_finite(k1, b) -> None:
    index = retriever([(reference("one"), {"text": "signal"})], k1=k1, b=b)
    result = index.retrieve("signal")[0]
    assert isinstance(result.score, float)
    assert math.isfinite(result.score)
    assert result.score > 0


def test_dataset_and_snapshot_boundaries_reject_incompatible_evidence() -> None:
    with pytest.raises(ValueError, match="dataset_version"):
        retriever([(reference("wrong", version="other-v1"), {"text": "x"})])
    with pytest.raises(ValueError, match="observation boundary"):
        retriever([(reference("future", snapshot=6), {"text": "x"})], snapshot=5)
    older = retriever([(reference("older", snapshot=4), {"text": "x"})], snapshot=5)
    assert older.retrieve("x")[0].reference.snapshot == 4


def test_empty_documents_queries_and_zero_match_are_well_defined() -> None:
    index = retriever([
        (reference("empty"), {"text": ""}),
        (reference("empty-object"), {}),
        (reference("present"), {"text": "known term"}),
    ])
    assert index.retrieve("") == ()
    assert index.retrieve("  \n") == ()
    assert index.retrieve("absent") == ()
    assert index.retrieve("known")[0].reference.record_key == "present"
    assert retriever([]).retrieve("anything") == ()
    assert retriever([(reference("only-empty"), {})]).retrieve("anything") == ()


def test_whole_record_indexing_does_not_relabel_provenance_field() -> None:
    index = retriever([(reference("whole-record"), {"field_a": "needle", "field_b": "other"})])
    result = index.retrieve("needle")[0]
    assert result.reference.field == "text"
    assert "needle" not in result.record.get("field_b", "")
    assert "field" in BM25EvidenceTool.contract.description
    assert "not a claim" in BM25EvidenceTool.contract.description


def test_unicode_casefold_and_repeated_query_terms_are_deterministic() -> None:
    index = retriever([
        (reference("unicode"), {"text": "CAFÉ 東京"}),
        (reference("plain"), {"text": "café"}),
    ])
    unicode_results = index.retrieve("café 東京")
    assert unicode_results[0].reference.record_key == "unicode"
    repeated_once = index.retrieve("café")[0].score
    repeated_twice = index.retrieve("café café")[0].score
    assert repeated_twice == pytest.approx(2 * repeated_once)


def test_results_preserve_references_and_context_alias_order() -> None:
    first_ref = reference("top")
    second_ref = reference("next")
    index = retriever([
        (second_ref, {"text": "signal"}),
        (first_ref, {"text": "signal signal"}),
    ])
    results = index.retrieve("signal")
    refs, records = index.context_inputs(results)
    assert refs == (first_ref, second_ref)
    assert records == ({"text": "signal signal"}, {"text": "signal"})
    context = index.build_context("signal", top_k=2)
    rows = context.as_prompt_payload()["evidence"]
    assert [row["record_key"] for row in rows] == ["top", "next"]
    assert context.aliases.resolve("E1") == first_ref
    assert context.aliases.resolve("E2") == second_ref


def test_context_byte_truncation_keeps_higher_ranked_result() -> None:
    top_ref = reference("top")
    lower_ref = reference("lower")
    large_lower = "signal " + ("padding " * 100)
    index = retriever([
        (lower_ref, {"text": large_lower}),
        (top_ref, {"text": "signal signal"}),
    ])
    ranked = index.retrieve("signal")
    assert ranked[0].reference == top_ref
    single = index.build_context("signal", top_k=1)
    bounded = index.build_context("signal", top_k=2, max_bytes=single.context_bytes + 20)
    rows = bounded.as_prompt_payload()["evidence"]
    assert bounded.truncated
    assert bounded.omitted_records == 1
    assert bounded.context_bytes <= single.context_bytes + 20
    assert [row["record_key"] for row in rows] == ["top"]


def test_index_snapshots_input_records_for_repeatable_results() -> None:
    record = {"text": "original needle"}
    index = retriever([(reference("stable"), record)])
    record["text"] = "changed unrelated"
    first = index.retrieve("needle")
    second = index.retrieve("needle")
    assert first == second
    assert first[0].record == {"text": "original needle"}


def test_case_bound_tool_filters_snapshots_and_accounts_context_limits() -> None:
    refs = (
        reference("allowed-a", snapshot=1),
        reference("blocked", snapshot=2),
        reference("allowed-b", snapshot=3),
    )
    records = (
        {"text": "needle short"},
        {"text": "needle forbidden"},
        {"text": "needle " + ("padding " * 80)},
    )
    index = BM25Retriever(refs, records, dataset_version="synthetic-v1", snapshot=3)
    tool = BM25EvidenceTool(
        index,
        case_id="case-a",
        max_top_k=2,
        max_context_records=1,
        max_context_bytes=12_000,
    )
    context = ExecutionContext("case-a", "synthetic-v1", 3, (1, 3))
    result = tool.invoke({"case_id": "case-a", "query": "needle", "top_k": 2}, context)

    assert result.failure is None
    assert [reference.record_key for reference in result.evidence] == ["allowed-a"]
    metadata = result.payload["retrieval_metadata"]
    assert metadata["total_matches"] == 2
    assert metadata["returned_count"] == 2
    assert metadata["excluded_by_top_k"] == 0
    assert metadata["context_excluded_count"] == 1
    assert metadata["context_truncated"] is True
    assert metadata["context_duplicate_count"] == 0
    assert metadata["context_tool_calls"] == 1
    assert metadata["context_bytes"] > 0


def test_case_bound_tool_rejects_case_and_dataset_mismatches() -> None:
    index = retriever([(reference("one"), {"text": "needle"})])
    tool = BM25EvidenceTool(index, case_id="case-a")
    wrong_case = tool.invoke(
        {"case_id": "case-b", "query": "needle"},
        ExecutionContext("case-b", "synthetic-v1", 5, (5,)),
    )
    wrong_dataset = tool.invoke(
        {"case_id": "case-a", "query": "needle"},
        ExecutionContext("case-a", "other-v1", 5, (5,)),
    )
    assert wrong_case.failure is not None and wrong_case.failure.code == "case_mismatch"
    assert wrong_dataset.failure is not None and wrong_dataset.failure.code == "dataset_mismatch"
    assert wrong_case.evidence == wrong_dataset.evidence == ()
