r"""Deterministic BM25 ranking over local, provenance-bearing evidence records.

Tokenization applies Unicode ``casefold`` followed by ``[\w]+`` matching. It
does not stem, remove stop words, normalize accents, or call external services.
Record mappings are traversed by sorted key, lists by original order, and both
keys and scalar values contribute terms. Retrieval is pinned to one dataset
version and an observation-snapshot upper bound.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Mapping, Sequence

from .contracts import (
    EvidenceReference,
    ExecutionContext,
    ToolContract,
    ToolFailure,
    ToolResult,
)
from .evidence_context import EvidenceContext, build_evidence_context

_TOKEN_PATTERN = re.compile(r"[\w]+", flags=re.UNICODE)


def tokenize(text: str) -> tuple[str, ...]:
    """Return Unicode word tokens, case-insensitive through ``casefold``."""
    if not isinstance(text, str):
        raise TypeError("text to tokenize must be a string")
    return tuple(_TOKEN_PATTERN.findall(text.casefold()))


def _record_text(value: object) -> str:
    """Flatten JSON-like record content deterministically for tokenization."""
    if isinstance(value, Mapping):
        parts: list[str] = []
        for key in sorted(value):
            if not isinstance(key, str):
                raise ValueError("evidence record object keys must be strings")
            parts.append(key)
            parts.append(_record_text(value[key]))
        return " ".join(parts)
    if isinstance(value, (list, tuple)):
        return " ".join(_record_text(item) for item in value)
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("evidence record numbers must be finite")
        return str(value)
    raise ValueError("evidence records must contain JSON-like values")


def _copy_record(record: Mapping[str, object]) -> Mapping[str, object]:
    try:
        copied = json.loads(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("evidence records must contain finite JSON values") from exc
    if not isinstance(copied, dict):
        raise ValueError("each evidence record must serialize as a JSON object")
    return copied


def _canonical_identifier(reference: EvidenceReference) -> str:
    """Match the existing case-local citation identity for stable tie breaks."""
    return (
        f"{reference.source}:{reference.record_key}:{reference.field}:"
        f"snapshot:{reference.snapshot}"
    )


@dataclass(frozen=True)
class BM25Result:
    """One ranked original record and its exact existing evidence reference."""

    document_id: str
    reference: EvidenceReference
    record: Mapping[str, object]
    score: float


@dataclass(frozen=True)
class BM25SearchResponse:
    """Ranked results plus scoped counts. Zero authorized documents means the
    context permitted no indexed documents; zero matches means permitted
    documents existed but none matched the non-empty query.
    """

    results: tuple[BM25Result, ...]
    total_matches: int
    returned_count: int
    excluded_by_top_k: int
    authorized_document_count: int
    query_term_count: int
    outcome_code: str


class BM25Retriever:
    """Small in-memory BM25 index over aligned evidence references and records."""

    def __init__(
        self,
        references: Sequence[EvidenceReference],
        records: Sequence[Mapping[str, object]],
        *,
        dataset_version: str,
        snapshot: int,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if len(references) != len(records):
            raise ValueError("each evidence reference must have exactly one record")
        if not isinstance(dataset_version, str) or not dataset_version.strip():
            raise ValueError("dataset_version is required")
        if not isinstance(snapshot, int) or isinstance(snapshot, bool) or snapshot < 0:
            raise ValueError("snapshot must be a non-negative integer")
        if not isinstance(k1, (int, float)) or isinstance(k1, bool) or not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be a finite number greater than zero")
        if not isinstance(b, (int, float)) or isinstance(b, bool) or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be a finite number between zero and one")

        indexed: list[tuple[str, EvidenceReference, Mapping[str, object], tuple[str, ...]]] = []
        identifiers: set[str] = set()
        for reference, record in zip(references, records, strict=True):
            if not isinstance(reference, EvidenceReference):
                raise ValueError("references must be EvidenceReference values")
            if reference.dataset_version != dataset_version:
                raise ValueError("evidence reference dataset_version does not match retriever")
            if reference.snapshot is None or reference.snapshot > snapshot:
                raise ValueError("evidence reference is outside the observation boundary")
            if not isinstance(record, Mapping):
                raise ValueError("each evidence record must be a mapping")
            record = _copy_record(record)
            identifier = _canonical_identifier(reference)
            if identifier in identifiers:
                raise ValueError(f"duplicate or ambiguous evidence identifier: {identifier}")
            identifiers.add(identifier)
            tokens = tokenize(_record_text(record))
            indexed.append((identifier, reference, record, tokens))

        self.dataset_version = dataset_version
        self.snapshot = snapshot
        self.k1 = float(k1)
        self.b = float(b)
        self._documents = tuple(indexed)
        self._document_frequency: Counter[str] = Counter(
            term for _, _, _, tokens in self._documents for term in set(tokens)
        )
        self._average_length = (
            sum(len(tokens) for _, _, _, tokens in self._documents) / len(self._documents)
            if self._documents
            else 0.0
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        reference_filter: Callable[[EvidenceReference], bool] | None = None,
        post_rank_filter: Callable[[BM25Result], bool] | None = None,
    ) -> BM25SearchResponse:
        """Rank positive matches in an optional permitted-reference scope.

        Indexing is over each complete JSON-like record: sorted object keys and
        every scalar value contribute terms. A returned reference's ``field``
        identifies provenance; it does not assert that the query matched that
        exact field.
        """
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        documents = (
            self._documents
            if reference_filter is None
            else tuple(row for row in self._documents if reference_filter(row[1]))
        )
        query_terms = tokenize(query)
        if not query_terms:
            return BM25SearchResponse((), 0, 0, 0, len(documents), 0, "empty_query")
        if not documents:
            return BM25SearchResponse((), 0, 0, 0, 0, len(query_terms), "no_authorized_evidence")

        term_counts = Counter(query_terms)
        count = len(documents)
        if reference_filter is None:
            document_frequency = self._document_frequency
        else:
            document_frequency = Counter(
                term for _, _, _, tokens in documents for term in set(tokens)
            )
        average_length = sum(len(row[3]) for row in documents) / count
        ranked: list[BM25Result] = []
        for identifier, reference, record, tokens in documents:
            frequencies = Counter(tokens)
            length = len(tokens)
            score = 0.0
            for term, query_frequency in term_counts.items():
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue
                df = document_frequency[term]
                inverse_frequency = math.log1p(
                    (count - df + 0.5) / (df + 0.5)
                )
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * length / average_length
                )
                score += query_frequency * inverse_frequency * (
                    frequency * (self.k1 + 1.0) / denominator
                )
            if score > 0.0:
                ranked.append(BM25Result(identifier, reference, _copy_record(record), score))

        ranked.sort(key=lambda result: (-result.score, result.document_id))
        if post_rank_filter is not None:
            ranked = [result for result in ranked if post_rank_filter(result)]
        total_matches = len(ranked)
        results = tuple(ranked[:top_k])
        excluded = total_matches - len(results)
        return BM25SearchResponse(
            results=results,
            total_matches=total_matches,
            returned_count=len(results),
            excluded_by_top_k=excluded,
            authorized_document_count=len(documents),
            query_term_count=len(query_terms),
            outcome_code=("no_matching_evidence" if total_matches == 0 else "top_k_limited" if excluded else "complete"),
        )

    def retrieve(self, query: str, *, top_k: int = 10) -> tuple[BM25Result, ...]:
        """Backward-compatible ranked-results API."""
        return self.search(query, top_k=top_k).results

    @staticmethod
    def context_inputs(
        results: Sequence[BM25Result],
    ) -> tuple[tuple[EvidenceReference, ...], tuple[Mapping[str, object], ...]]:
        """Convert ranked results to the exact ordered inputs expected by context."""
        return tuple(result.reference for result in results), tuple(result.record for result in results)

    def build_context(
        self,
        query: str,
        *,
        top_k: int = 10,
        tool_calls: int = 0,
        max_records: int = 64,
        max_bytes: int = 12_000,
    ) -> EvidenceContext:
        """Retrieve then delegate all bounds and provenance checks to context builder."""
        results = self.retrieve(query, top_k=top_k)
        references, records = self.context_inputs(results)
        return build_evidence_context(
            references,
            records,
            snapshot=self.snapshot,
            dataset_version=self.dataset_version,
            tool_calls=tool_calls,
            max_records=max_records,
            max_bytes=max_bytes,
        )


class BM25EvidenceTool:
    """Read-only BM25 acquisition adapter for one case-bound evidence index.

    The index must be constructed exclusively from the configured case's
    records. Invocation case and dataset versions are checked against the
    active ``ExecutionContext``; reference snapshots are filtered with its
    ``permits_snapshot`` method before ranking, so out-of-scope records cannot
    affect scores, counts, aliases, or reasoning context.
    """

    contract = ToolContract(
        name="bm25_evidence",
        description=(
            "Bounded, read-only retrieval over complete evidence records. Object keys and all scalar "
            "values are indexed; a returned reference field identifies provenance and is not a claim "
            "that the query matched that field. Searches are restricted to the configured case, "
            "active dataset version, and ExecutionContext-permitted snapshots."
        ),
        capabilities=("read_only", "bounded_results", "case_scoped", "snapshot_scoped"),
        input_fields=("query", "case_id", "top_k", "exclude_canonical_ids"),
        output_fields=(
            "evidence_context", "evidence_aliases", "retrieval_metadata",
        ),
        read_only=True,
    )

    def __init__(
        self,
        retriever: BM25Retriever,
        *,
        case_id: str,
        max_top_k: int = 10,
        max_context_records: int = 64,
        max_context_bytes: int = 12_000,
        max_query_chars: int = 512,
    ) -> None:
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("case_id is required")
        if not isinstance(max_top_k, int) or isinstance(max_top_k, bool) or not 1 <= max_top_k <= 64:
            raise ValueError("max_top_k must be an integer between 1 and 64")
        if not isinstance(max_context_records, int) or isinstance(max_context_records, bool) or max_context_records < 0:
            raise ValueError("max_context_records must be a non-negative integer")
        if not isinstance(max_context_bytes, int) or isinstance(max_context_bytes, bool) or max_context_bytes < 1:
            raise ValueError("max_context_bytes must be a positive integer")
        if not isinstance(max_query_chars, int) or isinstance(max_query_chars, bool) or max_query_chars < 1:
            raise ValueError("max_query_chars must be a positive integer")
        self.retriever = retriever
        self.case_id = case_id
        self.max_top_k = max_top_k
        self.max_context_records = max_context_records
        self.max_context_bytes = max_context_bytes
        self.max_query_chars = max_query_chars

    def invoke(self, arguments: dict[str, object], context: ExecutionContext) -> ToolResult:
        query = arguments.get("query")
        requested_case = arguments.get("case_id")
        top_k = arguments.get("top_k", self.max_top_k)
        if not isinstance(query, str) or len(query) > self.max_query_chars:
            return self._failure("invalid_query", "Query is missing or exceeds the configured length limit")
        if not isinstance(requested_case, str) or requested_case != context.case_id or requested_case != self.case_id:
            return self._failure("case_mismatch", "Requested case does not match the active evidence scope", query)
        if context.labels_allowed:
            return self._failure("invalid_context", "Evidence retrieval cannot receive ground-truth labels", query)
        if context.dataset_version != self.retriever.dataset_version:
            return self._failure("dataset_mismatch", "Index dataset version does not match the active context", query)
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 0 <= top_k <= self.max_top_k:
            return self._failure("result_limit_exceeded", "top_k is outside the configured result limit", query)
        exclusions_value = arguments.get("exclude_canonical_ids", ())
        if not isinstance(exclusions_value, (tuple, list)) or any(
            not isinstance(identity, str) or not identity.strip() for identity in exclusions_value
        ):
            return self._failure("invalid_exclusion_ids", "exclude_canonical_ids must be a string sequence", query)
        excluded_canonical_ids = set(exclusions_value)

        try:
            retrieval_started = time.perf_counter()
            authorized_document_count = sum(
                reference.snapshot is not None and context.permits_snapshot(reference.snapshot)
                for _, reference, _, _ in self.retriever._documents
            )
            excluded_canonical_count = sum(
                reference.snapshot is not None and context.permits_snapshot(reference.snapshot)
                and str(reference.record_key) in excluded_canonical_ids
                for _, reference, _, _ in self.retriever._documents
            )
            # The integrated path supplies canonical exclusions explicitly. Rank
            # against the frozen full index first, then remove acquired identities;
            # this preserves the original corpus statistics and continuation order.
            if "exclude_canonical_ids" in arguments:
                search = self.retriever.search(
                    query,
                    top_k=top_k + len(excluded_canonical_ids),
                    post_rank_filter=lambda item: (
                        item.reference.snapshot is not None
                        and context.permits_snapshot(item.reference.snapshot)
                        and str(item.reference.record_key) not in excluded_canonical_ids
                    ),
                )
                if search.returned_count > top_k:
                    kept = search.results[:top_k]
                    search = type(search)(
                        results=kept,
                        total_matches=search.total_matches,
                        returned_count=len(kept),
                        excluded_by_top_k=max(0, search.total_matches - len(kept)),
                        authorized_document_count=search.authorized_document_count,
                        query_term_count=search.query_term_count,
                        outcome_code="top_k_limited" if search.total_matches > len(kept) else search.outcome_code,
                    )
            else:
                search = self.retriever.search(
                    query,
                    top_k=top_k,
                    reference_filter=lambda reference: (
                        reference.snapshot is not None and context.permits_snapshot(reference.snapshot)
                    ),
                )
            search_elapsed = time.perf_counter() - retrieval_started
            references, records = self.retriever.context_inputs(search.results)
            evidence_context = build_evidence_context(
                references,
                records,
                snapshot=context.observation_snapshot,
                dataset_version=context.dataset_version,
                tool_calls=1,
                max_records=self.max_context_records,
                max_bytes=self.max_context_bytes,
            )
        except (TypeError, ValueError) as exc:
            return self._failure("retrieval_failed", str(exc), query)

        aliases = tuple(evidence_context.aliases.aliases)
        returned_references = tuple(evidence_context.aliases.aliases.values())
        if not tokenize(query):
            outcome_code = "empty_query"
        elif authorized_document_count == 0:
            outcome_code = "no_authorized_evidence"
        elif search.total_matches == 0:
            outcome_code = "no_matching_evidence"
        elif search.returned_count == 0 and search.total_matches > 0:
            outcome_code = "top_k_excluded_all"
        elif evidence_context.omitted_records == search.returned_count and search.returned_count > 0:
            outcome_code = "context_limit_excluded_all"
        elif evidence_context.omitted_records:
            outcome_code = "context_limited"
        elif search.excluded_by_top_k:
            outcome_code = "top_k_limited"
        else:
            outcome_code = "complete"
        metadata = {
            "outcome_code": outcome_code,
            "authorized_document_count": authorized_document_count,
            "query_term_count": len(tokenize(query)),
            "total_matches": search.total_matches,
            "returned_count": search.returned_count,
            "excluded_by_top_k": search.excluded_by_top_k,
            "context_excluded_count": evidence_context.omitted_records,
            "context_truncated": evidence_context.truncated,
            "context_duplicate_count": evidence_context.duplicate_records,
            "context_bytes": evidence_context.context_bytes,
            "context_tool_calls": evidence_context.tool_calls,
            "excluded_canonical_count": excluded_canonical_count,
            "search_elapsed_seconds": search_elapsed,
            "bm25_scores": tuple(
                (f"{item.reference.source}:{item.reference.record_key}:{item.reference.field}:snapshot:{item.reference.snapshot}",
                 item.score)
                for item in search.results
            ),
            "bm25_score_semantics": "raw query-and-corpus-dependent BM25 score; not a probability",
        }
        return ToolResult(
            tool_name=self.contract.name,
            payload={
                "query": query,
                "evidence_aliases": aliases,
                "evidence_canonical_ids": tuple(
                    f"{reference.source}:{reference.record_key}:{reference.field}:snapshot:{reference.snapshot}"
                    for reference in references
                ),
                "retrieval_metadata": metadata,
                "evidence_context": evidence_context,
                # Retrieved is the top-k set; acquired is the set accepted by tool context limits.
                "retrieved_references": references,
                "retrieved_records": records,
                "acquired_references": returned_references,
                "acquired_records": evidence_context.records,
                "retrieved_canonical_ids": tuple(
                    f"{reference.source}:{reference.record_key}:{reference.field}:snapshot:{reference.snapshot}"
                    for reference in references
                ),
                "retrieval_alias_map": tuple(
                    (alias, f"{reference.source}:{reference.record_key}:{reference.field}:snapshot:{reference.snapshot}")
                    for alias, reference in evidence_context.aliases.aliases.items()
                ),
                "runtime_evidence_ids": tuple(
                    f"{reference.source}:{reference.record_key}:{reference.field}:snapshot:{reference.snapshot}"
                    for reference in returned_references
                ),
                "canonical_passage_ids": tuple(str(reference.record_key) for reference in returned_references),
                "source_document_ids": tuple(
                    str(record.get("source_document_id") or record.get("source_title") or reference.record_key)
                    for reference, record in zip(returned_references, evidence_context.records, strict=True)
                ),
                "context_max_records": self.max_context_records,
                "context_max_bytes": self.max_context_bytes,
                "context_retained_canonical_ids": tuple(str(reference.record_key) for reference in returned_references),
            },
            evidence=returned_references,
        )

    def _failure(self, code: str, message: str, query: str = "") -> ToolResult:
        return ToolResult(
            tool_name=self.contract.name,
            payload={"query": query},
            failure=ToolFailure(code, message, retryable=False),
        )
