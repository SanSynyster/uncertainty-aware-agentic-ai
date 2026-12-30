"""Deterministic offline retrieval-policy benchmark primitives.

This module is isolated from the production BM25 API. A0 always runs the
unchanged BM25Retriever; A1/A2 use the same scoring formula over transformed
production tokens. No case generation or model inference is performed here.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .contracts import EvidenceReference
from .retrieval_bm25 import (
    BM25Retriever,
    _canonical_identifier,
    _record_text,
    tokenize,
)

POLICY_A0 = "A0"
POLICY_A1 = "A1"
POLICY_A2 = "A2"
POLICIES = (POLICY_A0, POLICY_A1, POLICY_A2)
QUERY_RECORD_ALLOWED_FIELDS = {
    "case_id", "query_status", "raw_response_sha256", "raw_response_ref", "parsed_action",
    "effective_query", "effective_query_sha256", "validation_reason_code", "prompt_sha256",
    "model_digest", "runtime_version", "seed", "temperature", "generation_settings", "timestamp",
}
STOPWORD_SHA256 = "06b8b14bbe6f6e0b64c0830813819416d96a71bec1655668d83b3e602a651db6"
STOPWORD_BYTES = 4556
NLTK_VERSION = "3.10.4"
NLTK_WHEEL_SHA256 = "769ba5413f265b7d3e87cd163cc28efa01e29eeef8bb6080bc907949d9fcfb51"
NLTK_SOURCE_SHA256 = "44679f4e9220abfd496d2c8cdb22f8425ccbe557604f9aa5cacb1c44003dabc1"
TOKEN_PATTERN = re.compile(r"[\w]+", flags=re.UNICODE)
STOPWORD_PATH = Path(__file__).parent / "data" / "snowball_english_stop.txt"


class BenchmarkValidationError(ValueError):
    """Benchmark inputs violate the frozen protocol invariants."""


class BenchmarkDependencyError(RuntimeError):
    """Pinned benchmark dependency is absent or differs from its provenance."""


@dataclass(frozen=True)
class TokenTransform:
    input_tokens: tuple[str, ...]
    tokens: tuple[str, ...]
    removed: tuple[tuple[int, str], ...] = ()
    token_map: tuple[tuple[int, str, str], ...] = ()
    status: str = "ok"

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": list(self.input_tokens),
            "tokens": list(self.tokens),
            "removed_tokens_with_positions": [
                {"position": position, "token": token} for position, token in self.removed
            ],
            "token_map": [
                {"position": position, "input": original, "output": transformed}
                for position, original, transformed in self.token_map
            ],
            "status": self.status,
        }


@dataclass(frozen=True)
class CandidateDiagnostic:
    record_key: str
    document_id: str
    score: float
    positive_score_eligible: bool
    score_order: int
    returned_rank: int | None
    initially_visible: bool
    token_audit: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "record_key": self.record_key,
            "document_id": self.document_id,
            "score": self.score,
            "positive_score_eligible": self.positive_score_eligible,
            "score_order": self.score_order,
            "rank": self.returned_rank,
            "initially_visible": self.initially_visible,
            "token_audit": dict(self.token_audit),
        }


@dataclass(frozen=True)
class RetrievalTrace:
    case_id: str
    policy_id: str
    query_status: str
    retrieval_status: str
    transform_status: str
    effective_query: str | None
    effective_query_sha256: str | None
    corpus_sha256: str
    authorized_candidate_count: int
    authorized_document_ids: tuple[str, ...]
    query_tokens: tuple[str, ...]
    query_audit: Mapping[str, Any]
    returned_record_keys: tuple[str, ...]
    candidates: tuple[CandidateDiagnostic, ...]
    indexing_elapsed_seconds: float
    search_elapsed_seconds: float
    execution_mode: str = "single_case"

    @property
    def elapsed_seconds(self) -> float:
        return self.indexing_elapsed_seconds + self.search_elapsed_seconds

    def as_dict(self) -> dict[str, Any]:
        serialized_candidates = []
        for item in self.candidates:
            serialized = item.as_dict()
            serialized.pop("token_audit", None)
            serialized["token_audit_ref"] = f"token_audit.jsonl#{self.case_id}/{self.policy_id}/record/{item.record_key}"
            serialized_candidates.append(serialized)
        return {
            "case_id": self.case_id,
            "policy_id": self.policy_id,
            "execution_mode": self.execution_mode,
            "query_status": self.query_status,
            "retrieval_status": self.retrieval_status,
            "transform_status": self.transform_status,
            "effective_query": self.effective_query,
            "effective_query_sha256": self.effective_query_sha256,
            "corpus_sha256": self.corpus_sha256,
            "authorized_candidate_count": self.authorized_candidate_count,
            "authorized_document_ids": list(self.authorized_document_ids),
            "top3_record_keys": list(self.returned_record_keys[:3]),
            "query_token_audit_ref": f"token_audit.jsonl#{self.case_id}/{self.policy_id}/query",
            "returned_record_keys": list(self.returned_record_keys),
            "candidates": serialized_candidates,
            "indexing_elapsed_seconds": self.indexing_elapsed_seconds,
            "search_elapsed_seconds": self.search_elapsed_seconds,
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass(frozen=True)
class _IndexedCorpus:
    rows: tuple[tuple[str, EvidenceReference, Mapping[str, Any], tuple[str, ...]], ...]
    document_frequency: Counter[str]
    average_length: float


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _case_corpus_bytes(case_id: str, corpus: Sequence[Mapping[str, Any]]) -> bytes:
    return canonical_jsonl_bytes(row for row in corpus if row.get("case_id") == case_id)


def _authorized_rows(case: Mapping[str, Any], corpus: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    case_id = case["case_id"]
    rows = [row for row in corpus if row.get("case_id") == case_id]
    allowed = case.get("allowed_snapshots")
    if not isinstance(allowed, list) or not allowed:
        raise BenchmarkValidationError(f"missing allowed snapshots for {case_id}")
    if any(row.get("case_id") != case_id for row in corpus):
        raise BenchmarkValidationError(f"corpus contains a different case_id from {case_id}")
    common_metadata = None
    seen_keys: set[str] = set()
    for row in rows:
        if row.get("dataset_version") != case.get("dataset_version"):
            raise BenchmarkValidationError(f"unauthorized dataset for {case_id}/{row.get('record_key')}")
        snapshot = row.get("snapshot_id")
        if (not isinstance(snapshot, int) or isinstance(snapshot, bool)
                or snapshot not in allowed or snapshot > case.get("observation_snapshot", -1)):
            raise BenchmarkValidationError(f"unauthorized snapshot for {case_id}/{row.get('record_key')}")
        _validate_indexed_record(row.get("indexed_record", {}))
        if not isinstance(row.get("source"), str) or not row["source"] or not isinstance(row.get("field"), str) or not row["field"]:
            raise BenchmarkValidationError(f"source and field are required for {case_id}/{row.get('record_key')}")
        metadata = (row["source"], row["field"], row["snapshot_id"], row["dataset_version"])
        if common_metadata is not None and metadata != common_metadata:
            raise BenchmarkValidationError(f"corpus metadata convention differs within {case_id}")
        common_metadata = metadata
        key = row.get("record_key")
        if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{32}", key) or key in seen_keys:
            raise BenchmarkValidationError(f"invalid or duplicate record_key for {case_id}: {key!r}")
        seen_keys.add(key)
    return rows


def _identifier_fragment_audit(text: str) -> list[dict[str, Any]]:
    spans = list(TOKEN_PATTERN.finditer(text))
    out = []
    for index, match in enumerate(spans):
        left = text[spans[index - 1].end():match.start()] if index else ""
        right = text[match.end():spans[index + 1].start()] if index + 1 < len(spans) else ""
        separators = "-/"
        if any(char in separators for char in left + right):
            out.append({"position": index, "token": match.group().casefold(), "source_start": match.start(), "source_end": match.end()})
    return out


def _transform_artifact(policy_id: str) -> tuple[str, str]:
    if policy_id == POLICY_A0:
        digest = _sha256(Path(__file__).with_name("retrieval_bm25.py").read_bytes())
        return f"production-bm25-tokenizer@sha256:{digest}", digest
    if policy_id == POLICY_A1:
        return f"snowball-english-stopwords@sha256:{STOPWORD_SHA256}", STOPWORD_SHA256
    if policy_id == POLICY_A2:
        return f"nltk-snowball-english-porter2-{NLTK_VERSION}@sha256:{NLTK_WHEEL_SHA256}", NLTK_WHEEL_SHA256
    raise ValueError(f"unknown retrieval policy: {policy_id}")


def _token_provenance(result: TokenTransform) -> list[dict[str, Any]]:
    removed = dict(result.removed)
    transformed = {position: output for position, _, output in result.token_map}
    return [
        {"position": position, "base_token": token,
         "transformed_token": None if position in removed else transformed.get(position, token),
         "status": "removed" if position in removed else ("transformed" if transformed.get(position, token) != token else "retained")}
        for position, token in enumerate(result.input_tokens)
    ]


def _reject_hidden_query_metadata(value: Any, path: str = "query") -> None:
    forbidden = {"target", "target_label", "primary_target", "relevance", "label", "labels",
                 "stratum", "scenario_family", "scenario_family_id", "case_role", "role",
                 "hard_distractor", "corpus", "hidden_record", "hidden_records", "policy_result", "relevant"}
    forbidden_parts = {"target", "label", "labels", "relevance", "relevant", "stratum", "family", "role", "distractor", "corpus"}
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = re.sub(r"[^a-z0-9]+", "_", str(key).casefold()).strip("_")
            if normalized in forbidden or forbidden_parts.intersection(normalized.split("_")):
                raise BenchmarkValidationError(f"query record contains forbidden hidden metadata at {path}.{key}")
            _reject_hidden_query_metadata(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_hidden_query_metadata(item, f"{path}[{index}]")


def load_stopwords(path: Path = STOPWORD_PATH) -> frozenset[str]:
    """Load the byte-pinned Snowball list and normalize with production tokenize()."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise BenchmarkDependencyError(f"cannot read pinned stopword list: {path}") from exc
    digest = _sha256(raw)
    if len(raw) != STOPWORD_BYTES or digest != STOPWORD_SHA256:
        raise BenchmarkDependencyError(
            f"Snowball stopword artifact mismatch: bytes={len(raw)}, sha256={digest}"
        )
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BenchmarkDependencyError("Snowball stopword artifact is not UTF-8") from exc
    entries: set[str] = set()
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("|"):
            continue
        entry = stripped.split()[0]
        entries.update(tokenize(entry))
    return frozenset(entries)


_STOPWORDS: frozenset[str] | None = None
_STEMMER: Any = None


def _get_stopwords() -> frozenset[str]:
    global _STOPWORDS
    if _STOPWORDS is None:
        _STOPWORDS = load_stopwords()
    return _STOPWORDS


def _get_stemmer() -> Any:
    global _STEMMER
    if _STEMMER is None:
        try:
            from importlib.metadata import version

            import nltk
            from nltk.stem.snowball import SnowballStemmer
        except ImportError as exc:
            raise BenchmarkDependencyError(
                f"NLTK {NLTK_VERSION} is required; install requirements-retrieval-benchmark.txt"
            ) from exc
        installed = version("nltk")
        if installed != NLTK_VERSION or nltk.__version__ != NLTK_VERSION:
            raise BenchmarkDependencyError(
                f"expected nltk=={NLTK_VERSION}, found {installed}/{nltk.__version__}"
            )
        _STEMMER = SnowballStemmer("english", ignore_stopwords=False)
    return _STEMMER


def transform_tokens(tokens: Sequence[str], policy_id: str) -> TokenTransform:
    """Transform an already production-tokenized occurrence sequence."""
    base = tuple(tokens)
    if policy_id == POLICY_A0:
        return TokenTransform(base, base, status=("ok" if base else "empty_after_transform"))
    if policy_id == POLICY_A1:
        stopwords = _get_stopwords()
        kept: list[str] = []
        removed: list[tuple[int, str]] = []
        for position, token in enumerate(base):
            if token in stopwords:
                removed.append((position, token))
            else:
                kept.append(token)
        return TokenTransform(
            base,
            tuple(kept),
            tuple(removed),
            status=("ok" if kept else "empty_after_transform"),
        )
    if policy_id == POLICY_A2:
        stemmer = _get_stemmer()
        pairs = tuple((i, token, stemmer.stem(token)) for i, token in enumerate(base))
        transformed = tuple(output for _, _, output in pairs)
        return TokenTransform(
            base,
            transformed,
            token_map=pairs,
            status=("ok" if transformed else "empty_after_transform"),
        )
    raise ValueError(f"unknown retrieval policy: {policy_id}")


def transform_text(text: str, policy_id: str) -> TokenTransform:
    return transform_tokens(tokenize(text), policy_id)


def _validate_indexed_record(record: Mapping[str, Any]) -> None:
    if set(record) != {"summary"} or not isinstance(record.get("summary"), str):
        raise BenchmarkValidationError('indexed_record must have exactly the shape {"summary": text}')


def _build_index(
    references: Sequence[EvidenceReference],
    records: Sequence[Mapping[str, Any]],
    policy_id: str,
) -> _IndexedCorpus:
    if len(references) != len(records):
        raise BenchmarkValidationError("reference/record cardinality mismatch")
    rows: list[tuple[str, EvidenceReference, Mapping[str, Any], tuple[str, ...]]] = []
    identifiers: set[str] = set()
    for reference, record in zip(references, records, strict=True):
        _validate_indexed_record(record)
        document_id = _canonical_identifier(reference)
        if document_id in identifiers:
            raise BenchmarkValidationError(f"duplicate canonical document id: {document_id}")
        identifiers.add(document_id)
        token_result = transform_text(_record_text(record), policy_id)
        rows.append((document_id, reference, record, token_result.tokens))
    df = Counter(term for _, _, _, tokens in rows for term in set(tokens))
    average_length = sum(len(tokens) for _, _, _, tokens in rows) / len(rows) if rows else 0.0
    return _IndexedCorpus(tuple(rows), df, average_length)


def _score_index(
    index: _IndexedCorpus,
    query_tokens: Sequence[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[str, EvidenceReference, Mapping[str, Any], tuple[str, ...], float]]:
    """Score every indexed record, retaining zeros for trace-only diagnostics."""
    query_counts = Counter(query_tokens)
    result = []
    count = len(index.rows)
    for document_id, reference, record, tokens in index.rows:
        frequencies = Counter(tokens)
        length = len(tokens)
        score = 0.0
        for term, query_frequency in query_counts.items():
            frequency = frequencies.get(term, 0)
            if frequency == 0:
                continue
            df = index.document_frequency[term]
            inverse_frequency = math.log1p((count - df + 0.5) / (df + 0.5))
            denominator = frequency + k1 * (
                1.0 - b + b * length / index.average_length
            ) if index.average_length > 0.0 else 0.0
            if denominator == 0.0:
                continue
            score += query_frequency * inverse_frequency * (
                frequency * (k1 + 1.0) / denominator
            )
        result.append((document_id, reference, record, tokens, score))
    return result


def run_retrieval(
    case: Mapping[str, Any], corpus: Sequence[Mapping[str, Any]],
    query_record: Mapping[str, Any], policy_id: str, *, top_k: int = 10,
    execution_mode: str = "single_case", fixture_metadata: Mapping[str, Any] | None = None,
) -> RetrievalTrace:
    """Run one policy over the case's authorized frozen corpus."""
    if policy_id not in POLICIES:
        raise ValueError(f"unknown policy: {policy_id}")
    if top_k != 10:
        raise ValueError("protocol fixes top_k=10")
    if execution_mode not in {"single_case", "strict_protocol", "fixture_only", "development_pilot"}:
        raise BenchmarkValidationError("invalid retrieval execution_mode")
    if execution_mode == "fixture_only" and (not isinstance(fixture_metadata, Mapping)
            or fixture_metadata.get("synthetic") is not True or not fixture_metadata.get("fixture_id")):
        raise BenchmarkValidationError("fixture retrieval requires explicit synthetic fixture_metadata")
    case_id = case["case_id"]
    if query_record.get("case_id") != case_id:
        raise BenchmarkValidationError("query case_id differs from requested case")
    allowed_query_fields = QUERY_RECORD_ALLOWED_FIELDS | ({"prompt_ref"} if execution_mode == "development_pilot" else set())
    if set(query_record) - allowed_query_fields:
        raise BenchmarkValidationError("query record contains non-allowlisted fields")
    _reject_hidden_query_metadata(query_record)
    rows = _authorized_rows(case, corpus)
    if not rows:
        raise BenchmarkValidationError(f"no authorized corpus records for {case_id}")
    corpus_digest = _sha256(_case_corpus_bytes(case_id, rows))
    if case.get("corpus_sha256") != corpus_digest:
        raise BenchmarkValidationError(f"frozen corpus hash mismatch for {case_id}")
    request_status = query_record.get("query_status")
    if request_status not in {"valid", "no_request", "invalid_request", "provider_failure"}:
        raise BenchmarkValidationError(f"invalid query_status: {request_status!r}")
    query = query_record.get("effective_query")
    query_digest = _sha256(query.encode("utf-8")) if isinstance(query, str) else None
    if request_status == "valid":
        if not isinstance(query, str) or not query.strip() or len(query) > 512:
            raise BenchmarkValidationError("valid query must be nonempty and within the production 512-character limit")
        if not tokenize(query):
            raise BenchmarkValidationError("valid query tokenizes to an empty A0 query")
        if query_record.get("effective_query_sha256") != query_digest:
            raise BenchmarkValidationError("frozen effective query SHA-256 mismatch")
    elif query is not None:
        raise BenchmarkValidationError("non-valid request must have effective_query=null")
    refs = tuple(EvidenceReference(row["source"], row["record_key"], row["field"], row["dataset_version"], row["snapshot_id"]) for row in rows)
    doc_ids = tuple(sorted(_canonical_identifier(ref) for ref in refs))
    if request_status != "valid":
        return RetrievalTrace(case_id, policy_id, request_status, "no_ranking", "not_run", None, None, corpus_digest, len(rows), doc_ids, (), {}, (), (), 0.0, 0.0, execution_mode)
    docs = tuple(row["indexed_record"] for row in rows)
    start = time.perf_counter()
    retriever = None
    if policy_id == POLICY_A0:
        retriever = BM25Retriever(refs, docs, dataset_version=case["dataset_version"], snapshot=case["observation_snapshot"], k1=1.5, b=0.75)
    index = _build_index(refs, docs, policy_id)
    index_elapsed = time.perf_counter() - start
    qtransform = transform_text(query, policy_id)
    artifact_id, artifact_hash = _transform_artifact(policy_id)
    q_audit = {**qtransform.as_dict(), "raw_query": query, "identifier_fragmentation": list(tokenize(query)),
               "identifier_fragment_tokens": _identifier_fragment_audit(query),
               "removed_identifier_fragments": [item for item in _identifier_fragment_audit(query) if item["position"] in {pos for pos, _ in qtransform.removed}],
               "removed_negation_tokens": [token for _, token in qtransform.removed if token in {"no", "not", "nor", "never", "none", "neither", "without", "cannot"}],
               "negation_tokens": [t for t in tokenize(query) if t in {"no", "not", "nor", "never", "none", "neither", "without", "cannot"}],
               "summary_key_token_present": bool(set(qtransform.tokens) & set(transform_text("summary", policy_id).tokens)),
               "transform_artifact_id": artifact_id, "transform_artifact_sha256": artifact_hash}
    if not qtransform.tokens:
        return RetrievalTrace(case_id, policy_id, request_status, "empty_after_transform", "empty_after_transform", query, query_digest,
            corpus_digest, len(rows), doc_ids, (), q_audit, (), (), index_elapsed, 0.0, execution_mode)
    start = time.perf_counter()
    baseline = retriever.search(query, top_k=top_k) if retriever is not None else None
    scored = _score_index(index, qtransform.tokens) if baseline is None else None
    search_elapsed = time.perf_counter() - start
    if baseline is not None:
        # A0 timing measures the unchanged production search; score instrumentation
        # is performed afterward so it does not alter A0 latency semantics.
        scored = _score_index(index, qtransform.tokens)
    candidate_order = sorted(scored, key=lambda row: (-row[4], row[0]))
    positive = [row for row in candidate_order if row[4] > 0.0]
    returned = positive[:top_k] if qtransform.tokens else []
    if baseline is not None and [(x[0], x[4]) for x in returned] != [(x.document_id, x.score) for x in baseline.results]:
        raise AssertionError("identity scoring differs from unchanged A0 BM25 output")
    returned_rank = {row[0]: rank for rank, row in enumerate(returned, 1)}
    visible = set(case["initially_visible_record_keys"])
    diagnostics = []
    for order, row in enumerate(candidate_order, 1):
        doc_id, ref, record, tokens, score = row
        indexed_text = _record_text(record)
        transformed = transform_tokens(tokenize(indexed_text), policy_id)
        qset = set(qtransform.tokens)
        value_tokens = set(transform_text(record["summary"], policy_id).tokens)
        key_tokens = set(transform_text("summary", policy_id).tokens)
        diagnostics.append(CandidateDiagnostic(ref.record_key, doc_id, score, score > 0.0, order, returned_rank.get(doc_id), ref.record_key in visible,
            {**transformed.as_dict(), "indexed_object_sha256": _sha256(canonical_json_bytes(dict(record))), "indexed_text": indexed_text,
             "summary_key_is_indexed": "summary" in tokenize(indexed_text), "query_matches_summary_key": bool(qset & key_tokens),
             "query_matches_summary_value": bool(qset & value_tokens), "summary_key_only_query_match": bool(qset & key_tokens) and not bool(qset & value_tokens),
             "identifier_fragment_tokens": _identifier_fragment_audit(indexed_text),
             "removed_identifier_fragments": [item for item in _identifier_fragment_audit(indexed_text) if item["position"] in {pos for pos, _ in transformed.removed}],
             "removed_negation_tokens": [token for _, token in transformed.removed if token in {"no", "not", "nor", "never", "none", "neither", "without", "cannot"}],
             "reference_metadata_is_indexed": False, "transform_artifact_id": artifact_id, "transform_artifact_sha256": artifact_hash}))
    return RetrievalTrace(case_id, policy_id, request_status, "complete", qtransform.status, query, query_digest, corpus_digest, len(rows), doc_ids,
                          qtransform.tokens, q_audit, tuple(row[1].record_key for row in returned), tuple(diagnostics), index_elapsed, search_elapsed, execution_mode)

def _validate_json_value(value: Any, path: str = "$") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite JSON number at {path}")
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            _validate_json_value(item, f"{path}[{i}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"non-string object key at {path}")
            _validate_json_value(item, f"{path}.{key}")
        return
    raise ValueError(f"unsupported JSON value at {path}: {type(value).__name__}")


def canonical_json_bytes(value: Any) -> bytes:
    _validate_json_value(value)
    return (json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ) + "\n").encode("utf-8")


def write_canonical_json(path: Path, value: Any) -> str:
    payload = canonical_json_bytes(value)
    path.write_bytes(payload)
    return _sha256(payload)


def write_canonical_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> str:
    payload = canonical_jsonl_bytes(records)
    path.write_bytes(payload)
    return _sha256(payload)


def _stable_artifact_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    kind = record.get("input_kind")
    kind_order = {"query": 0, "record": 1}.get(kind, 2)
    key = record.get("record_key")
    return (
        str(record.get("case_id", "")),
        str(record.get("policy_id", "")),
        kind_order,
        key is not None,
        "" if key is None else str(key),
        canonical_json_bytes(dict(record)),
    )


def canonical_jsonl_bytes(records: Iterable[Mapping[str, Any]]) -> bytes:
    ordered = sorted((dict(record) for record in records), key=_stable_artifact_key)
    return b"".join(canonical_json_bytes(record) for record in ordered)


def loads_json_no_duplicates(data: str) -> Any:
    def pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    parsed = json.loads(data, object_pairs_hook=pairs, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"invalid JSON constant: {value}")))
    _validate_json_value(parsed)
    return parsed


def validate_benchmark_inputs(
    case_manifest: Sequence[Mapping[str, Any]],
    corpus: Sequence[Mapping[str, Any]],
    final_labels: Sequence[Mapping[str, Any]],
    queries: Sequence[Mapping[str, Any]],
    *,
    expected_case_count: int = 48,
    records_per_case: int = 24,
    visible_per_case: int = 3,
    minimum_hard_distractors: int = 3,
    family_max_cases: int = 12,
    minimum_scenario_families: int | None = None,
    mode: str = "strict",
    fixture_metadata: Mapping[str, Any] | None = None,
) -> None:
    """Validate frozen protocol invariants before retrieval or scoring."""
    if mode not in {"strict", "fixture", "pilot"}:
        raise BenchmarkValidationError("mode must be strict, fixture, or pilot")
    if mode == "fixture":
        if not isinstance(fixture_metadata, Mapping) or fixture_metadata.get("synthetic") is not True or not fixture_metadata.get("fixture_id"):
            raise BenchmarkValidationError("fixture mode requires explicit synthetic fixture_metadata")
    elif mode == "strict":
        limits = (expected_case_count, records_per_case, visible_per_case, minimum_hard_distractors, family_max_cases)
        if limits != (48, 24, 3, 3, 12) or minimum_scenario_families not in (None, 4):
            raise BenchmarkValidationError("strict protocol limits are fixed at 48/24/3/3/12 and at least 4 families")
        expected_case_count, records_per_case, visible_per_case = 48, 24, 3
        minimum_hard_distractors, family_max_cases, minimum_scenario_families = 3, 12, 4
    else:
        limits = (expected_case_count, records_per_case, visible_per_case, minimum_hard_distractors, family_max_cases)
        if limits not in {(48, 24, 3, 3, 12), (12, 24, 3, 3, 3)} or minimum_scenario_families not in (None, 4):
            raise BenchmarkValidationError("DEV-008C-11A limits are fixed at 12/24/3/3/3 across four families")
        expected_case_count, records_per_case, visible_per_case = 12, 24, 3
        minimum_hard_distractors, family_max_cases, minimum_scenario_families = 3, 3, 4
    if len(case_manifest) != expected_case_count:
        raise BenchmarkValidationError(f"expected {expected_case_count} cases, got {len(case_manifest)}")
    cases: dict[str, Mapping[str, Any]] = {}
    family_counts: Counter[str] = Counter()
    for case in case_manifest:
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id or case_id in cases:
            raise BenchmarkValidationError("case_id must be unique and nonempty")
        if case.get("stratum") not in {"positive", "no_answer"}:
            raise BenchmarkValidationError(f"invalid stratum for {case_id}")
        visible = case.get("initially_visible_record_keys")
        if not isinstance(visible, list) or len(visible) != visible_per_case or len(set(visible)) != visible_per_case:
            raise BenchmarkValidationError(f"{case_id} must list exactly {visible_per_case} visible keys")
        if not isinstance(case.get("observation_snapshot"), int) or case["observation_snapshot"] < 0:
            raise BenchmarkValidationError(f"invalid observation_snapshot for {case_id}")
        if (
            not isinstance(case.get("allowed_snapshots"), list)
            or not case["allowed_snapshots"]
            or any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in case["allowed_snapshots"])
            or len(set(case["allowed_snapshots"])) != len(case["allowed_snapshots"])
            or any(s > case["observation_snapshot"] for s in case["allowed_snapshots"])
        ):
            raise BenchmarkValidationError(f"allowed_snapshots must be unique nonnegative integers at or before observation_snapshot for {case_id}")
        if not isinstance(case.get("dataset_version"), str) or not case["dataset_version"]:
            raise BenchmarkValidationError(f"dataset_version required for {case_id}")
        if mode == "pilot" and case.get("dataset_version") != "synthetic-dev008c-11a-v1":
            raise BenchmarkValidationError(f"DEV-008C-11A accepts only its versioned synthetic dataset for {case_id}")
        family = case.get("scenario_family_id")
        if not isinstance(family, str) or not family:
            raise BenchmarkValidationError(f"scenario_family_id required for {case_id}")
        family_counts[family] += 1
        cases[case_id] = case
    if any(count > family_max_cases for count in family_counts.values()):
        raise BenchmarkValidationError("scenario family exceeds configured maximum")
    if minimum_scenario_families is None:
        minimum_scenario_families = 4 if expected_case_count == 48 else 1
    if len(family_counts) < minimum_scenario_families:
        raise BenchmarkValidationError("fewer than the required scenario families")
    strata_counts = Counter(case["stratum"] for case in case_manifest)
    if mode == "strict" and (strata_counts["positive"] != 36 or strata_counts["no_answer"] != 12):
        raise BenchmarkValidationError("48-case protocol requires exactly 36 positive and 12 no_answer cases")
    if mode == "pilot" and (strata_counts["positive"] != 9 or strata_counts["no_answer"] != 3):
        raise BenchmarkValidationError("DEV-008C-11A requires exactly 9 positive and 3 no_answer cases")

    grouped: dict[str, list[Mapping[str, Any]]] = {case_id: [] for case_id in cases}
    record_keys: set[tuple[str, str]] = set()
    common_meta: dict[str, tuple[Any, Any, Any, Any]] = {}
    key_pattern = re.compile(r"^[0-9a-f]{32}$")
    for row in corpus:
        case_id = row.get("case_id")
        if case_id not in cases:
            raise BenchmarkValidationError(f"corpus references unknown case: {case_id}")
        key = row.get("record_key")
        if not isinstance(key, str) or not key_pattern.fullmatch(key):
            raise BenchmarkValidationError(f"record_key must be 32 lowercase hex characters: {key!r}")
        if (case_id, key) in record_keys:
            raise BenchmarkValidationError(f"duplicate record_key {key} in {case_id}")
        record_keys.add((case_id, key))
        _validate_indexed_record(row.get("indexed_record", {}))
        if not isinstance(row.get("source"), str) or not row["source"] or not isinstance(row.get("field"), str) or not row["field"]:
            raise BenchmarkValidationError(f"source and field are required strings for {case_id}/{key}")
        snapshot = row.get("snapshot_id")
        if not isinstance(snapshot, int) or isinstance(snapshot, bool) or snapshot < 0:
            raise BenchmarkValidationError(f"snapshot_id must map to a nonnegative integer EvidenceReference.snapshot: {case_id}/{key}")
        if snapshot not in cases[case_id]["allowed_snapshots"] or snapshot > cases[case_id]["observation_snapshot"]:
            raise BenchmarkValidationError(f"record snapshot is not authorized for {case_id}/{key}")
        meta = (row.get("source"), row.get("field"), row.get("snapshot_id"), row.get("dataset_version"))
        if case_id in common_meta and common_meta[case_id] != meta:
            raise BenchmarkValidationError(f"source/field/snapshot/dataset metadata must be common within {case_id}")
        common_meta[case_id] = meta
        if row.get("dataset_version") != cases[case_id]["dataset_version"]:
            raise BenchmarkValidationError(f"dataset_version mismatch for {case_id}/{key}")
        if mode == "pilot" and row.get("source") != "synthetic-dev":
            raise BenchmarkValidationError(f"DEV-008C-11A corpus source must be synthetic-dev for {case_id}/{key}")
        grouped[case_id].append(row)
    for case_id, rows in grouped.items():
        if len(rows) != records_per_case:
            raise BenchmarkValidationError(f"{case_id} requires {records_per_case} records, got {len(rows)}")
        keys = {row["record_key"] for row in rows}
        if set(cases[case_id]["initially_visible_record_keys"]) - keys:
            raise BenchmarkValidationError(f"visible key missing from corpus for {case_id}")
        if cases[case_id]["initially_visible_record_keys"] != sorted(cases[case_id]["initially_visible_record_keys"]):
            raise BenchmarkValidationError(f"visible keys must be frozen in canonical document-ID order for {case_id}")
        actual_digest = _sha256(_case_corpus_bytes(case_id, rows))
        if cases[case_id].get("corpus_sha256") != actual_digest:
            raise BenchmarkValidationError(f"frozen corpus hash mismatch for {case_id}")

    labels_by_case: dict[str, list[Mapping[str, Any]]] = {case_id: [] for case_id in cases}
    seen_labels: set[tuple[str, str]] = set()
    for label in final_labels:
        pair = (label.get("case_id"), label.get("record_key"))
        if pair[0] not in cases or pair not in record_keys or pair in seen_labels:
            raise BenchmarkValidationError(f"invalid or duplicate final label: {pair}")
        seen_labels.add(pair)
        if not isinstance(label.get("material_relevance"), bool) or not isinstance(label.get("new_relevant"), bool):
            raise BenchmarkValidationError(f"final relevance booleans required for {pair}")
        if not isinstance(label.get("primary_target"), bool) or not isinstance(label.get("hard_distractor"), bool):
            raise BenchmarkValidationError(f"final target/distractor booleans required for {pair}")
        visible = pair[1] in cases[pair[0]]["initially_visible_record_keys"]
        if visible and label["new_relevant"]:
            raise BenchmarkValidationError(f"initially visible record cannot be new_relevant for {pair}")
        if label.get("initially_visible") is not None and label["initially_visible"] != visible:
            raise BenchmarkValidationError(f"visible status must derive from manifest for {pair}")
        labels_by_case[pair[0]].append(label)
    if seen_labels != record_keys:
        raise BenchmarkValidationError("every corpus record requires exactly one final adjudicated label")
    for case_id, labels in labels_by_case.items():
        case = cases[case_id]
        primary = [label for label in labels if label["primary_target"]]
        hard = [label for label in labels if label["hard_distractor"]]
        if len(hard) < minimum_hard_distractors:
            raise BenchmarkValidationError(f"{case_id} has fewer than {minimum_hard_distractors} final hard distractors")
        visible_keys = set(case["initially_visible_record_keys"])
        if any(label["new_relevant"] and not label["material_relevance"] for label in labels):
            raise BenchmarkValidationError(f"new_relevant implies material_relevance for {case_id}")
        if any(label["hard_distractor"] and (label["material_relevance"] or label["new_relevant"]) for label in labels):
            raise BenchmarkValidationError(f"hard distractors cannot be relevant for {case_id}")
        if case["stratum"] == "positive":
            if len(primary) != 1 or primary[0]["record_key"] in visible_keys or not primary[0]["material_relevance"] or not primary[0]["new_relevant"]:
                raise BenchmarkValidationError(f"{case_id} requires one hidden new-relevant primary target")
        else:
            if primary or any(label["new_relevant"] for label in labels):
                raise BenchmarkValidationError(f"{case_id} no_answer corpus contains new relevant evidence")
    if len(queries) != len(cases):
        raise BenchmarkValidationError("exactly one query-generation record is required per case")
    seen_query_cases: set[str] = set()
    valid_statuses = {"valid", "no_request", "invalid_request", "provider_failure"}
    for query in queries:
        allowed_query_fields = QUERY_RECORD_ALLOWED_FIELDS | ({"prompt_ref"} if mode == "pilot" else set())
        if set(query) - allowed_query_fields:
            raise BenchmarkValidationError("query record contains non-allowlisted fields")
        _reject_hidden_query_metadata(query)
        case_id = query.get("case_id")
        if case_id not in cases or case_id in seen_query_cases:
            raise BenchmarkValidationError(f"invalid or duplicate query case_id: {case_id}")
        seen_query_cases.add(case_id)
        status = query.get("query_status")
        if status not in valid_statuses:
            raise BenchmarkValidationError(f"invalid query status for {case_id}: {status!r}")
        text = query.get("effective_query")
        if status == "valid" and (not isinstance(text, str) or not text.strip() or len(text) > 512):
            raise BenchmarkValidationError(f"valid query must have nonempty effective text within 512 characters for {case_id}")
        if status == "valid":
            if not tokenize(text):
                raise BenchmarkValidationError(f"valid query tokenizes to empty A0 query for {case_id}")
            if query.get("effective_query_sha256") != _sha256(text.encode("utf-8")):
                raise BenchmarkValidationError(f"effective query SHA-256 mismatch for {case_id}")
        if status != "valid" and text is not None:
            raise BenchmarkValidationError(f"non-valid query must have null effective_query for {case_id}")
        if status != "valid" and query.get("effective_query_sha256") not in (None, _sha256(b"")):
            raise BenchmarkValidationError(f"non-valid query has unexpected effective query digest for {case_id}")


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * percentile
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def _hit_metrics(
    case_manifest: Sequence[Mapping[str, Any]],
    final_labels: Sequence[Mapping[str, Any]],
    queries: Sequence[Mapping[str, Any]],
    traces: Sequence[RetrievalTrace],
) -> dict[str, Any]:
    cases = {row["case_id"]: row for row in case_manifest}
    labels = {(row["case_id"], row["record_key"]): row for row in final_labels}
    query_by_case = {row["case_id"]: row for row in queries}
    trace_by_case = {trace.case_id: trace for trace in traces}
    positive_ids = sorted(cid for cid, c in cases.items() if c["stratum"] == "positive")
    hits: dict[str, int] = {}
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    hard_rank1 = 0
    hard_top3 = 0
    hard_records_top3 = 0
    visible_returned = 0
    returned_count = 0
    empty_transform_count = 0
    for cid in positive_ids:
        trace = trace_by_case.get(cid)
        returned = list(trace.returned_record_keys) if trace is not None else []
        empty_transform_count += int(trace is not None and trace.transform_status == "empty_after_transform")
        primary = next((key for (case_id, key), label in labels.items() if case_id == cid and label["primary_target"]), None)
        hits[cid] = int(primary in returned[:3]) if primary else 0
        relevant = {
            key for (case_id, key), label in labels.items()
            if case_id == cid and label["new_relevant"]
        }
        recalls.append(len(set(returned[:3]) & relevant) / len(relevant) if relevant else 0.0)
        rr = next((1.0 / rank for rank, key in enumerate(returned[:10], start=1) if key in relevant), 0.0)
        reciprocal_ranks.append(rr)
        hard = {key for (case_id, key), label in labels.items() if case_id == cid and label["hard_distractor"]}
        hard_rank1 += int(bool(returned and returned[0] in hard))
        hard_records_top3 += len(set(returned[:3]) & hard)
        hard_top3 += int(bool(set(returned[:3]) & hard))
    for cid, case in cases.items():
        returned = list(trace_by_case[cid].returned_record_keys) if cid in trace_by_case else []
        visible = set(case["initially_visible_record_keys"])
        visible_returned += sum(key in visible for key in returned[:10])
        returned_count += min(len(returned), 10)
    denominator = len(positive_ids)
    valid_positive = [cid for cid in positive_ids if query_by_case[cid]["query_status"] == "valid"]
    return {
        "positive_case_count": denominator,
        "primary_target_hit_at_3_count": sum(hits.values()),
        "primary_target_hit_at_3": sum(hits.values()) / denominator if denominator else None,
        "conditional_on_valid_query_case_count": len(valid_positive),
        "conditional_primary_target_hit_at_3_count": sum(hits[cid] for cid in valid_positive),
        "conditional_primary_target_hit_at_3": sum(hits[cid] for cid in valid_positive) / len(valid_positive) if valid_positive else None,
        "conditional_mean_recall_at_3": sum(recalls[positive_ids.index(cid)] for cid in valid_positive) / len(valid_positive) if valid_positive else None,
        "conditional_mrr_at_10": sum(reciprocal_ranks[positive_ids.index(cid)] for cid in valid_positive) / len(valid_positive) if valid_positive else None,
        "case_hit_indicators": hits,
        "mean_recall_at_3": sum(recalls) / denominator if denominator else None,
        "mrr_at_10": sum(reciprocal_ranks) / denominator if denominator else None,
        "hard_distractor_rank1_cases": hard_rank1,
        "hard_distractor_rank1_rate": hard_rank1 / denominator if denominator else None,
        "hard_distractor_top3_cases": hard_top3,
        "hard_distractor_top3_rate": hard_top3 / denominator if denominator else None,
        "hard_distractor_records_top3_count": hard_records_top3,
        "empty_after_transform_count": empty_transform_count,
        "visible_returned_records_top10": visible_returned,
        "returned_records_top10": returned_count,
        "visible_redundancy_rate": visible_returned / returned_count if returned_count else None,
        "query_emission_count": sum(query_by_case[cid]["query_status"] in {"valid", "invalid_request"} for cid in positive_ids),
        "query_emission_rate": sum(query_by_case[cid]["query_status"] in {"valid", "invalid_request"} for cid in positive_ids) / denominator if denominator else None,
        "query_valid_count": sum(query_by_case[cid]["query_status"] == "valid" for cid in positive_ids),
        "query_valid_rate": sum(query_by_case[cid]["query_status"] == "valid" for cid in positive_ids) / denominator if denominator else None,
    }


def evaluate_benchmark(
    case_manifest: Sequence[Mapping[str, Any]],
    final_labels: Sequence[Mapping[str, Any]],
    queries: Sequence[Mapping[str, Any]],
    traces_by_policy: Mapping[str, Sequence[RetrievalTrace]],
    *,
    corpus: Sequence[Mapping[str, Any]],
    family_max_cases: int = 12,
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 20261110,
    mode: str = "strict",
    fixture_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute the preregistered primary, paired and descriptive metrics."""
    if mode == "strict" and family_max_cases != 12:
        raise BenchmarkValidationError("strict protocol family cap is fixed at 12 cases")
    if mode == "pilot" and family_max_cases != 3:
        raise BenchmarkValidationError("DEV-008C-11A family cap is fixed at 3 cases")
    validate_benchmark_inputs(
        case_manifest, corpus, final_labels, queries,
        expected_case_count=48 if mode == "strict" else (12 if mode == "pilot" else len(case_manifest)),
        records_per_case=24 if mode in {"strict", "pilot"} else len(corpus) // max(1, len(case_manifest)),
        visible_per_case=3,
        minimum_hard_distractors=3 if mode in {"strict", "pilot"} else min((sum(1 for label in final_labels if label["case_id"] == case["case_id"] and label["hard_distractor"]) for case in case_manifest), default=0),
        family_max_cases=12 if mode == "strict" else (3 if mode == "pilot" else family_max_cases),
        minimum_scenario_families=4 if mode in {"strict", "pilot"} else None,
        mode=mode, fixture_metadata=fixture_metadata,
    )
    if set(traces_by_policy) != set(POLICIES):
        raise BenchmarkValidationError("metrics require exactly A0, A1, and A2 traces")
    case_ids = {row["case_id"] for row in case_manifest}
    query_statuses = {row["case_id"]: row["query_status"] for row in queries}
    query_by_id = {row["case_id"]: row for row in queries}
    cases_by_id = {row["case_id"]: row for row in case_manifest}
    corpus_by_case = {case_id: [row for row in corpus if row["case_id"] == case_id] for case_id in case_ids}
    for policy, traces in traces_by_policy.items():
        if {trace.case_id for trace in traces} != case_ids or len(traces) != len(case_ids):
            raise BenchmarkValidationError(f"trace coverage mismatch for {policy}")
        for trace in traces:
            if trace.policy_id != policy:
                raise BenchmarkValidationError(f"trace policy ID mismatch: expected {policy}, got {trace.policy_id}")
            expected_execution_mode = "strict_protocol" if mode == "strict" else ("development_pilot" if mode == "pilot" else "fixture_only")
            if trace.execution_mode != expected_execution_mode:
                raise BenchmarkValidationError(f"trace execution mode is {trace.execution_mode}, expected {expected_execution_mode}")
            if trace.query_status != query_statuses.get(trace.case_id):
                raise BenchmarkValidationError(f"trace query status differs from frozen query for {trace.case_id}/{policy}")
            query = query_by_id[trace.case_id]
            frozen_text = query.get("effective_query")
            frozen_digest = _sha256(frozen_text.encode("utf-8")) if isinstance(frozen_text, str) else None
            if trace.effective_query != frozen_text or trace.effective_query_sha256 != frozen_digest:
                raise BenchmarkValidationError(f"trace query differs from frozen query for {trace.case_id}/{policy}")
            case_rows = corpus_by_case[trace.case_id]
            authorized = _authorized_rows(cases_by_id[trace.case_id], case_rows)
            expected_doc_ids = tuple(sorted(_canonical_identifier(EvidenceReference(r["source"], r["record_key"], r["field"], r["dataset_version"], r["snapshot_id"])) for r in authorized))
            expected_corpus_hash = _sha256(_case_corpus_bytes(trace.case_id, case_rows))
            if trace.authorized_document_ids != expected_doc_ids or trace.authorized_candidate_count != len(authorized):
                raise BenchmarkValidationError(f"trace authorization differs from frozen corpus for {trace.case_id}/{policy}")
            if trace.corpus_sha256 != expected_corpus_hash:
                raise BenchmarkValidationError(f"trace corpus hash differs from frozen corpus for {trace.case_id}/{policy}")
            if any(candidate.document_id not in expected_doc_ids for candidate in trace.candidates):
                raise BenchmarkValidationError(f"trace contains unauthorized candidate for {trace.case_id}/{policy}")
            if trace.query_status == "valid" and trace.retrieval_status == "complete":
                if tuple(candidate.document_id for candidate in trace.candidates) != expected_doc_ids and set(candidate.document_id for candidate in trace.candidates) != set(expected_doc_ids):
                    raise BenchmarkValidationError(f"trace candidate coverage differs from authorized corpus for {trace.case_id}/{policy}")
                expected_trace = run_retrieval(cases_by_id[trace.case_id], case_rows, query, policy, execution_mode=expected_execution_mode, fixture_metadata=fixture_metadata)
                if (trace.returned_record_keys != expected_trace.returned_record_keys
                        or [item.as_dict() for item in trace.candidates] != [item.as_dict() for item in expected_trace.candidates]
                        or trace.retrieval_status != expected_trace.retrieval_status
                        or trace.transform_status != expected_trace.transform_status
                        or trace.query_tokens != expected_trace.query_tokens
                        or dict(trace.query_audit) != dict(expected_trace.query_audit)):
                    raise BenchmarkValidationError(f"trace ranking or scores do not reproduce for {trace.case_id}/{policy}")
            elif trace.query_status == "valid" and trace.retrieval_status == "empty_after_transform":
                expected_trace = run_retrieval(cases_by_id[trace.case_id], case_rows, query, policy, execution_mode=expected_execution_mode, fixture_metadata=fixture_metadata)
                if (trace.candidates or trace.returned_record_keys or expected_trace.retrieval_status != "empty_after_transform"
                        or trace.query_tokens != expected_trace.query_tokens
                        or dict(trace.query_audit) != dict(expected_trace.query_audit)):
                    raise BenchmarkValidationError(f"empty transformed query must have no ranking for {trace.case_id}/{policy}")
            if trace.query_status != "valid" and trace.returned_record_keys:
                raise BenchmarkValidationError(f"non-valid request has returned records: {trace.case_id}/{policy}")
            if trace.query_status != "valid" and trace.retrieval_status != "no_ranking":
                raise BenchmarkValidationError(f"non-valid request must have no_ranking status: {trace.case_id}/{policy}")
            if trace.query_status != "valid" and (trace.candidates or trace.query_tokens or trace.transform_status != "not_run"):
                raise BenchmarkValidationError(f"non-valid request must not contain ranking or transform results: {trace.case_id}/{policy}")
            if trace.query_status == "valid" and trace.retrieval_status not in {"complete", "empty_after_transform"}:
                raise BenchmarkValidationError(f"valid request has invalid retrieval status: {trace.case_id}/{policy}")
            if trace.retrieval_status == "complete" and trace.transform_status != "ok":
                raise BenchmarkValidationError(f"completed ranking has invalid transform status: {trace.case_id}/{policy}")
            if trace.transform_status == "empty_after_transform" and trace.returned_record_keys:
                raise BenchmarkValidationError(f"empty transformed query has returned records: {trace.case_id}/{policy}")
    policy_metrics = {
        policy: _hit_metrics(case_manifest, final_labels, queries, traces_by_policy[policy])
        for policy in POLICIES
    }
    query_by_case = {row["case_id"]: row for row in queries}
    cases = {row["case_id"]: row for row in case_manifest}
    labels = {(row["case_id"], row["record_key"]): row for row in final_labels}
    noanswer_ids = [cid for cid, case in cases.items() if case["stratum"] == "no_answer"]
    valid_noanswer = [cid for cid in noanswer_ids if query_by_case[cid]["query_status"] == "valid"]
    noanswer: dict[str, Any] = {}
    trace_lookup = {p: {t.case_id: t for t in traces_by_policy[p]} for p in POLICIES}
    for policy in POLICIES:
        rank1_hard = 0
        any_result = 0
        empty = 0
        hard_top3_cases = 0
        hard_records_top3 = 0
        for cid in valid_noanswer:
            trace = trace_lookup[policy][cid]
            if trace.transform_status == "empty_after_transform":
                empty += 1
            returned = trace.returned_record_keys
            any_result += int(bool(returned))
            hard = {key for (case_id, key), label in labels.items() if case_id == cid and label["hard_distractor"]}
            rank1_hard += int(bool(returned and returned[0] in hard))
            hard_records_top3 += len(set(returned[:3]) & hard)
            hard_top3_cases += int(bool(set(returned[:3]) & hard))
        noanswer[policy] = {
            "no_answer_case_count": len(noanswer_ids),
            "valid_request_count": len(valid_noanswer),
            "underpowered": len(valid_noanswer) < 8,
            "any_result_count": any_result,
            "rank1_hard_distractor_count": rank1_hard,
            "hard_distractor_top3_cases": hard_top3_cases,
            "hard_distractor_records_top3_count": hard_records_top3,
            "empty_after_transform_count": empty,
            "guard_event_count": rank1_hard + empty,
        }
    paired: dict[str, Any] = {}
    import random
    for alternative in (POLICY_A1, POLICY_A2):
        a0hits = policy_metrics[POLICY_A0]["case_hit_indicators"]
        althits = policy_metrics[alternative]["case_hit_indicators"]
        positive_ids = list(policy_metrics[POLICY_A0]["case_hit_indicators"])
        wins = sum(althits[cid] == 1 and a0hits[cid] == 0 for cid in positive_ids)
        losses = sum(a0hits[cid] == 1 and althits[cid] == 0 for cid in positive_ids)
        ties = len(positive_ids) - wins - losses
        grouped: dict[str, list[str]] = {}
        for cid in sorted(positive_ids):
            grouped.setdefault(cases[cid]["scenario_family_id"], []).append(cid)
        rng = random.Random(bootstrap_seed)
        bootstrap: list[float] = []
        if positive_ids and bootstrap_resamples > 0:
            for _ in range(bootstrap_resamples):
                sample: list[str] = []
                for family in sorted(grouped):
                    members = sorted(grouped[family])
                    sample.extend(rng.choice(members) for _ in members)
                diff = sum(althits[cid] - a0hits[cid] for cid in sample) / len(sample)
                bootstrap.append(diff)
        bootstrap.sort()
        lower = _percentile(bootstrap, 0.025)
        upper = _percentile(bootstrap, 0.975)
        # Exact two-sided McNemar binomial tail, reported descriptively.
        discordant = wins + losses
        if discordant == 0:
            mcnemar = 1.0
        else:
            tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / (2 ** discordant)
            mcnemar = min(1.0, 2.0 * tail)
        guard_delta = noanswer[alternative]["guard_event_count"] - noanswer[POLICY_A0]["guard_event_count"]
        paired[alternative] = {
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "net_wins": wins - losses,
            "paired_hit_at_3_difference": (wins - losses) / len(positive_ids) if positive_ids else None,
            "paired_hit_at_3_bootstrap_95_interval": [lower, upper],
            "exact_mcnemar_two_sided_p_descriptive": mcnemar,
            "noanswer_guard_event_delta": guard_delta,
            "screen_pass": None if mode == "pilot" else _screen_pass(wins=wins, losses=losses, guard_delta=guard_delta),
            "noanswer_guard_underpowered": noanswer[alternative]["underpowered"],
            "requires_noanswer_coverage_in_live_validation": noanswer[alternative]["underpowered"],
        }
    by_family = {}
    for family in sorted({case["scenario_family_id"] for case in case_manifest}):
        ids = {case["case_id"] for case in case_manifest if case["scenario_family_id"] == family}
        family_case_ids = [cid for cid in ids]
        by_family[family] = {
            "query_generation": {
                "case_count": len(ids),
                "query_emitted_count": sum(query_by_case[cid]["query_status"] in {"valid", "invalid_request"} for cid in family_case_ids),
                "query_valid_count": sum(query_by_case[cid]["query_status"] == "valid" for cid in family_case_ids),
                "query_emission_rate": sum(query_by_case[cid]["query_status"] in {"valid", "invalid_request"} for cid in family_case_ids) / len(ids) if ids else None,
                "query_valid_rate": sum(query_by_case[cid]["query_status"] == "valid" for cid in family_case_ids) / len(ids) if ids else None,
            },
            "policies": {
                policy: {
                "case_count": len(ids),
                "primary_hit_at_3_count": sum(
                    policy_metrics[policy]["case_hit_indicators"].get(cid, 0)
                    for cid in ids if cases[cid]["stratum"] == "positive"
                ),
                "positive_case_count": sum(cases[cid]["stratum"] == "positive" for cid in ids),
                }
                for policy in POLICIES
            },
            "retrieval_diagnostics": {
                policy: {
                    "positive_case_count": sum(cases[cid]["stratum"] == "positive" for cid in ids),
                    "no_answer_case_count": sum(cases[cid]["stratum"] == "no_answer" for cid in ids),
                    "no_answer_valid_query_count": sum(cases[cid]["stratum"] == "no_answer" and query_by_case[cid]["query_status"] == "valid" for cid in ids),
                    "hard_distractor_rank1_positive_cases": sum(
                        bool(trace_lookup[policy][cid].returned_record_keys)
                        and trace_lookup[policy][cid].returned_record_keys[0] in {
                            key for (label_case, key), label in labels.items()
                            if label_case == cid and label["hard_distractor"]
                        }
                        for cid in ids if cases[cid]["stratum"] == "positive"
                    ),
                    "hard_distractor_top3_positive_cases": sum(
                        bool(set(trace_lookup[policy][cid].returned_record_keys[:3]) & {
                            key for (label_case, key), label in labels.items()
                            if label_case == cid and label["hard_distractor"]
                        })
                        for cid in ids if cases[cid]["stratum"] == "positive"
                    ),
                    "hard_distractor_rank1_no_answer_valid_cases": sum(
                        bool(trace_lookup[policy][cid].returned_record_keys)
                        and trace_lookup[policy][cid].returned_record_keys[0] in {key for (lc, key), label in labels.items() if lc == cid and label["hard_distractor"]}
                        for cid in ids if cases[cid]["stratum"] == "no_answer" and query_by_case[cid]["query_status"] == "valid"
                    ),
                    "hard_distractor_top3_no_answer_valid_cases": sum(
                        bool(set(trace_lookup[policy][cid].returned_record_keys[:3]) & {key for (lc, key), label in labels.items() if lc == cid and label["hard_distractor"]})
                        for cid in ids if cases[cid]["stratum"] == "no_answer" and query_by_case[cid]["query_status"] == "valid"
                    ),
                }
                for policy in POLICIES
            },
        }
    latencies = {}
    for policy in POLICIES:
        measured = [trace for trace in traces_by_policy[policy] if trace.query_status == "valid"]
        latencies[policy] = {
            "valid_request_case_count": len(measured),
            "median_seconds": statistics.median(t.elapsed_seconds for t in measured) if measured else None,
            "p95_seconds": _percentile([t.elapsed_seconds for t in measured], 0.95),
            "indexing_median_seconds": statistics.median(t.indexing_elapsed_seconds for t in measured) if measured else None,
            "indexing_p95_seconds": _percentile([t.indexing_elapsed_seconds for t in measured], 0.95),
            "search_median_seconds": statistics.median(t.search_elapsed_seconds for t in measured) if measured else None,
            "search_p95_seconds": _percentile([t.search_elapsed_seconds for t in measured], 0.95),
        }
    def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
        if total == 0:
            return None
        p = successes / total
        denominator = 1.0 + z * z / total
        center = (p + z * z / (2.0 * total)) / denominator
        half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
        return [max(0.0, center - half), min(1.0, center + half)]

    for policy in POLICIES:
        noanswer[policy]["any_result_wilson_95_interval"] = wilson(
            noanswer[policy]["any_result_count"], noanswer[policy]["valid_request_count"]
        )
        noanswer[policy]["rank1_hard_distractor_wilson_95_interval"] = wilson(
            noanswer[policy]["rank1_hard_distractor_count"], noanswer[policy]["valid_request_count"]
        )
    by_stratum = {}
    for stratum in ("positive", "no_answer"):
        ids = [cid for cid, case in cases.items() if case["stratum"] == stratum]
        by_stratum[stratum] = {
            "case_count": len(ids),
            "query_emitted_count": sum(query_by_case[cid]["query_status"] in {"valid", "invalid_request"} for cid in ids),
            "query_valid_count": sum(query_by_case[cid]["query_status"] == "valid" for cid in ids),
            "query_emission_rate": sum(query_by_case[cid]["query_status"] in {"valid", "invalid_request"} for cid in ids) / len(ids) if ids else None,
            "query_valid_rate": sum(query_by_case[cid]["query_status"] == "valid" for cid in ids) / len(ids) if ids else None,
        }
    return {
        "metric_schema_version": "dev008c-retrieval-benchmark-metrics-v1",
        "execution_mode": "strict_protocol" if mode == "strict" else ("development_pilot" if mode == "pilot" else "fixture_only"),
        **({"fixture_metadata": dict(fixture_metadata)} if mode == "fixture" else {}),
        **({"interpretation": "exploratory synthetic development pilot; no confirmatory claims"} if mode == "pilot" else {}),
        **({"screening_rule_applied": False} if mode == "pilot" else {}),
        "bootstrap": {"resamples": bootstrap_resamples, "seed": bootstrap_seed},
        "query_generation_by_stratum": by_stratum,
        "primary": policy_metrics,
        "paired_comparisons": paired,
        "no_answer": noanswer,
        "by_scenario_family": by_family,
        "retrieval_latency": latencies,
    }


def run_offline_benchmark(
    case_manifest: Sequence[Mapping[str, Any]], corpus: Sequence[Mapping[str, Any]],
    final_labels: Sequence[Mapping[str, Any]], queries: Sequence[Mapping[str, Any]],
    *, validation_options: Mapping[str, Any] | None = None,
    bootstrap_resamples: int = 10_000, bootstrap_seed: int = 20261110,
    mode: str = "strict", fixture_metadata: Mapping[str, Any] | None = None,
) -> tuple[dict[str, list[RetrievalTrace]], dict[str, Any]]:
    """Validate all frozen inputs before any retrieval or scoring begins."""
    options = dict(validation_options or {})
    if mode == "strict":
        if options and options != {"expected_case_count": 48, "records_per_case": 24, "visible_per_case": 3,
                                  "minimum_hard_distractors": 3, "family_max_cases": 12, "minimum_scenario_families": 4}:
            raise BenchmarkValidationError("strict orchestration does not permit configurable or inferred limits")
        options = {"expected_case_count": 48, "records_per_case": 24, "visible_per_case": 3,
                   "minimum_hard_distractors": 3, "family_max_cases": 12, "minimum_scenario_families": 4}
    elif mode == "pilot":
        pilot_limits = {"expected_case_count": 12, "records_per_case": 24, "visible_per_case": 3,
                        "minimum_hard_distractors": 3, "family_max_cases": 3, "minimum_scenario_families": 4}
        if options and options != pilot_limits:
            raise BenchmarkValidationError("DEV-008C-11A does not permit configurable limits")
        options = pilot_limits
    elif mode == "fixture":
        required = {"expected_case_count", "records_per_case", "visible_per_case", "minimum_hard_distractors", "family_max_cases"}
        if required - set(options):
            raise BenchmarkValidationError("fixture orchestration requires explicit fixture validation limits")
    else:
        raise BenchmarkValidationError("mode must be strict, fixture, or pilot")
    validate_benchmark_inputs(case_manifest, corpus, final_labels, queries, mode=mode,
                              fixture_metadata=fixture_metadata, **options)
    query_map = {query["case_id"]: query for query in queries}
    execution_mode = "strict_protocol" if mode == "strict" else ("development_pilot" if mode == "pilot" else "fixture_only")
    traces = {
        policy: [run_retrieval(case, [row for row in corpus if row["case_id"] == case["case_id"]], query_map[case["case_id"]], policy,
                               execution_mode=execution_mode, fixture_metadata=fixture_metadata)
                 for case in case_manifest]
        for policy in POLICIES
    }
    metrics = evaluate_benchmark(case_manifest, final_labels, queries, traces, corpus=corpus,
        family_max_cases=options["family_max_cases"], bootstrap_resamples=bootstrap_resamples, bootstrap_seed=bootstrap_seed,
        mode=mode, fixture_metadata=fixture_metadata)
    return traces, metrics


def write_benchmark_artifacts(
    output_dir: Path,
    *, protocol: Mapping[str, Any], run_manifest: Mapping[str, Any],
    case_manifest: Sequence[Mapping[str, Any]], corpus: Sequence[Mapping[str, Any]],
    final_labels: Sequence[Mapping[str, Any]], queries: Sequence[Mapping[str, Any]],
    traces_by_policy: Mapping[str, Sequence[RetrievalTrace]], metrics: Mapping[str, Any],
    mode: str = "strict", fixture_metadata: Mapping[str, Any] | None = None,
    validation_options: Mapping[str, Any] | None = None,
    bootstrap_resamples: int = 10_000, bootstrap_seed: int = 20261110,
) -> dict[str, str]:
    """Validate, recompute, then write the five canonical benchmark artifacts."""
    output_dir = Path(output_dir)
    if mode not in {"strict", "fixture", "pilot"}:
        raise BenchmarkValidationError("mode must be strict, fixture, or pilot")
    if mode == "fixture" and (not isinstance(fixture_metadata, Mapping) or fixture_metadata.get("synthetic") is not True or not fixture_metadata.get("fixture_id")):
        raise BenchmarkValidationError("fixture mode requires explicit synthetic fixture_metadata")
    protocol_required = {"protocol_id", "protocol_version", "case_counts", "scenario_family_plan", "records_per_case", "minimum_hard_distractors", "authoring_mode", "query_generation", "policies", "bm25_parameters", "top_k", "primary_rank_cutoff", "tokenizer_spec", "tie_break_spec", "metric_definitions", "uncertainty_method", "advancement_rule", "implementation_sha256", "stopword_sha256", "stemmer_sha256", "schema_versions"}
    if protocol_required - set(protocol):
        raise BenchmarkValidationError("protocol artifact is missing required frozen fields")
    if mode == "strict":
        family_plan = protocol.get("scenario_family_plan")
        if not isinstance(family_plan, Mapping):
            raise BenchmarkValidationError("strict protocol scenario_family_plan must be an object")
        if (protocol.get("case_counts") != {"total": 48, "positive": 36, "no_answer": 12}
                or protocol.get("records_per_case") != 24
                or protocol.get("minimum_hard_distractors") != 3
                or family_plan.get("minimum_families") != 4
                or family_plan.get("maximum_cases_per_family") != 12
                or protocol.get("policies") != list(POLICIES)
                or protocol.get("top_k") != 10
                or protocol.get("primary_rank_cutoff") != 3
                or protocol.get("bm25_parameters") != {"k1": 1.5, "b": 0.75}):
            raise BenchmarkValidationError("protocol values do not match strict benchmark invariants")
        options = {"expected_case_count": 48, "records_per_case": 24, "visible_per_case": 3,
                   "minimum_hard_distractors": 3, "family_max_cases": 12, "minimum_scenario_families": 4}
        if validation_options and dict(validation_options) != options:
            raise BenchmarkValidationError("strict artifact writer does not permit relaxed limits")
    elif mode == "fixture":
        options = dict(validation_options or {})
        required_limits = {"expected_case_count", "records_per_case", "visible_per_case", "minimum_hard_distractors", "family_max_cases"}
        if required_limits - set(options):
            raise BenchmarkValidationError("fixture artifact writing requires explicit fixture validation limits")
    else:
        family_plan = protocol.get("scenario_family_plan")
        pilot_limits = {"expected_case_count": 12, "records_per_case": 24, "visible_per_case": 3,
                        "minimum_hard_distractors": 3, "family_max_cases": 3, "minimum_scenario_families": 4}
        if (protocol.get("protocol_id") != "DEV-008C-11A"
                or protocol.get("case_counts") != {"total": 12, "positive": 9, "no_answer": 3}
                or protocol.get("records_per_case") != 24
                or protocol.get("minimum_hard_distractors") != 3
                or not isinstance(family_plan, Mapping)
                or family_plan.get("minimum_families") != 4
                or family_plan.get("maximum_cases_per_family") != 3
                or protocol.get("policies") != list(POLICIES)
                or protocol.get("top_k") != 10
                or protocol.get("primary_rank_cutoff") != 3
                or protocol.get("bm25_parameters") != {"k1": 1.5, "b": 0.75}):
            raise BenchmarkValidationError("DEV-008C-11A protocol values do not match its pilot contract")
        if validation_options and dict(validation_options) != pilot_limits:
            raise BenchmarkValidationError("DEV-008C-11A artifact writer does not permit relaxed limits")
        options = pilot_limits
    validate_benchmark_inputs(case_manifest, corpus, final_labels, queries, mode=mode,
                              fixture_metadata=fixture_metadata, **options)

    required_manifest = {"protocol_sha256", "repository_commit", "runtime", "query_generation", "seed", "timestamp_utc", "input_sha256", "inference_call_count", "schema_versions", "post_freeze_tuning", "execution_mode"}
    if required_manifest - set(run_manifest):
        raise BenchmarkValidationError("run_manifest is missing required explicit provenance fields")
    inputs = {
        "case_manifest": _sha256(canonical_jsonl_bytes(case_manifest)),
        "corpus": _sha256(canonical_jsonl_bytes(corpus)),
        "final_labels": _sha256(canonical_jsonl_bytes(final_labels)),
        "queries": _sha256(canonical_jsonl_bytes(queries)),
    }
    if dict(run_manifest["input_sha256"]) != inputs:
        raise BenchmarkValidationError("run_manifest frozen input references do not match actual input hashes")
    if run_manifest["protocol_sha256"] != _sha256(canonical_json_bytes(dict(protocol))):
        raise BenchmarkValidationError("run_manifest protocol reference does not match protocol artifact")
    if run_manifest["post_freeze_tuning"] is not False:
        raise BenchmarkValidationError("run_manifest must affirm that no post-freeze tuning occurred")
    expected_mode = "strict_protocol" if mode == "strict" else ("development_pilot" if mode == "pilot" else "fixture_only")
    if run_manifest["execution_mode"] != expected_mode:
        raise BenchmarkValidationError("run_manifest execution_mode does not match requested writer mode")
    if mode == "fixture" and run_manifest.get("fixture_metadata") != dict(fixture_metadata):
        raise BenchmarkValidationError("run_manifest fixture metadata does not match explicit fixture declaration")
    calls = run_manifest["inference_call_count"]
    if not isinstance(calls, int) or isinstance(calls, bool) or not 0 <= calls <= len(case_manifest):
        raise BenchmarkValidationError("inference_call_count must be an explicit integer from zero through case count")

    # Rebuild all rankings and token diagnostics from frozen corpus/query inputs.
    query_map = {query["case_id"]: query for query in queries}
    execution_mode = "strict_protocol" if mode == "strict" else ("development_pilot" if mode == "pilot" else "fixture_only")
    expected_traces = {
        policy: [run_retrieval(case, [row for row in corpus if row["case_id"] == case["case_id"]], query_map[case["case_id"]], policy,
                               execution_mode=execution_mode, fixture_metadata=fixture_metadata)
                 for case in case_manifest]
        for policy in POLICIES
    }
    if set(traces_by_policy) != set(POLICIES):
        raise BenchmarkValidationError("artifact traces must contain exactly A0, A1 and A2")
    for policy in POLICIES:
        supplied = {trace.case_id: trace for trace in traces_by_policy[policy]}
        expected = {trace.case_id: trace for trace in expected_traces[policy]}
        if set(supplied) != set(expected) or len(supplied) != len(traces_by_policy[policy]):
            raise BenchmarkValidationError(f"trace coverage mismatch for {policy}")
        for case_id, actual in expected.items():
            candidate = supplied[case_id]
            if candidate.policy_id != policy:
                raise BenchmarkValidationError(f"trace policy mismatch for {case_id}/{policy}")
            actual_dict, candidate_dict = actual.as_dict(), candidate.as_dict()
            for timing_key in ("indexing_elapsed_seconds", "search_elapsed_seconds", "elapsed_seconds"):
                actual_dict.pop(timing_key, None)
                candidate_dict.pop(timing_key, None)
            if (candidate_dict != actual_dict
                    or candidate.query_tokens != actual.query_tokens
                    or dict(candidate.query_audit) != dict(actual.query_audit)
                    or [dict(item.token_audit) for item in candidate.candidates] != [dict(item.token_audit) for item in actual.candidates]):
                raise BenchmarkValidationError(f"trace scores, rankings, query binding or audit mismatch for {case_id}/{policy}")

    computed_metrics = evaluate_benchmark(case_manifest, final_labels, queries, expected_traces, corpus=corpus,
        family_max_cases=options["family_max_cases"], bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed, mode=mode, fixture_metadata=fixture_metadata)
    if metrics.get("execution_mode") != computed_metrics["execution_mode"]:
        raise BenchmarkValidationError("metrics execution mode does not match requested artifact mode")
    supplied_metrics = dict(metrics)
    recomputed_metrics = dict(computed_metrics)
    # Latency is a sanity diagnostic; it is regenerated from this writer's fresh run.
    supplied_metrics.pop("retrieval_latency", None)
    recomputed_metrics.pop("retrieval_latency", None)
    if canonical_json_bytes(supplied_metrics) != canonical_json_bytes(recomputed_metrics):
        raise BenchmarkValidationError("supplied metrics do not match recomputed benchmark metrics")

    label_refs = {(item["case_id"], item["record_key"]): (
        f"adjudications.jsonl#{item['case_id']}/{item['record_key']}/final_relevance",
        f"adjudications.jsonl#{item['case_id']}/{item['record_key']}/final_hard_distractor",
    ) for item in final_labels}
    trace_rows = []
    audit_rows = []
    for policy in POLICIES:
        artifact_id, artifact_sha = _transform_artifact(policy)
        for trace in expected_traces[policy]:
            row = trace.as_dict()
            for candidate in row["candidates"]:
                relevance_ref, hard_ref = label_refs[(trace.case_id, candidate["record_key"])]
                candidate["relevance_label_ref"] = relevance_ref
                candidate["hard_distractor_label_ref"] = hard_ref
            trace_rows.append(row)
            qtransform = TokenTransform(tuple(trace.query_audit.get("input_tokens", ())), tuple(trace.query_audit.get("tokens", ())),
                tuple((x["position"], x["token"]) for x in trace.query_audit.get("removed_tokens_with_positions", ())),
                tuple((x["position"], x["input"], x["output"]) for x in trace.query_audit.get("token_map", ())),
                trace.query_audit.get("status", "not_run"))
            audit_rows.append({"case_id": trace.case_id, "policy_id": policy, "input_kind": "query", "record_key": None,
                "source_object_sha256": trace.effective_query_sha256,
                "raw_text_or_protected_ref": trace.effective_query,
                "base_tokens": list(qtransform.input_tokens), "transformed_tokens": list(qtransform.tokens),
                "removed_tokens_with_positions": qtransform.as_dict()["removed_tokens_with_positions"],
                "token_provenance": _token_provenance(qtransform), "transform_artifact_id": artifact_id,
                "transform_artifact_sha256": artifact_sha, "transform_status": qtransform.status,
                "identifier_fragment_tokens": trace.query_audit.get("identifier_fragment_tokens", []),
                "removed_identifier_fragments": trace.query_audit.get("removed_identifier_fragments", []),
                "removed_negation_tokens": trace.query_audit.get("removed_negation_tokens", []),
                "summary_key_token_present": trace.query_audit.get("summary_key_token_present", False)})
            for record in (item for item in corpus if item["case_id"] == trace.case_id):
                raw_text = _record_text(record["indexed_record"])
                transformed = transform_text(raw_text, policy)
                refs = set(transform_text("summary", policy).tokens)
                query_tokens = set(trace.query_tokens)
                key_audit = _identifier_fragment_audit(raw_text)
                record_hash = _sha256(canonical_json_bytes(dict(record["indexed_record"])))
                audit_rows.append({"case_id": trace.case_id, "policy_id": policy, "input_kind": "record", "record_key": record["record_key"],
                    "source_object_sha256": record_hash, "document_id": _canonical_identifier(EvidenceReference(record["source"], record["record_key"], record["field"], record["dataset_version"], record["snapshot_id"])),
                    "raw_text_or_protected_ref": f"corpus.jsonl#{trace.case_id}/{record['record_key']}", "base_tokens": list(transformed.input_tokens),
                    "transformed_tokens": list(transformed.tokens), "removed_tokens_with_positions": transformed.as_dict()["removed_tokens_with_positions"],
                    "token_provenance": _token_provenance(transformed), "transform_artifact_id": artifact_id,
                    "transform_artifact_sha256": artifact_sha, "transform_status": transformed.status,
                    "identifier_fragment_tokens": key_audit,
                    "removed_identifier_fragments": [item for item in key_audit if item["position"] in {pos for pos, _ in transformed.removed}],
                    "removed_negation_tokens": [token for _, token in transformed.removed if token in {"no", "not", "nor", "never", "none", "neither", "without", "cannot"}],
                    "summary_key_is_indexed": "summary" in tokenize(raw_text),
                    "query_matches_summary_key": bool(query_tokens & refs),
                    "reference_metadata_is_indexed": False})

    output_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    hashes["retrieval_trace.jsonl"] = write_canonical_jsonl(output_dir / "retrieval_trace.jsonl", trace_rows)
    hashes["token_audit.jsonl"] = write_canonical_jsonl(output_dir / "token_audit.jsonl", audit_rows)
    hashes["metrics.json"] = write_canonical_json(output_dir / "metrics.json", computed_metrics)
    if mode == "pilot":
        hashes["queries.jsonl"] = write_canonical_jsonl(output_dir / "queries.jsonl", queries)
    manifest = dict(run_manifest)
    manifest["input_sha256"] = inputs
    manifest["execution_mode"] = execution_mode
    if mode == "fixture":
        manifest["fixture_metadata"] = dict(fixture_metadata)
    manifest["implementation_sha256"] = {
        "benchmark": _sha256(Path(__file__).read_bytes()),
        "production_retrieval": _sha256(Path(__file__).with_name("retrieval_bm25.py").read_bytes()),
        "stopword_list": STOPWORD_SHA256, "nltk_wheel": NLTK_WHEEL_SHA256,
    }
    if mode == "pilot":
        # Pilot-only source provenance; the frozen strict benchmark manifest is unchanged.
        pilot_hashes = run_manifest.get("implementation_sha256", {})
        if isinstance(pilot_hashes, Mapping):
            manifest["implementation_sha256"].update(pilot_hashes)
    dependency_provenance_path = Path(__file__).with_name("retrieval_benchmark_provenance.json")
    if not dependency_provenance_path.is_file():
        raise BenchmarkValidationError("dependency provenance manifest is missing")
    dependency_provenance = json.loads(dependency_provenance_path.read_text(encoding="utf-8"))
    manifest["implementation_sha256"]["dependency_provenance_manifest"] = _sha256(dependency_provenance_path.read_bytes())
    manifest["runtime_dependency_wheel_sha256"] = {
        item["distribution"]: item["wheel_sha256"]
        for item in dependency_provenance.get("runtime_dependencies", [])
    }
    manifest["artifact_sha256"] = dict(hashes)
    manifest["artifact_sha256"]["protocol.json"] = _sha256(canonical_json_bytes(dict(protocol)))
    hashes["protocol.json"] = write_canonical_json(output_dir / "protocol.json", dict(protocol))
    if mode == "pilot":
        # Replace the incomplete start manifest only after all final artifacts exist.
        manifest_path = output_dir / "run_manifest.json"
        temporary_manifest = output_dir / "run_manifest.json.tmp"
        payload = canonical_json_bytes(manifest)
        with temporary_manifest.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_manifest, manifest_path)
        directory_fd = os.open(output_dir, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        hashes["run_manifest.json"] = _sha256(payload)
    else:
        hashes["run_manifest.json"] = write_canonical_json(output_dir / "run_manifest.json", manifest)
    return hashes

def select_screen_candidate(metrics: Mapping[str, Any]) -> str | None:
    """Apply the preregistered ordering after the objective screen."""
    paired = metrics["paired_comparisons"]
    noanswer = metrics["no_answer"]
    qualified = [policy for policy in (POLICY_A1, POLICY_A2) if paired[policy]["screen_pass"]]
    if not qualified:
        return None
    simplicity = {POLICY_A1: 0, POLICY_A2: 1}
    return min(
        qualified,
        key=lambda policy: (
            -paired[policy]["net_wins"],
            paired[policy]["losses"],
            noanswer[policy]["guard_event_count"],
            simplicity[policy],
        ),
    )


def _screen_pass(*, wins: int, losses: int, guard_delta: int) -> bool:
    """Exact preregistered exploratory screen for an alternative arm."""
    return wins - losses >= 4 and losses <= 2 and guard_delta <= 1
