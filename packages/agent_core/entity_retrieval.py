"""Deterministic evidence-conditioned entity discovery and BM25 retrieval."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .contracts import EvidenceReference
from .evidence_context import format_source_sentence
from .retrieval_bm25 import BM25Retriever, tokenize

CORPUS_SOURCE = "ua007c_shared_corpus"
CORPUS_SNAPSHOT = 0
BACKGROUND_SEED = "ua007c-background-contexts-v1"
BACKGROUND_CONTEXT_COUNT = 2000
FRESH_SELECTION_SEED = "ua007c-fresh-bridge150-comparison50-v1"
ADDITIONAL_PASSAGE_BUDGET = 3
CANDIDATE_INSPECTION_LIMIT = 100


def normalize_entity_title(value: object) -> str:
    """Normalize title aliases to the same boundary-aware token space as BM25."""
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(tokenize(normalized))


def _content_key(value: object) -> str:
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(tokenize(normalized))


def _sha(value: str, length: int = 24) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


@dataclass(frozen=True)
class PooledCorpus:
    records: tuple[dict[str, Any], ...]
    title_catalogue: tuple[dict[str, str], ...]
    historical_identity_map: dict[str, tuple[str, ...]]
    passage_by_title_content: dict[tuple[str, str], str]
    corpus_sha256: str
    stats: dict[str, Any]


def build_pooled_corpus(
    dataset_rows: Sequence[Mapping[str, Any]],
    *,
    reserved_question_ids: set[str],
    reserved_title_keys: set[str],
    context_count: int = BACKGROUND_CONTEXT_COUNT,
    seed: str = BACKGROUND_SEED,
) -> PooledCorpus:
    """Pool a deterministic sample of non-reserved contexts without reading labels."""
    if context_count <= 0:
        raise ValueError("context_count must be positive")
    eligible = [row for row in dataset_rows if str(row["id"]) not in reserved_question_ids]
    if len(eligible) < context_count:
        raise ValueError(f"only {len(eligible)} non-reserved contexts are available; need {context_count}")
    ordered = sorted(eligible, key=lambda row: (
        hashlib.sha256(f"{seed}|{row['id']}".encode()).hexdigest(), str(row["id"])))
    selected = ordered[:context_count]
    deduplicated: dict[tuple[str, str], dict[str, Any]] = {}
    alias_targets: dict[str, set[str]] = defaultdict(set)
    raw_count = 0
    excluded_reserved_title_passages = 0
    selected_title_keys: set[str] = set()
    passage_by_title_content: dict[tuple[str, str], str] = {}
    for row in selected:
        context = row.get("context") or {}
        titles = context.get("title") or []
        sentence_groups = context.get("sentences") or []
        for title_value, sentences in zip(titles, sentence_groups, strict=False):
            title = " ".join(str(title_value).split())
            title_key = normalize_entity_title(title)
            selected_title_keys.add(title_key)
            if title_key in reserved_title_keys:
                excluded_reserved_title_passages += len(sentences or [])
                continue
            for sentence_index, sentence_value in enumerate(sentences or []):
                sentence = " ".join(str(sentence_value).split())
                if not sentence:
                    continue
                raw_count += 1
                content_key = _content_key(sentence)
                if not content_key:
                    continue
                identity = (title_key, content_key)
                passage_id = "p_" + _sha(title_key + "\0" + content_key)
                record = deduplicated.setdefault(identity, {
                    "id": passage_id,
                    "source_title": title,
                    "source_title_key": title_key,
                    "content": sentence,
                    "text": format_source_sentence(title, sentence),
                    "content_sha256": hashlib.sha256(sentence.encode("utf-8")).hexdigest(),
                    "historical_passage_ids": [],
                    "source_question_ids": [],
                })
                if record["id"] != passage_id:
                    raise ValueError("canonical pooled passage identity collision")
                source_question_id = str(row["id"])
                if source_question_id not in record["source_question_ids"]:
                    record["source_question_ids"].append(source_question_id)
                historical_id = f"{title}::sentence:{sentence_index}"
                alias_targets[historical_id].add(passage_id)
                if historical_id not in record["historical_passage_ids"]:
                    record["historical_passage_ids"].append(historical_id)
                passage_by_title_content[identity] = passage_id

    records = tuple(sorted(deduplicated.values(), key=lambda row: row["id"]))
    for row in records:
        row["source_question_ids"].sort()
        row["historical_passage_ids"].sort()
    catalogue_by_key: dict[str, set[str]] = defaultdict(set)
    for row in records:
        catalogue_by_key[row["source_title_key"]].add(row["source_title"])
    catalogue = tuple({"title_key": key, "canonical_title": min(variants),
        "title_aliases": "\u241f".join(sorted(variants))}
        for key, variants in sorted(catalogue_by_key.items()))
    corpus_payload = "\n".join(
        f"{row['id']}\0{row['source_title_key']}\0{row['content_sha256']}\0{row['text']}"
        for row in records)
    corpus_sha = hashlib.sha256(corpus_payload.encode("utf-8")).hexdigest()
    historical_map = {key: tuple(sorted(values)) for key, values in sorted(alias_targets.items())}
    all_title_keys = {normalize_entity_title(title)
        for row in selected for title in ((row.get("context") or {}).get("title") or [])}
    stats = {
        "source_question_count": len(selected),
        "eligible_non_reserved_context_count": len(eligible),
        "raw_passage_count_after_reserved_title_exclusion": raw_count,
        "excluded_reserved_title_passage_count": excluded_reserved_title_passages,
        "unique_passage_count": len(records),
        "deduplicated_passage_count": raw_count - len(records),
        "deduplication_rate": (raw_count - len(records)) / raw_count if raw_count else 0.0,
        "unique_source_document_count": len(catalogue),
        "selected_context_title_count_before_reserved_title_exclusion": len(all_title_keys),
        "historical_identity_count": len(historical_map),
        "ambiguous_historical_identity_count": sum(len(values) > 1 for values in historical_map.values()),
        "dataset_sha256": None,
        "corpus_sha256": corpus_sha,
        "context_selection_seed": seed,
        "context_count_requested": context_count,
    }
    return PooledCorpus(records, catalogue, historical_map, passage_by_title_content, corpus_sha, stats)


def build_retriever(corpus: PooledCorpus) -> BM25Retriever:
    references = tuple(EvidenceReference(CORPUS_SOURCE, str(row["id"]), "text",
        f"sha256:{corpus.corpus_sha256}", CORPUS_SNAPSHOT) for row in corpus.records)
    records = tuple({"text": row["text"], "source_title": row["source_title"]} for row in corpus.records)
    return BM25Retriever(references, records, dataset_version=f"sha256:{corpus.corpus_sha256}",
        snapshot=CORPUS_SNAPSHOT)


def evidence_rows_from_retrieval(results: Sequence[Any],
                                 canonical_passages: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Resolve ranked BM25 hits into the canonical text/provenance used by selection.

    BM25's indexed record intentionally contains ``text`` and ``source_title``;
    the source sentence lives in the canonical corpus record's ``content``.
    Keeping that distinction explicit prevents silently passing blank evidence.
    """
    output: list[dict[str, Any]] = []
    for rank, result in enumerate(results, 1):
        passage_id = str(result.reference.record_key)
        canonical = canonical_passages.get(passage_id)
        if canonical is None:
            raise ValueError(f"retrieved passage is absent from canonical corpus: {passage_id}")
        content = canonical.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"canonical passage has missing or blank content: {passage_id}")
        source_title = canonical.get("source_title")
        if not isinstance(source_title, str) or not source_title.strip():
            raise ValueError(f"canonical passage has missing or blank source title: {passage_id}")
        if str(result.record.get("source_title", "")) != source_title:
            raise ValueError(f"retrieval/canonical source title mismatch: {passage_id}")
        output.append({"evidence_id": str(result.document_id), "passage_id": passage_id,
            "source_title": source_title, "content": content,
            "text": str(canonical.get("text", "")), "retrieval_rank": rank,
            "retrieval_score": float(result.score)})
    return output


def support_availability_summary(question_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize corpus availability and the maximum gain under a passage budget.

    Each row must contain support IDs, initial evidence IDs and the annotated
    support count. Gold data is used only for this retrospective evaluation.
    """
    result: dict[str, Any] = {"question_count": len(question_rows), "all_support_available": 0,
        "some_support_available": 0, "no_support_available": 0, "complete_at_initial": 0,
        "available_but_unretrieved_support_passages": 0, "questions_with_recoverable_support": 0,
        "still_completable": 0, "completable_with_budget": 0, "maximum_support_gain_with_budget": 0}
    for row in question_rows:
        support = set(str(item) for item in row["support_ids"])
        initial = set(str(item) for item in row["initial_ids"])
        total = int(row["support_total"])
        available = len(support)
        missing = support - initial
        result["all_support_available"] += available == total and total > 0
        result["some_support_available"] += 0 < available < total
        result["no_support_available"] += available == 0
        result["complete_at_initial"] += total > 0 and available == total and not missing
        result["available_but_unretrieved_support_passages"] += len(missing)
        result["questions_with_recoverable_support"] += bool(missing)
        completable = total > 0 and available == total
        result["still_completable"] += completable and bool(missing)
        result["completable_with_budget"] += completable and len(missing) <= int(row.get("budget", 3)) and bool(missing)
        result["maximum_support_gain_with_budget"] += min(len(missing), int(row.get("budget", 3)))
    return {key: int(value) for key, value in result.items()}


def map_annotated_support_to_pool(row: Mapping[str, Any], corpus: PooledCorpus) -> tuple[set[str], list[str]]:
    """Map gold support only for retrospective evaluation, using its source-row text."""
    context = row.get("context") or {}
    titles = context.get("title") or []
    sentence_groups = context.get("sentences") or []
    sentence_by_title_index: dict[tuple[str, int], str] = {}
    for title, sentences in zip(titles, sentence_groups, strict=False):
        for index, sentence in enumerate(sentences or []):
            sentence_by_title_index[(normalize_entity_title(title), index)] = str(sentence)
    support = row.get("supporting_facts") or {}
    mapped: set[str] = set()
    unmapped: list[str] = []
    for title, sentence_index in zip(support.get("title", []), support.get("sent_id", []), strict=False):
        title_key = normalize_entity_title(title)
        index = int(sentence_index)
        sentence = sentence_by_title_index.get((title_key, index))
        passage_id = corpus.passage_by_title_content.get((title_key, _content_key(sentence))) if sentence is not None else None
        if passage_id is None:
            unmapped.append(f"{title}::sentence:{index}")
        else:
            mapped.add(passage_id)
    return mapped, unmapped


def _tokens_and_offsets(text: str) -> list[tuple[str, int, int]]:
    return [(unicodedata.normalize("NFKC", match.group(0)).casefold(), match.start(), match.end())
        for match in re.finditer(r"[\w]+", text, flags=re.UNICODE)]


def discover_entities(question: str, evidence: Sequence[Mapping[str, Any]],
                      title_catalogue: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    """Find exact whole-token corpus-title mentions and preserve provenance/overlap."""
    title_tokens: dict[tuple[str, ...], tuple[str, str]] = {}
    for item in title_catalogue:
        key = str(item["title_key"])
        tokens = tuple(tokenize(key))
        if tokens:
            title_tokens[tokens] = (key, str(item["canonical_title"]))
    lengths = sorted({len(tokens) for tokens in title_tokens}, reverse=True)
    acquired_titles = {normalize_entity_title(item.get("source_title", ""))
        for item in evidence if str(item.get("source_title", "")).strip()}
    mention_rows: list[dict[str, Any]] = []

    sources: list[dict[str, Any]] = [{"origin": "question", "text": question, "evidence_id": None,
        "retrieval_rank": None, "retrieval_score": None}]
    for item in evidence:
        sources.append({"origin": "evidence_text", "text": str(item.get("content", "")),
            "evidence_id": item.get("evidence_id"), "retrieval_rank": item.get("retrieval_rank"),
            "retrieval_score": item.get("retrieval_score")})
        title = str(item.get("source_title", ""))
        if title:
            sources.append({"origin": "visible_source_title", "text": title,
                "evidence_id": item.get("evidence_id"), "retrieval_rank": item.get("retrieval_rank"),
                "retrieval_score": item.get("retrieval_score")})

    for source in sources:
        text = str(source["text"])
        token_spans = _tokens_and_offsets(text)
        normalized = tuple(item[0] for item in token_spans)
        matches: list[dict[str, Any]] = []
        for start in range(len(normalized)):
            for length in lengths:
                end = start + length
                if end > len(normalized):
                    continue
                title_match = title_tokens.get(normalized[start:end])
                if title_match is None:
                    continue
                title_key, canonical_title = title_match
                matches.append({"title_key": title_key, "canonical_title": canonical_title,
                    "token_start": start, "token_end": end,
                    "char_start": token_spans[start][1], "char_end": token_spans[end - 1][2]})
        for match in matches:
            overlap_keys = sorted({other["title_key"] for other in matches
                if other is not match and other["token_start"] < match["token_end"]
                and match["token_start"] < other["token_end"]})
            mention_rows.append({"title_key": match["title_key"],
                "canonical_title": match["canonical_title"], "origin": source["origin"],
                "evidence_id": source["evidence_id"], "retrieval_rank": source["retrieval_rank"],
                "retrieval_score": source["retrieval_score"], "surface_text": text[match["char_start"]:match["char_end"]],
                "char_start": match["char_start"], "char_end": match["char_end"],
                "token_count": match["token_end"] - match["token_start"],
                "overlapping_title_keys": overlap_keys})

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for mention in mention_rows:
        grouped[mention["title_key"]].append(mention)
    candidates = []
    for key, mentions in sorted(grouped.items()):
        evidence_mentions = [row for row in mentions if row["origin"] == "evidence_text"]
        question_mentions = [row for row in mentions if row["origin"] == "question"]
        candidates.append({"entity_id": "ent_" + _sha(key, 18), "title_key": key,
            "canonical_title": min(row["canonical_title"] for row in mentions),
            "already_discovered": key in acquired_titles,
            "mention_count": len(mentions),
            "distinct_evidence_passage_count": len({row["evidence_id"] for row in evidence_mentions}),
            "origin_kinds": sorted({row["origin"] for row in mentions}),
            "question_mentioned": bool(question_mentions),
            "evidence_mentioned": bool(evidence_mentions),
            "single_token_title": len(tokenize(key)) == 1,
            "overlap_ambiguous": any(bool(row["overlapping_title_keys"]) for row in mentions),
            "mentions": sorted(mentions, key=lambda row: (
                {"evidence_text": 0, "question": 1, "visible_source_title": 2}[row["origin"]],
                row["retrieval_rank"] if row["retrieval_rank"] is not None else 9999,
                row["char_start"], row["canonical_title"].casefold())),
        })
    return candidates


def select_first_matching_undiscovered(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Independent-review comparator: first exact title mention in ranked evidence."""
    available = [row for row in candidates if not row["already_discovered"]]
    if not available:
        return None
    selected = min(available, key=lambda row: (
        0 if row["evidence_mentioned"] else 1,
        min((int(m["retrieval_rank"]) for m in row["mentions"]
            if m["origin"] == "evidence_text" and m["retrieval_rank"] is not None), default=9999),
        min((int(m["char_start"]) for m in row["mentions"] if m["origin"] == "evidence_text"), default=999999),
        -max(int(m["token_count"]) for m in row["mentions"]), str(row["title_key"])))
    return {"selected": dict(selected), "rule": "first_matching_undiscovered_title",
        "ranking_rationale": "evidence mentions first; then earliest retrieval rank and character position; longer exact title breaks local ties"}


def select_evidence_conditioned_entity(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Prefer an undiscovered entity corroborated across visible evidence passages."""
    available = [row for row in candidates if not row["already_discovered"]]
    if not available:
        return None
    selected = min(available, key=lambda row: (
        0 if row["evidence_mentioned"] else 1,
        -int(row["distinct_evidence_passage_count"]),
        min((int(m["retrieval_rank"]) for m in row["mentions"]
            if m["origin"] == "evidence_text" and m["retrieval_rank"] is not None), default=9999),
        -max(int(m["token_count"]) for m in row["mentions"]),
        min((int(m["char_start"]) for m in row["mentions"] if m["origin"] == "evidence_text"), default=999999),
        str(row["title_key"])))
    return {"selected": dict(selected), "rule": "cross_passage_evidence_entity_v1",
        "ranking_rationale": "evidence-text candidates first; then more distinct evidence passages, earlier best rank, longer title, earlier mention, normalized title key"}


def entity_query(question: str, selected: Mapping[str, Any] | None) -> tuple[str, str | None]:
    if selected is None:
        return question, "no undiscovered title mention; ordinary question query fallback"
    title = str(selected["canonical_title"])
    return f"{question} {title}", None


_QUESTION_CUES = {"a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "has", "have", "had", "of", "to", "for", "in", "on", "at", "by", "and", "or", "with", "from"}


def reformulate_question_only(question: str) -> str:
    """Question-only lexical comparator: first-occurrence distinct content tokens."""
    output: list[str] = []
    seen: set[str] = set()
    for token in tokenize(question):
        if token in _QUESTION_CUES or token in seen:
            continue
        seen.add(token)
        output.append(token)
    return " ".join(output) or question


def retrieve_additional(retriever: BM25Retriever, query: str, initial_ids: set[str], *,
                        budget: int = ADDITIONAL_PASSAGE_BUDGET,
                        candidate_limit: int = CANDIDATE_INSPECTION_LIMIT) -> dict[str, Any]:
    response = retriever.search(query, top_k=candidate_limit)
    selected: list[dict[str, Any]] = []
    duplicates = 0
    for result in response.results:
        if result.document_id in initial_ids:
            duplicates += 1
            continue
        if len(selected) < budget:
            selected.append({"evidence_id": result.document_id,
                "record_key": result.reference.record_key, "score": result.score})
    return {"query": query, "candidate_inspections": response.returned_count,
        "duplicate_exclusions": duplicates, "additional": selected,
        "retrieval_outcome": response.outcome_code}


def progression_gate(*, support_passage_difference: int, newly_complete_difference: int,
                     mean_support_recall_difference: float,
                     questions_with_positive_passage_difference: int) -> dict[str, Any]:
    """Apply the frozen bridge-population engineering threshold."""
    checks = {
        "support_passages": support_passage_difference >= 5,
        "newly_complete": newly_complete_difference >= 3,
        "positive_mean_support_recall": mean_support_recall_difference > 0.0,
        "distributed_across_questions": questions_with_positive_passage_difference >= 3,
    }
    return {"passed": all(checks.values()), "checks": checks,
        "interpretation": "exploratory engineering threshold; not a significance test"}
