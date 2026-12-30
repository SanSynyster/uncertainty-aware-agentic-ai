"""Canonical support mapping for future pooled-corpus Investigator scoring."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .entity_retrieval import PooledCorpus, normalize_entity_title
from .retrieval_bm25 import tokenize


def _content_key(value: object) -> str:
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(tokenize(normalized))


def map_annotated_support_to_canonical_pool(
    row: Mapping[str, Any], corpus: PooledCorpus,
) -> tuple[set[str], list[str]]:
    """Map retrospective Hotpot labels to pooled canonical passage IDs.

    Exact source-title identity is tried first. Normalized-title fallback is
    accepted only when it identifies one source document for the sentence;
    title collisions raise a preparation error instead of silently merging.
    """
    return CanonicalSupportMapper(corpus).map_row(row)


@dataclass
class CanonicalSupportMapper:
    """Reusable exact-title-first index for all questions against one frozen pool."""

    corpus: PooledCorpus
    records_by_exact: dict[tuple[str, str], list[Mapping[str, Any]]] = field(init=False)
    records_by_normalized: dict[tuple[str, str], list[Mapping[str, Any]]] = field(init=False)

    def __post_init__(self) -> None:
        self.records_by_exact: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
        self.records_by_normalized: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
        for record in self.corpus.records:
            title = str(record.get("source_title", ""))
            key = _content_key(record.get("content", ""))
            self.records_by_exact.setdefault((title, key), []).append(record)
            self.records_by_normalized.setdefault((normalize_entity_title(title), key), []).append(record)

    def map_row(self, row: Mapping[str, Any]) -> tuple[set[str], list[str]]:
        context = row.get("context") or {}
        source_sentences: dict[tuple[str, int], str] = {}
        for title, sentences in zip(context.get("title") or [], context.get("sentences") or [], strict=False):
            for index, sentence in enumerate(sentences or []):
                source_sentences[(str(title), index)] = str(sentence)
        mapped: set[str] = set()
        unmapped: list[str] = []
        support = row.get("supporting_facts") or {}
        for raw_title, raw_index in zip(support.get("title", []), support.get("sent_id", []), strict=False):
            title, index = str(raw_title), int(raw_index)
            sentence = source_sentences.get((title, index))
            content_key = _content_key(sentence) if sentence is not None else ""
            exact = self.records_by_exact.get((title, content_key), [])
            candidates = exact or self.records_by_normalized.get((normalize_entity_title(title), content_key), [])
            documents = {str(record.get("source_document_id", record.get("source_title", "")))
                         for record in candidates}
            if len(documents) > 1:
                raise ValueError(f"ambiguous canonical support mapping for {title}::sentence:{index}")
            if not candidates:
                unmapped.append(f"{title}::sentence:{index}")
                continue
            identities = {str(record.get("id", "")) for record in candidates}
            if len(identities) != 1 or not next(iter(identities)):
                raise ValueError(f"non-unique canonical support mapping for {title}::sentence:{index}")
            mapped.add(next(iter(identities)))
        return mapped, unmapped
