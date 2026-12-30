"""Versioned, label-blind entity selection for the experimental Investigator path."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .contracts import EvidenceReference
from .entity_retrieval import (
    discover_entities,
    entity_query,
    normalize_entity_title,
    select_first_matching_undiscovered,
)
from .retrieval_bm25 import tokenize

ENTITY_CONDITIONED_SELECTOR_VERSION = "ua009a-simple-first-title-exact-identity-v1"


@dataclass(frozen=True)
class CanonicalEvidenceIdentity:
    """Distinct runtime, passage, document, and model citation identifiers."""

    runtime_evidence_id: str
    canonical_passage_id: str
    source_document_identity: str
    citation_alias: str | None = None


@dataclass(frozen=True)
class EntitySelectionResult:
    """Inspectable output of deterministic entity discovery and query construction."""

    selected_entity: str | None
    source_title_identity: str | None
    entity_origin: str | None
    origin_evidence_reference: EvidenceReference | None
    follow_up_query: str
    fallback_status: bool
    fallback_reason: str | None
    selector_version: str = ENTITY_CONDITIONED_SELECTOR_VERSION
    ranking_rationale: str | None = None
    ambiguous_normalized_title_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        reference = self.origin_evidence_reference
        return {
            "selected_entity": self.selected_entity,
            "source_title_identity": self.source_title_identity,
            "entity_origin": self.entity_origin,
            "origin_evidence_reference": None if reference is None else {
                "source": reference.source,
                "record_key": reference.record_key,
                "field": reference.field,
                "dataset_version": reference.dataset_version,
                "snapshot": reference.snapshot,
            },
            "follow_up_query": self.follow_up_query,
            "fallback_status": self.fallback_status,
            "fallback_reason": self.fallback_reason,
            "selector_version": self.selector_version,
            "ranking_rationale": self.ranking_rationale,
            "ambiguous_normalized_title_keys": list(self.ambiguous_normalized_title_keys),
        }


def runtime_evidence_id(reference: EvidenceReference) -> str:
    """Return the established composite runtime identity for trace/citation use."""
    return f"{reference.source}:{reference.record_key}:{reference.field}:snapshot:{reference.snapshot}"


def canonical_passage_id(reference: EvidenceReference, record: Mapping[str, Any]) -> str:
    """Use the structured evidence record key as canonical passage identity.

    If a corpus supplies an explicit canonical_passage_id, require it to agree
    with the reference record key. This prevents scoring from silently comparing
    unrelated identity namespaces.
    """
    passage_id = str(reference.record_key)
    explicit = record.get("canonical_passage_id")
    if explicit is not None and (not isinstance(explicit, str) or explicit != passage_id):
        raise ValueError(
            f"canonical_passage_id {explicit!r} does not match evidence reference record_key {passage_id!r}"
        )
    if not passage_id.strip():
        raise ValueError("canonical passage identity cannot be blank")
    return passage_id


def source_document_identity(reference: EvidenceReference, record: Mapping[str, Any]) -> str:
    explicit = record.get("source_document_id")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    title = record.get("source_title")
    if isinstance(title, str) and title.strip():
        return title.strip()
    return str(reference.record_key)


def _exact_title_mentioned(title: str, texts: Sequence[str]) -> bool:
    normalized_title = unicodedata.normalize("NFKC", " ".join(title.split()))
    if not normalized_title:
        return False
    title_pattern = re.escape(normalized_title).replace(r"\ ", r"\s+")
    pattern = re.compile(rf"(?<!\w){title_pattern}(?!\w)")
    for text in texts:
        normalized_text = unicodedata.normalize("NFKC", text)
        if pattern.search(normalized_text):
            return True
    return False


def _normalized_title_mentioned(title_key: str, texts: Sequence[str]) -> bool:
    wanted = tuple(tokenize(title_key))
    if not wanted:
        return False
    for text in texts:
        words = tokenize(text)
        if any(words[index:index + len(wanted)] == wanted
               for index in range(max(0, len(words) - len(wanted) + 1))):
            return True
    return False


def _safe_title_catalogue(
    records: Sequence[Mapping[str, Any]], permitted_texts: Sequence[str]
) -> tuple[list[dict[str, str]], dict[str, str], tuple[str, ...]]:
    """Build an unambiguous catalogue, resolving normalized collisions exactly.

    Exact case-preserving title mentions can disambiguate distinct titles that
    share a normalized key. A normalized-only match to multiple documents is
    excluded from discovery and reported as ambiguous.
    """
    groups: dict[str, dict[str, set[str]]] = {}
    for record in records:
        title_value = record.get("source_title")
        if not isinstance(title_value, str) or not title_value.strip():
            continue
        title = " ".join(title_value.split())
        key = normalize_entity_title(title)
        if not key:
            continue
        provisional = record.get("source_document_id")
        document_id = (provisional.strip() if isinstance(provisional, str) and provisional.strip()
                       else title)
        groups.setdefault(key, {}).setdefault(title, set()).add(document_id)

    catalogue: list[dict[str, str]] = []
    identity_by_key_and_title: dict[str, str] = {}
    ambiguous: list[str] = []
    for key, title_documents in sorted(groups.items()):
        all_documents = set().union(*title_documents.values())
        if len(all_documents) == 1:
            title = min(title_documents)
            catalogue.append({"title_key": key, "canonical_title": title, "title_aliases": title})
            identity_by_key_and_title[f"{key}\0{title}"] = next(iter(all_documents))
            continue
        exact_matches = [title for title, document_ids in title_documents.items()
                         if len(document_ids) == 1 and _exact_title_mentioned(title, permitted_texts)]
        if len(exact_matches) == 1:
            title = exact_matches[0]
            document_id = next(iter(title_documents[title]))
            catalogue.append({"title_key": key, "canonical_title": title, "title_aliases": title})
            identity_by_key_and_title[f"{key}\0{title}"] = document_id
        elif _normalized_title_mentioned(key, permitted_texts):
            ambiguous.append(key)
    catalogue.sort(key=lambda item: (item["title_key"], item["canonical_title"]))
    return catalogue, identity_by_key_and_title, tuple(ambiguous)


def select_entity_conditioned_query(
    question: str,
    acquired_evidence: Sequence[Mapping[str, Any]],
    corpus_records: Sequence[Mapping[str, Any]],
    reference_by_runtime_id: Mapping[str, EvidenceReference],
) -> EntitySelectionResult:
    """Apply the evaluated simple ordering with exact-title ambiguity safeguards."""
    texts = [question]
    for item in acquired_evidence:
        for key in ("content", "source_title"):
            value = item.get(key)
            if isinstance(value, str):
                texts.append(value)
    catalogue, identities, ambiguous = _safe_title_catalogue(corpus_records, texts)
    candidates = discover_entities(question, acquired_evidence, catalogue)
    for candidate in candidates:
        identity_key = f"{candidate['title_key']}\0{candidate['canonical_title']}"
        candidate["source_document_identity"] = identities[identity_key]
    selection = select_first_matching_undiscovered(candidates)
    if selection is None:
        reason = ("unresolved_title_identity_ambiguity" if ambiguous
                  else "mentioned_title_already_acquired" if candidates
                  and all(bool(candidate.get("already_discovered")) for candidate in candidates)
                  else "no_eligible_undiscovered_title_mention")
        return EntitySelectionResult(None, None, None, None, question, True, reason,
            ambiguous_normalized_title_keys=ambiguous)

    selected = selection["selected"]
    query, fallback_reason = entity_query(question, selected)
    mentions = selected.get("mentions", [])
    evidence_mentions = [item for item in mentions if item.get("origin") == "evidence_text"]
    origin_mention = (evidence_mentions[0] if evidence_mentions else
        next((item for item in mentions if item.get("origin") == "question"),
             mentions[0] if mentions else {}))
    origin = str(origin_mention.get("origin")) if origin_mention else None
    evidence_id = origin_mention.get("evidence_id") if origin_mention else None
    origin_reference = reference_by_runtime_id.get(str(evidence_id)) if evidence_id is not None else None
    return EntitySelectionResult(
        selected_entity=str(selected["canonical_title"]),
        source_title_identity=str(selected["source_document_identity"]),
        entity_origin=origin,
        origin_evidence_reference=origin_reference,
        follow_up_query=query,
        fallback_status=fallback_reason is not None,
        fallback_reason=fallback_reason,
        ranking_rationale=str(selection.get("ranking_rationale", "")),
        ambiguous_normalized_title_keys=ambiguous,
    )
