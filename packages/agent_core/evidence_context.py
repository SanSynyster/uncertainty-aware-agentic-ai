"""Bounded, provenance-preserving evidence context for model prompts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Mapping, Sequence

from .citations import EvidenceAliasMap
from .contracts import EvidenceReference


def format_source_sentence(title: str, sentence: str) -> str:
    """Render a corpus sentence in the canonical, idempotent evidence format."""
    title = title.strip()
    sentence = sentence.strip()
    prefix = f"Source: {title}. Sentence: "
    if sentence.startswith(prefix):
        return sentence
    return prefix + sentence


def _json_copy(value: object) -> object:
    """Copy JSON-compatible input and reject ambiguous/non-portable values."""
    try:
        return json.loads(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("evidence records must contain only finite JSON values") from exc


def _encode(payload: Mapping[str, object]) -> bytes:
    # Both reasoners serialize their outer JSON with json.dumps defaults for
    # ensure_ascii, so embedded context text uses escaped non-ASCII characters.
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class EvidenceContext:
    """A bounded prompt view; every row retains its source reference and alias."""

    aliases: EvidenceAliasMap
    dataset_version: str
    snapshot: int
    tool_calls: int
    _records: tuple[Mapping[str, object], ...]
    truncated: bool
    omitted_records: int
    duplicate_records: int
    context_bytes: int

    def as_prompt_payload(self) -> dict[str, object]:
        """Return a fresh JSON-ready payload so callers cannot mutate this context."""
        rows = []
        for (alias, _), reference, record in zip(
            self.aliases.aliases.items(), self._references, self._records, strict=True
        ):
            rows.append({
                "alias": alias,
                "source": reference.source,
                "record_key": reference.record_key,
                "field": reference.field,
                "dataset_version": reference.dataset_version,
                "snapshot": reference.snapshot,
                "as_of": reference.as_of,
                "lineage": list(reference.lineage),
                "record": _json_copy(record),
            })
        return {
            "dataset_version": self.dataset_version,
            "observation_snapshot": self.snapshot,
            "tool_calls": self.tool_calls,
            "evidence": rows,
            "truncated": self.truncated,
            "omitted_records": self.omitted_records,
            "duplicate_records": self.duplicate_records,
        }

    # The refs are retained separately from the public alias map for payload
    # provenance serialization; this property is set during construction.
    _references: tuple[EvidenceReference, ...] = ()

    @property
    def records(self) -> tuple[Mapping[str, object], ...]:
        """Return detached records so callers cannot invalidate byte accounting."""
        records: list[Mapping[str, object]] = []
        for record in self._records:
            copied = _json_copy(record)
            if not isinstance(copied, Mapping):
                raise ValueError("copied evidence record is not a mapping")
            records.append(copied)
        return tuple(records)


def build_evidence_context(
    references: Sequence[EvidenceReference],
    records: Sequence[Mapping[str, object]],
    *,
    snapshot: int,
    dataset_version: str,
    tool_calls: int = 0,
    max_records: int = 64,
    max_bytes: int = 12_000,
) -> EvidenceContext:
    """Build a deterministic prompt context without inventing or dropping rows silently.

    References and records are paired by their input order. Any mismatch or
    reference outside the requested dataset/snapshot boundary is rejected.
    Exact repeated reference/record pairs are collapsed, counted separately,
    and do not count as omitted. A reference paired with different record
    content remains as a distinct row. When a configured limit is reached,
    only a stable prefix is included and the omitted count is exposed.
    """
    if not isinstance(snapshot, int) or snapshot < 0:
        raise ValueError("snapshot must be a non-negative integer")
    if not isinstance(dataset_version, str) or not dataset_version.strip():
        raise ValueError("dataset_version is required")
    for name, value in (("tool_calls", tool_calls), ("max_records", max_records), ("max_bytes", max_bytes)):
        if not isinstance(value, int) or value < (1 if name == "max_bytes" else 0):
            raise ValueError(f"{name} is outside its allowed range")
    if len(references) != len(records):
        raise ValueError("each evidence reference must have exactly one record")

    copied_records: list[Mapping[str, object]] = []
    for reference, record in zip(references, records, strict=True):
        if not isinstance(reference, EvidenceReference):
            raise ValueError("references must be EvidenceReference values")
        if reference.dataset_version != dataset_version:
            raise ValueError("evidence reference dataset_version does not match context")
        if reference.snapshot is None or reference.snapshot > snapshot:
            raise ValueError("evidence reference is outside the observation boundary")
        if not isinstance(record, Mapping):
            raise ValueError("each evidence record must be a mapping")
        copied = _json_copy(record)
        if not isinstance(copied, dict):
            raise ValueError("each evidence record must serialize as a JSON object")
        copied_records.append(copied)

    # Collapse only exact repeated evidence pairs. Keep the first occurrence
    # and preserve order; a repeated reference with a different record remains
    # distinct and is never silently discarded.
    unique_references: list[EvidenceReference] = []
    unique_records: list[Mapping[str, object]] = []
    seen_pairs: set[tuple[EvidenceReference, bytes]] = set()
    for reference, record in zip(references, copied_records, strict=True):
        identity = (reference, _encode(record))
        if identity in seen_pairs:
            continue
        seen_pairs.add(identity)
        unique_references.append(reference)
        unique_records.append(record)

    references = tuple(unique_references)
    copied_records = unique_records
    total = len(references)
    duplicate_records = len(records) - total
    record_limit = min(total, max_records)

    def make_context(count: int) -> EvidenceContext:
        kept_refs = tuple(references[:count])
        kept_records = tuple(copied_records[:count])
        omitted = total - count
        truncated = omitted > 0
        aliases = EvidenceAliasMap.from_references(kept_refs)
        # Build once without depending on context_bytes; payload size is
        # recomputed below using the exact public serialization.
        candidate = EvidenceContext(
            aliases=aliases,
            dataset_version=dataset_version,
            snapshot=snapshot,
            tool_calls=tool_calls,
            _records=kept_records,
            truncated=truncated,
            omitted_records=omitted,
            duplicate_records=duplicate_records,
            context_bytes=0,
            _references=kept_refs,
        )
        return candidate

    chosen: EvidenceContext | None = None
    for count in range(record_limit, -1, -1):
        candidate = make_context(count)
        size = len(_encode(candidate.as_prompt_payload()))
        if size <= max_bytes:
            chosen = EvidenceContext(
                aliases=candidate.aliases,
                dataset_version=dataset_version,
                snapshot=snapshot,
                tool_calls=tool_calls,
                _records=candidate._records,
                truncated=candidate.truncated,
                omitted_records=candidate.omitted_records,
                duplicate_records=candidate.duplicate_records,
                context_bytes=size,
                _references=candidate._references,
            )
            break
    if chosen is None:
        raise ValueError("max_bytes is too small for context metadata")
    return chosen
