"""Generic deterministic projection and hashing for JSON evidence records."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping, Sequence


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("projection data must contain only finite JSON values") from exc


@dataclass(frozen=True)
class RecordProjection:
    """A stable JSON snapshot of records in their original sequence order."""

    input_records: int
    output_records: int
    payload: tuple[Mapping[str, object], ...]


def project_records(records: Sequence[Mapping[str, object]]) -> RecordProjection:
    """Copy JSON object records without filtering, reordering, or domain assumptions."""
    projected: list[Mapping[str, object]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping")
        try:
            copied = json.loads(_canonical(record))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"record {index} is not a JSON object") from exc
        if not isinstance(copied, dict):
            raise ValueError(f"record {index} must serialize as a JSON object")
        projected.append(copied)
    payload = tuple(projected)
    return RecordProjection(len(records), len(payload), payload)


def projection_hash(projection: RecordProjection) -> str:
    """Return the SHA-256 of the canonical projected payload.

    Equivalence follows canonical JSON serialization: mapping key insertion
    order and insignificant JSON whitespace do not affect the hash, while
    record order, array order, value types, and values do. Unicode is encoded
    directly as UTF-8. No normalization, sorting of records, or domain-specific
    field handling is applied.
    """
    if not isinstance(projection, RecordProjection):
        raise TypeError("projection_hash expects a RecordProjection")
    return hashlib.sha256(_canonical(projection.payload)).hexdigest()
