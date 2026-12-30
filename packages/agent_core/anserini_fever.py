"""Small TREC-format adapter for the published Anserini FEVER pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


@dataclass(frozen=True)
class AnseriniPageHit:
    """A returned FEVER page ID from an Anserini TREC run file."""

    page_title: str
    rank: int
    score: float


def write_topics(visible_claims: Sequence[Mapping[str, str]], path: Path) -> dict[str, str]:
    """Write numeric TsvInt topics and return query-ID to opaque-ID mapping."""
    lines: list[str] = []
    mapping: dict[str, str] = {}
    seen: set[str] = set()
    for number, row in enumerate(visible_claims, start=1):
        if set(row) != {"opaque_id", "claim", "initial_query"}:
            raise ValueError("visible FEVER rows must contain only opaque_id, claim, initial_query")
        opaque_id, query = row["opaque_id"], row["initial_query"]
        if not opaque_id or opaque_id in seen or not query or "\n" in query or "\t" in query:
            raise ValueError("visible FEVER query IDs and text must be non-empty and unique")
        if row["claim"] != query:
            raise ValueError("frozen initial query must exactly equal the claim")
        query_id = str(number)
        mapping[query_id] = opaque_id
        seen.add(opaque_id)
        lines.append(f"{query_id}\t{query}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mapping


def parse_trec_run(path: Path, query_mapping: Mapping[str, str], *, hits_per_query: int) -> dict[str, tuple[AnseriniPageHit, ...]]:
    """Parse and validate a TREC run, returning original FEVER page IDs."""
    if not isinstance(hits_per_query, int) or isinstance(hits_per_query, bool) or hits_per_query < 1:
        raise ValueError("hits_per_query must be a positive integer")
    rows: dict[str, list[AnseriniPageHit]] = {opaque_id: [] for opaque_id in query_mapping.values()}
    seen_docs: dict[str, set[str]] = {opaque_id: set() for opaque_id in query_mapping.values()}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if len(fields) != 6:
            raise ValueError(f"invalid TREC run row at line {line_number}")
        query_id, _, page_title, rank_text, score_text, _ = fields
        if query_id not in query_mapping:
            raise ValueError(f"unexpected Anserini query ID: {query_id}")
        opaque_id = query_mapping[query_id]
        rank = int(rank_text)
        if page_title in seen_docs[opaque_id] or rank != len(rows[opaque_id]) + 1:
            raise ValueError(f"duplicate or non-contiguous page rank for {opaque_id}")
        seen_docs[opaque_id].add(page_title)
        if len(rows[opaque_id]) < hits_per_query:
            rows[opaque_id].append(AnseriniPageHit(page_title, rank, float(score_text)))
    return {opaque_id: tuple(hits) for opaque_id, hits in rows.items()}
