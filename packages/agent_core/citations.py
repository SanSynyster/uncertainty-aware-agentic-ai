"""Immutable case-local evidence citation aliases."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

from .contracts import EvidenceReference


@dataclass(frozen=True)
class EvidenceAliasMap:
    """Map E1/E2/... to exactly one canonical evidence reference."""

    aliases: Mapping[str, EvidenceReference]

    @classmethod
    def from_references(cls, references: Sequence[EvidenceReference]) -> "EvidenceAliasMap":
        mapping = {f"E{index}": reference for index, reference in enumerate(references, 1)}
        return cls(MappingProxyType(mapping))

    def resolve(self, alias: str) -> EvidenceReference:
        try:
            return self.aliases[alias]
        except KeyError as exc:
            raise ValueError(f"Unknown evidence alias: {alias}") from exc

    def canonical(self, alias: str) -> str:
        reference = self.resolve(alias)
        return f"{reference.source}:{reference.record_key}:{reference.field}:snapshot:{reference.snapshot}"

    def as_prompt_records(self) -> tuple[dict[str, object], ...]:
        return tuple(
            {
                "alias": alias,
                "source": reference.source,
                "record_key": reference.record_key,
                "field": reference.field,
                "snapshot": reference.snapshot,
            }
            for alias, reference in self.aliases.items()
        )
