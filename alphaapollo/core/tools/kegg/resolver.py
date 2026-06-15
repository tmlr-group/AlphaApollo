"""Gene-symbol disambiguation helpers for KEGG lookups."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Protocol

from .parser import parse_link_table

__all__ = ["KeggSymbolCandidate", "KeggSymbolResolution", "KeggSymbolResolver"]


@dataclass(frozen=True)
class KeggSymbolCandidate:
    """A ranked candidate for a gene-symbol lookup."""

    entry_id: str
    symbol: str
    description: str
    raw_line: str = ""
    score: int = 0
    rank: int = 0


@dataclass(frozen=True)
class KeggSymbolResolution:
    """Resolved gene-symbol lookup with candidate ranking."""

    query: str
    organism: str
    candidates: tuple[KeggSymbolCandidate, ...]
    selected: KeggSymbolCandidate | None


class _KeggFindClient(Protocol):
    def find(self, database: str, query: str, option: str | None = None) -> str:  # pragma: no cover - protocol
        ...


def _candidate_symbol(description: str) -> str:
    prefix = description.split(";", 1)[0].strip()
    if prefix:
        return prefix.split()[0]
    return ""


def _score_candidate(query: str, symbol: str, description: str) -> int:
    query_upper = query.upper()
    symbol_upper = symbol.upper()
    description_upper = description.upper()
    score = 0
    if symbol_upper == query_upper:
        score += 1000
    elif symbol_upper.startswith(query_upper):
        score += 800 - len(symbol)
    elif query_upper.startswith(symbol_upper):
        score += 600 - len(symbol)
    elif query_upper in symbol_upper or query_upper in description_upper:
        score += 400 - len(symbol)
    else:
        score += 100 - len(symbol)
    if re.fullmatch(re.escape(query_upper), symbol_upper):
        score += 50
    return score


class KeggSymbolResolver:
    """Resolve gene symbols to ranked KEGG candidates."""

    def __init__(self, client: _KeggFindClient, organism: str = "hsa", database: str = "genes") -> None:
        self.client = client
        self.organism = organism
        self.database = database

    def resolve_gene_symbol(self, symbol: str, organism: str | None = None) -> KeggSymbolResolution:
        organism = organism or self.organism
        raw_payload = self.client.find(self.database, symbol, organism)
        candidates: list[KeggSymbolCandidate] = []
        for entry_id, description in parse_link_table(raw_payload):
            gene_symbol = _candidate_symbol(description)
            score = _score_candidate(symbol, gene_symbol, description)
            candidates.append(
                KeggSymbolCandidate(
                    entry_id=entry_id,
                    symbol=gene_symbol,
                    description=description,
                    raw_line=f"{entry_id}\t{description}",
                    score=score,
                )
            )

        candidates.sort(key=lambda candidate: (-candidate.score, len(candidate.symbol), candidate.symbol.upper(), candidate.entry_id))
        ranked_candidates = tuple(
            KeggSymbolCandidate(
                entry_id=candidate.entry_id,
                symbol=candidate.symbol,
                description=candidate.description,
                raw_line=candidate.raw_line,
                score=candidate.score,
                rank=index + 1,
            )
            for index, candidate in enumerate(candidates)
        )
        selected = ranked_candidates[0] if ranked_candidates else None
        return KeggSymbolResolution(query=symbol, organism=organism, candidates=ranked_candidates, selected=selected)

