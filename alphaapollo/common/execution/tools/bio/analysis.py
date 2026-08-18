"""Deterministic pathway enrichment over Bio differential-expression artifacts."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_STRICT = ConfigDict(extra="forbid", strict=True, frozen=True)


class PathwayEnrichInput(BaseModel):
    """Model-visible input; the gene-set profile is bound by composition."""

    model_config = _STRICT

    differential_expression_artifact_id: str = Field(min_length=1)
    top_n: int = Field(default=10, ge=1, le=100)


@dataclass(frozen=True, slots=True, init=False)
class PathwayEnrichmentProfile:
    """One task-bound gene-set collection and enrichment policy."""

    revision: str
    gene_sets: Mapping[str, frozenset[str]]
    universe_gene_ids: frozenset[str]
    genes_per_direction: int
    min_overlap: int

    def __init__(
        self,
        *,
        revision: str,
        gene_sets: Mapping[str, Iterable[str]],
        universe_gene_ids: Iterable[str],
        genes_per_direction: int = 50,
        min_overlap: int = 1,
    ) -> None:
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("pathway profile revision must be non-empty")
        if isinstance(genes_per_direction, bool) or not isinstance(genes_per_direction, int):
            raise TypeError("genes_per_direction must be an int")
        if isinstance(min_overlap, bool) or not isinstance(min_overlap, int):
            raise TypeError("min_overlap must be an int")
        if genes_per_direction < 1 or min_overlap < 1:
            raise ValueError("pathway profile limits must be positive")

        universe = frozenset(universe_gene_ids)
        if len(universe) < 2 or any(
            not isinstance(gene, str) or not gene.strip() for gene in universe
        ):
            raise ValueError("pathway profile universe must contain at least two gene IDs")

        normalized: dict[str, frozenset[str]] = {}
        for pathway_id, raw_genes in gene_sets.items():
            if not isinstance(pathway_id, str) or not pathway_id.strip():
                raise ValueError("pathway IDs must be non-empty strings")
            genes = frozenset(raw_genes)
            if not genes or any(not isinstance(gene, str) or not gene.strip() for gene in genes):
                raise ValueError(f"pathway {pathway_id!r} must contain non-empty gene IDs")
            unknown = genes.difference(universe)
            if unknown:
                raise ValueError(f"pathway {pathway_id!r} contains genes outside the task universe")
            normalized[pathway_id] = genes
        if not normalized:
            raise ValueError("pathway profile must contain at least one gene set")

        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "gene_sets", MappingProxyType(normalized))
        object.__setattr__(self, "universe_gene_ids", universe)
        object.__setattr__(self, "genes_per_direction", genes_per_direction)
        object.__setattr__(self, "min_overlap", min_overlap)


class PathwayEnricher:
    """Run task-bound over-representation analysis without hidden model inputs."""

    def __init__(self, profile: PathwayEnrichmentProfile) -> None:
        if not isinstance(profile, PathwayEnrichmentProfile):
            raise TypeError("profile must be a PathwayEnrichmentProfile")
        self._profile = profile

    @property
    def revision(self) -> str:
        return self._profile.revision

    def enrich(self, payload: Any, *, top_n: int) -> Mapping[str, Any]:
        rows = _differential_expression_rows(payload)
        universe = self._profile.universe_gene_ids
        unknown_genes = {row[1] for row in rows}.difference(universe)
        if unknown_genes:
            raise ValueError("differential-expression genes are outside the task universe")

        candidate_order = tuple(dict.fromkeys(row[0] for row in rows))
        by_candidate: dict[str, list[tuple[str, float]]] = {
            candidate_id: [] for candidate_id in candidate_order
        }
        seen: set[tuple[str, str]] = set()
        for candidate_id, gene_id, effect_size in rows:
            key = (candidate_id, gene_id)
            if key in seen:
                raise ValueError("differential-expression rows must be unique per candidate/gene")
            seen.add(key)
            by_candidate[candidate_id].append((gene_id, effect_size))

        output_rows: list[dict[str, Any]] = []
        dispositions: list[dict[str, str]] = []
        for candidate_id in candidate_order:
            candidate_rows = self._candidate_rows(
                candidate_id,
                by_candidate[candidate_id],
                universe,
            )
            candidate_rows.sort(
                key=lambda row: (
                    row["adjusted_p_value"],
                    -abs(row["score"]),
                    row["pathway_id"],
                    row["direction"],
                )
            )
            selected = candidate_rows[:top_n]
            output_rows.extend(selected)
            dispositions.append(
                {
                    "candidate_id": candidate_id,
                    "status": "matched" if selected else "no_match",
                }
            )

        return {
            "rows": output_rows,
            "candidate_dispositions": dispositions,
            "gene_set_revision": self._profile.revision,
            "universe_gene_count": len(universe),
            "genes_per_direction": self._profile.genes_per_direction,
        }

    def _candidate_rows(
        self,
        candidate_id: str,
        effects: Sequence[tuple[str, float]],
        universe: frozenset[str],
    ) -> list[dict[str, Any]]:
        ranked = {
            "up": sorted(
                ((gene, value) for gene, value in effects if value > 0),
                key=lambda item: (-item[1], item[0]),
            )[: self._profile.genes_per_direction],
            "down": sorted(
                ((gene, value) for gene, value in effects if value < 0),
                key=lambda item: (item[1], item[0]),
            )[: self._profile.genes_per_direction],
        }
        records: list[dict[str, Any]] = []
        for direction, selected_rows in ranked.items():
            if not selected_rows:
                continue
            selected = tuple(gene for gene, _ in selected_rows)
            raw: list[dict[str, Any]] = []
            for pathway_id, declared_genes in self._profile.gene_sets.items():
                pathway_genes = declared_genes.intersection(universe)
                leading_edge = tuple(gene for gene in selected if gene in pathway_genes)
                if len(leading_edge) < self._profile.min_overlap:
                    continue
                p_value = _hypergeometric_tail(
                    population=len(universe),
                    successes=len(pathway_genes),
                    draws=len(selected),
                    observed=len(leading_edge),
                )
                raw.append(
                    {
                        "candidate_id": candidate_id,
                        "pathway_id": pathway_id,
                        "direction": direction,
                        "p_value": p_value,
                        "overlap_count": len(leading_edge),
                        "selected_gene_count": len(selected),
                        "pathway_gene_count": len(pathway_genes),
                        "leading_edge_gene_ids": list(leading_edge),
                    }
                )
            _add_bh_adjustment(raw)
            for record in raw:
                sign = 1.0 if direction == "up" else -1.0
                record["score"] = sign * -math.log10(
                    max(record["adjusted_p_value"], float.fromhex("0x1.0p-1022"))
                )
            records.extend(raw)
        return records


def _differential_expression_rows(payload: Any) -> tuple[tuple[str, str, float], ...]:
    if (
        not isinstance(payload, Mapping)
        or payload.get("kind") != "differential_expression_evidence"
    ):
        raise ValueError("artifact must be differential_expression_evidence")
    data = payload.get("data")
    raw_rows = data.get("rows") if isinstance(data, Mapping) else None
    if not isinstance(raw_rows, Sequence) or isinstance(raw_rows, (str, bytes)) or not raw_rows:
        raise ValueError("differential-expression artifact must contain rows")

    parsed: list[tuple[str, str, float]] = []
    for raw in raw_rows:
        if not isinstance(raw, Mapping):
            raise ValueError("differential-expression rows must be objects")
        candidate_id = raw.get("candidate_id")
        gene_id = raw.get("gene_id")
        effect_size = raw.get("effect_size")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        if not isinstance(gene_id, str) or not gene_id.strip():
            raise ValueError("gene_id must be a non-empty string")
        if (
            isinstance(effect_size, bool)
            or not isinstance(effect_size, (int, float))
            or not math.isfinite(effect_size)
        ):
            raise ValueError("effect_size must be finite")
        parsed.append((candidate_id, gene_id, float(effect_size)))
    return tuple(parsed)


def _log_combination(total: int, selected: int) -> float:
    if selected < 0 or selected > total:
        return -math.inf
    return math.lgamma(total + 1) - math.lgamma(selected + 1) - math.lgamma(total - selected + 1)


def _hypergeometric_tail(*, population: int, successes: int, draws: int, observed: int) -> float:
    upper = min(successes, draws)
    logs = [
        _log_combination(successes, overlap)
        + _log_combination(population - successes, draws - overlap)
        - _log_combination(population, draws)
        for overlap in range(observed, upper + 1)
    ]
    finite = [value for value in logs if math.isfinite(value)]
    if not finite:
        raise ValueError("invalid hypergeometric parameters")
    peak = max(finite)
    return min(1.0, math.exp(peak) * sum(math.exp(value - peak) for value in finite))


def _add_bh_adjustment(records: list[dict[str, Any]]) -> None:
    ordered = sorted(enumerate(records), key=lambda item: (item[1]["p_value"], item[0]))
    adjusted = 1.0
    total = len(ordered)
    for reverse_rank, (index, record) in enumerate(reversed(ordered), start=1):
        rank = total - reverse_rank + 1
        adjusted = min(adjusted, record["p_value"] * total / rank)
        records[index]["adjusted_p_value"] = min(1.0, adjusted)


__all__ = ["PathwayEnrichInput", "PathwayEnricher", "PathwayEnrichmentProfile"]
