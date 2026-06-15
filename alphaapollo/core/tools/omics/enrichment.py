"""Offline local enrichment and KGML-linked pathway activity scoring."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from alphaapollo.core.tools.kegg.centrality import KgmlPathwayRegion

from .differential import _bh_adjust
from .models import DifferentialExpressionResult, EnrichmentResult, PathwayActivityResult

__all__ = ["run_gene_set_enrichment", "score_pathway_activity"]

_ENRICHMENT_COLUMNS = [
    "term",
    "group",
    "source",
    "gene_set_size",
    "input_gene_count",
    "overlap_count",
    "overlap_genes",
    "p_value",
    "adjusted_p_value",
    "ranked_score",
    "combined_score",
    "provenance",
]

_PATHWAY_ACTIVITY_COLUMNS = [
    "region_id",
    "group",
    "source",
    "pathway_ids",
    "node_ids",
    "representative_names",
    "overlap_count",
    "overlap_genes",
    "activity_score",
    "ranked_score",
    "mean_log2_fold_change",
    "direction",
    "provenance",
]

_TOKEN_SPLIT_RE = re.compile(r"[\s,;/|]+")


def _clean_gene_token(value: object) -> str:
    token = str(value).strip()
    if not token:
        return ""
    token = token.split(":")[-1]
    token = token.strip("()[]{}")
    return token.upper()


def _expand_gene_aliases(values: Sequence[object] | object) -> tuple[str, ...]:
    if isinstance(values, str):
        raw_items: Sequence[object] = (values,)
    elif isinstance(values, Sequence):
        raw_items = values
    else:
        raw_items = (values,)
    aliases: list[str] = []
    for item in raw_items:
        for part in _TOKEN_SPLIT_RE.split(str(item)):
            cleaned = _clean_gene_token(part)
            if cleaned and cleaned not in aliases:
                aliases.append(cleaned)
    return tuple(aliases)


def _normalize_gene_sets(gene_sets: Mapping[str, Sequence[object]]) -> dict[str, tuple[str, ...]]:
    normalized: dict[str, tuple[str, ...]] = {}
    for name, genes in gene_sets.items():
        ordered: list[str] = []
        for gene in genes:
            for alias in _expand_gene_aliases(gene):
                if alias not in ordered:
                    ordered.append(alias)
        normalized[str(name)] = tuple(ordered)
    return dict(sorted(normalized.items(), key=lambda item: item[0]))


def _deg_table(deg_result: DifferentialExpressionResult) -> pd.DataFrame:
    table = deg_result.table.copy()
    if table.empty:
        return pd.DataFrame(columns=list(deg_result.table.columns) + ["gene_key"])
    table["gene"] = table["gene"].map(str)
    table["gene_key"] = table["gene"].map(_clean_gene_token)
    for column in ("log2_fold_change", "adjusted_p_value", "p_value", "statistic"):
        if column in table.columns:
            table[column] = pd.to_numeric(table[column], errors="coerce").fillna(0.0)
    return table


def _ranked_gene_weights(group_table: pd.DataFrame) -> dict[str, float]:
    if group_table.empty:
        return {}
    sorted_table = group_table.sort_values(
        by=["adjusted_p_value", "p_value", "log2_fold_change", "gene"],
        ascending=[True, True, False, True],
        key=lambda column: column.abs() if column.name == "log2_fold_change" else column,
        kind="mergesort",
    ).reset_index(drop=True)
    total = len(sorted_table)
    weights: dict[str, float] = {}
    for rank, row in enumerate(sorted_table.itertuples(index=False), start=1):
        gene_key = str(getattr(row, "gene_key"))
        logfc = abs(float(getattr(row, "log2_fold_change")))
        rank_weight = (total - rank + 1) / float(total)
        weights[gene_key] = max(weights.get(gene_key, 0.0), rank_weight * (1.0 + logfc))
    return weights


def _selected_gene_keys(group_table: pd.DataFrame, *, alpha: float, top_n: int) -> tuple[str, ...]:
    upregulated = group_table[group_table["direction"].map(str) == "up"] if "direction" in group_table.columns else group_table
    significant = upregulated[upregulated["adjusted_p_value"] <= float(alpha)] if not upregulated.empty else group_table.iloc[0:0]
    source = significant if not significant.empty else (upregulated if not upregulated.empty else group_table)
    ranked = source.sort_values(
        by=["adjusted_p_value", "p_value", "log2_fold_change", "gene"],
        ascending=[True, True, False, True],
        key=lambda column: column.abs() if column.name == "log2_fold_change" else column,
        kind="mergesort",
    )
    return tuple(str(gene) for gene in ranked["gene_key"].head(max(1, int(top_n))).tolist())


def _join(values: Sequence[object]) -> str:
    return ";".join(str(value) for value in values)


def _hypergeom_p_value(overlap_count: int, universe_size: int, gene_set_size: int, selected_count: int) -> float:
    if overlap_count <= 0 or universe_size <= 0 or gene_set_size <= 0 or selected_count <= 0:
        return 1.0
    return float(hypergeom.sf(overlap_count - 1, universe_size, gene_set_size, selected_count))


def run_gene_set_enrichment(
    deg_result: DifferentialExpressionResult,
    gene_sets: Mapping[str, Sequence[object]],
    *,
    alpha: float = 0.05,
    top_n: int = 25,
) -> EnrichmentResult:
    """Rank local gene sets by ORA overlap plus DEG rank signal.

    The implementation is dictionary-backed and offline-only. If no genes pass the
    adjusted-p-value threshold for a group, the top ranked genes provide a stable
    fallback input set so tiny synthetic fixtures still produce meaningful evidence.
    """

    normalized_sets = _normalize_gene_sets(gene_sets)
    table = _deg_table(deg_result)
    warnings = list(deg_result.warnings)
    rows: list[dict[str, object]] = []
    if table.empty:
        warnings.append("empty_deg_table")

    for group_label in tuple(sorted(str(group) for group in table["group"].dropna().unique())):
        group_table = table[table["group"].map(str) == group_label].copy()
        universe = tuple(sorted(str(gene) for gene in group_table["gene_key"].dropna().unique()))
        selected = _selected_gene_keys(group_table, alpha=alpha, top_n=min(top_n, max(1, len(universe))))
        weights = _ranked_gene_weights(group_table)
        selected_set = set(selected)
        universe_set = set(universe)
        for term, genes in normalized_sets.items():
            term_genes = tuple(gene for gene in genes if gene in universe_set)
            overlap = tuple(sorted(selected_set.intersection(term_genes)))
            p_value = _hypergeom_p_value(len(overlap), len(universe_set), len(set(term_genes)), len(selected_set))
            ranked_score = float(sum(weights.get(gene, 0.0) for gene in overlap))
            combined_score = float((len(overlap) / max(1, len(set(term_genes)))) + ranked_score + (-np.log10(max(p_value, 1e-300)) / 10.0))
            rows.append(
                {
                    "term": term,
                    "group": group_label,
                    "source": "local_gene_set",
                    "gene_set_size": int(len(set(term_genes))),
                    "input_gene_count": int(len(selected_set)),
                    "overlap_count": int(len(overlap)),
                    "overlap_genes": _join(overlap),
                    "p_value": p_value,
                    "adjusted_p_value": 1.0,
                    "ranked_score": ranked_score,
                    "combined_score": combined_score,
                    "provenance": f"local_gene_set:{term}",
                }
            )

    result_table = pd.DataFrame(rows, columns=_ENRICHMENT_COLUMNS)
    if not result_table.empty:
        adjusted: list[float] = []
        for _, group_rows in result_table.groupby("group", sort=True):
            group_adjusted = _bh_adjust(group_rows["p_value"].tolist())
            adjusted.extend(group_adjusted)
        result_table.loc[:, "adjusted_p_value"] = adjusted
        result_table = result_table.sort_values(
            by=["group", "overlap_count", "combined_score", "adjusted_p_value", "term"],
            ascending=[True, False, False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)

    return EnrichmentResult(
        table=result_table,
        gene_sets={term: tuple(genes) for term, genes in normalized_sets.items()},
        parameters={"method": "local_ora_ranked", "alpha": float(alpha), "top_n": int(top_n), "p_adjust": "benjamini-hochberg"},
        provenance=deg_result.provenance + ("run_gene_set_enrichment:local",),
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _region_gene_keys(region: KgmlPathwayRegion) -> tuple[str, ...]:
    ordered: list[str] = []
    for value in (*region.representative_names, *region.node_ids):
        for alias in _expand_gene_aliases(value):
            if alias not in ordered:
                ordered.append(alias)
    return tuple(ordered)


def _region_links(regions: Sequence[KgmlPathwayRegion]) -> dict[str, dict[str, object]]:
    return {
        region.region_id: {
            "node_ids": list(region.node_ids),
            "representative_names": list(region.representative_names),
            "pathway_ids": list(region.pathway_ids),
            "provenance": list(region.provenance),
            "score_components": dict(region.score_components),
        }
        for region in regions
    }


def _activity_rows_for_gene_sets(
    table: pd.DataFrame,
    gene_sets: Mapping[str, tuple[str, ...]],
    *,
    alpha: float,
    top_n: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for group_label in tuple(sorted(str(group) for group in table["group"].dropna().unique())):
        group_table = table[table["group"].map(str) == group_label].copy()
        selected = set(_selected_gene_keys(group_table, alpha=alpha, top_n=min(top_n, max(1, len(group_table)))))
        weights = _ranked_gene_weights(group_table)
        logfc_by_gene = {str(row.gene_key): float(row.log2_fold_change) for row in group_table.itertuples(index=False)}
        for term, genes in gene_sets.items():
            overlap = tuple(sorted(selected.intersection(genes)))
            mean_logfc = float(np.mean([logfc_by_gene[gene] for gene in overlap])) if overlap else 0.0
            ranked_score = float(sum(weights.get(gene, 0.0) for gene in overlap))
            activity_score = float(len(overlap) + ranked_score + abs(mean_logfc))
            rows.append(
                {
                    "region_id": f"gene_set:{term}",
                    "group": group_label,
                    "source": "local_gene_set",
                    "pathway_ids": term,
                    "node_ids": "",
                    "representative_names": _join(genes),
                    "overlap_count": int(len(overlap)),
                    "overlap_genes": _join(overlap),
                    "activity_score": activity_score,
                    "ranked_score": ranked_score,
                    "mean_log2_fold_change": mean_logfc,
                    "direction": "up" if mean_logfc > 0 else ("down" if mean_logfc < 0 else "flat"),
                    "provenance": f"local_gene_set:{term}",
                }
            )
    return rows


def score_pathway_activity(
    deg_result: DifferentialExpressionResult,
    kgml_regions: Sequence[KgmlPathwayRegion] | None = None,
    gene_sets: Mapping[str, Sequence[object]] | None = None,
    *,
    alpha: float = 0.05,
    top_n: int = 25,
) -> PathwayActivityResult:
    """Score local gene sets and Phase 2 KGML regions against a DEG result."""

    table = _deg_table(deg_result)
    warnings = list(deg_result.warnings)
    regions = tuple(kgml_regions or ())
    normalized_sets = _normalize_gene_sets(gene_sets or {})
    rows = _activity_rows_for_gene_sets(table, normalized_sets, alpha=alpha, top_n=top_n) if normalized_sets and not table.empty else []

    for group_label in tuple(sorted(str(group) for group in table["group"].dropna().unique())):
        group_table = table[table["group"].map(str) == group_label].copy()
        selected = set(_selected_gene_keys(group_table, alpha=alpha, top_n=min(top_n, max(1, len(group_table)))))
        weights = _ranked_gene_weights(group_table)
        logfc_by_gene = {str(row.gene_key): float(row.log2_fold_change) for row in group_table.itertuples(index=False)}
        for region in regions:
            region_genes = _region_gene_keys(region)
            overlap = tuple(sorted(selected.intersection(region_genes)))
            mean_logfc = float(np.mean([logfc_by_gene[gene] for gene in overlap])) if overlap else 0.0
            ranked_score = float(sum(weights.get(gene, 0.0) for gene in overlap))
            topology_score = float(sum(float(value) for value in region.score_components.values())) if region.score_components else 0.0
            activity_score = float(len(overlap) * 2.0 + ranked_score + abs(mean_logfc) + max(0.0, topology_score) / 10.0)
            rows.append(
                {
                    "region_id": region.region_id,
                    "group": group_label,
                    "source": "kgml_region",
                    "pathway_ids": _join(region.pathway_ids),
                    "node_ids": _join(region.node_ids),
                    "representative_names": _join(region.representative_names),
                    "overlap_count": int(len(overlap)),
                    "overlap_genes": _join(overlap),
                    "activity_score": activity_score,
                    "ranked_score": ranked_score,
                    "mean_log2_fold_change": mean_logfc,
                    "direction": "up" if mean_logfc > 0 else ("down" if mean_logfc < 0 else "flat"),
                    "provenance": _join(region.provenance),
                }
            )

    if table.empty:
        warnings.append("empty_deg_table")
    if not regions and not normalized_sets:
        warnings.append("no_pathway_activity_sources")

    result_table = pd.DataFrame(rows, columns=_PATHWAY_ACTIVITY_COLUMNS)
    if not result_table.empty:
        result_table = result_table.sort_values(
            by=["group", "overlap_count", "activity_score", "region_id"],
            ascending=[True, False, False, True],
            kind="mergesort",
        ).reset_index(drop=True)
    hub_links: dict[str, object] = defaultdict(dict)
    return PathwayActivityResult(
        table=result_table,
        region_links=_region_links(regions),
        hub_links=hub_links,
        parameters={"method": "kgml_region_ranked_overlap", "alpha": float(alpha), "top_n": int(top_n)},
        provenance=deg_result.provenance + ("score_pathway_activity:local_kgml",),
        warnings=tuple(dict.fromkeys(warnings)),
    )
