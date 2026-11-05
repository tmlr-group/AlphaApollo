"""Fixed in-container operations for Apollo-Bio analysis tools."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from analysis import (
    DifferentialExpressionAnalyzer,
    FeatureCatalog,
    PathwayEnricher,
    PathwayEnrichmentProfile,
    QualityControl,
    ResponseMatrix,
)

_WORKSPACE = Path("/workspace")


def _input_path(request: Mapping[str, Any], logical_name: str) -> Path:
    for item in request["inputs"]:
        if item["logical_name"] == logical_name:
            return _WORKSPACE / item["relative_path"]
    raise ValueError(f"request has no {logical_name!r} input")


def _arguments(request: Mapping[str, Any], expected: set[str]) -> Mapping[str, Any]:
    arguments = request["arguments"]
    if not isinstance(arguments, Mapping) or set(arguments) != expected:
        raise ValueError("analysis arguments do not match the fixed operation contract")
    return arguments


def _strings(arguments: Mapping[str, Any]) -> tuple[str, str, str, tuple[str, ...]]:
    candidate_column = arguments["candidate_column"]
    cell_context_column = arguments["cell_context_column"]
    control_label = arguments["control_label"]
    candidate_ids = arguments["candidate_ids"]
    if any(
        not isinstance(value, str) or not value.strip()
        for value in (candidate_column, cell_context_column, control_label)
    ):
        raise ValueError("analysis column and control bindings must be non-empty strings")
    if (
        not isinstance(candidate_ids, Sequence)
        or isinstance(candidate_ids, (str, bytes))
        or not candidate_ids
        or any(not isinstance(value, str) or not value.strip() for value in candidate_ids)
        or len(set(candidate_ids)) != len(candidate_ids)
    ):
        raise ValueError("candidate_ids must be unique non-empty strings")
    return candidate_column, cell_context_column, control_label, tuple(candidate_ids)


def _read_matrices(
    request: Mapping[str, Any], arguments: Mapping[str, Any]
) -> tuple[ResponseMatrix, ResponseMatrix]:
    import anndata as ad
    import numpy as np

    candidate_column, context_column, control_label, candidate_ids = _strings(arguments)
    adata = ad.read_h5ad(_input_path(request, "matrix"))
    if candidate_column not in adata.obs or context_column not in adata.obs:
        raise ValueError("response matrix is missing a composition-bound obs column")
    labels = tuple(str(value) for value in adata.obs[candidate_column])
    contexts = tuple(str(value) for value in adata.obs[context_column])
    allowed = set(candidate_ids) | {control_label}
    if set(labels).difference(allowed):
        raise ValueError("response matrix contains an undeclared perturbation population")
    values = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    if values.ndim != 2:
        raise ValueError("response matrix must be two-dimensional")
    gene_ids = tuple(str(value) for value in adata.var_names)

    def matrix_for(positions: list[int], *, order: tuple[str, ...]) -> ResponseMatrix:
        return ResponseMatrix(
            gene_ids=gene_ids,
            candidate_ids=tuple(labels[index] for index in positions),
            cell_context_ids=tuple(contexts[index] for index in positions),
            values=tuple(tuple(float(value) for value in values[index]) for index in positions),
            candidate_order=order,
        )

    candidate_positions = [index for index, label in enumerate(labels) if label != control_label]
    control_positions = [index for index, label in enumerate(labels) if label == control_label]
    if not control_positions:
        raise ValueError("response matrix has no composition-bound control population")
    return (
        matrix_for(candidate_positions, order=candidate_ids),
        matrix_for(control_positions, order=(control_label,)),
    )


_MATRIX_ARGUMENTS = {
    "candidate_column",
    "cell_context_column",
    "control_label",
    "candidate_ids",
}


def feature_lookup(request: Mapping[str, Any]) -> Mapping[str, Any]:
    arguments = _arguments(request, _MATRIX_ARGUMENTS | {"feature_ids"})
    matrix, _ = _read_matrices(request, arguments)
    return {
        "data": FeatureCatalog().lookup(matrix, arguments["feature_ids"]),
        "outputs": [],
    }


def anndata_qc(request: Mapping[str, Any]) -> Mapping[str, Any]:
    arguments = _arguments(request, _MATRIX_ARGUMENTS)
    matrix, _ = _read_matrices(request, arguments)
    return {"data": QualityControl().summarize(matrix), "outputs": []}


def differential_expression(request: Mapping[str, Any]) -> Mapping[str, Any]:
    arguments = _arguments(request, _MATRIX_ARGUMENTS | {"top_n"})
    matrix, control = _read_matrices(request, arguments)
    analyzer = DifferentialExpressionAnalyzer(basal=control)
    return {
        "data": analyzer.analyze(matrix, top_n=arguments["top_n"]),
        "outputs": [],
    }


def pathway_enrich(request: Mapping[str, Any]) -> Mapping[str, Any]:
    arguments = _arguments(request, {"top_n"})
    differential = json.loads(_input_path(request, "differential_expression").read_text())
    raw_profile = json.loads(_input_path(request, "pathway_profile").read_text())
    if not isinstance(raw_profile, Mapping) or set(raw_profile) != {
        "revision",
        "gene_sets",
        "universe_gene_ids",
        "genes_per_direction",
        "min_overlap",
    }:
        raise ValueError("pathway profile has an invalid shape")
    profile = PathwayEnrichmentProfile(
        revision=raw_profile["revision"],
        gene_sets=raw_profile["gene_sets"],
        universe_gene_ids=raw_profile["universe_gene_ids"],
        genes_per_direction=raw_profile["genes_per_direction"],
        min_overlap=raw_profile["min_overlap"],
    )
    return {
        "data": PathwayEnricher(profile).enrich(differential, top_n=arguments["top_n"]),
        "outputs": [],
    }


OPERATIONS = {
    "feature_lookup": feature_lookup,
    "anndata_qc": anndata_qc,
    "differential_expression": differential_expression,
    "pathway_enrich": pathway_enrich,
}
