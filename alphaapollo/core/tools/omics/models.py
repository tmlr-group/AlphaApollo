"""Serializable omics data contracts for lightweight Phase 3 workflows."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

JsonMapping = Mapping[str, Any]

__all__ = [
    "DifferentialExpressionResult",
    "EnrichmentResult",
    "MultiOmicsArtifact",
    "OmicsDataset",
    "PathwayActivityResult",
    "QcMetrics",
    "SingleCellWorkflowConfig",
    "SingleCellWorkflowResult",
    "SpatialMetadata",
]


def _primitive(value: Any) -> Any:
    """Convert NumPy/Pandas scalar values into JSON-friendly Python primitives."""

    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    return value


def _frame_to_records(frame: pd.DataFrame) -> dict[str, Any]:
    """Represent a DataFrame with explicit index, columns, and record rows."""

    normalized = frame.copy()
    normalized.index = normalized.index.map(str)
    normalized.columns = normalized.columns.map(str)
    return {
        "index": [str(index) for index in normalized.index],
        "columns": [str(column) for column in normalized.columns],
        "records": [
            {str(column): _primitive(value) for column, value in row.items()}
            for row in normalized.to_dict(orient="records")
        ],
    }


def _series_to_mapping(series: pd.Series) -> dict[str, Any]:
    """Represent a Series as a deterministic index-keyed mapping."""

    normalized = series.copy()
    normalized.index = normalized.index.map(str)
    return {str(index): _primitive(value) for index, value in normalized.items()}


def _array_to_rows(array: np.ndarray) -> list[list[Any]]:
    """Represent an ndarray as nested primitive Python lists."""

    return [[_primitive(value) for value in row] for row in np.asarray(array).tolist()]


def _mapping_to_dict(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively convert common table and scalar containers to JSON-friendly dicts."""

    converted: dict[str, Any] = {}
    for key, value in mapping.items():
        converted[str(key)] = _to_jsonable(value)
    return converted


def _sequence_to_list(values: Sequence[Any]) -> list[Any]:
    return [_to_jsonable(value) for value in values]


def _to_jsonable(value: Any) -> Any:
    """Convert public contract fields into JSON-friendly primitives."""

    if isinstance(value, pd.DataFrame):
        return _frame_to_records(value)
    if isinstance(value, pd.Series):
        return _series_to_mapping(value)
    if isinstance(value, np.ndarray):
        return _array_to_rows(value)
    if isinstance(value, Mapping):
        return _mapping_to_dict(value)
    if isinstance(value, tuple | list):
        return _sequence_to_list(value)
    if hasattr(value, "to_dict") and value.__class__.__module__ == __name__:
        return value.to_dict()
    return _primitive(value)


@dataclass(frozen=True)
class SpatialMetadata:
    """Optional spatial coordinates and coordinate-system metadata."""

    coordinates: pd.DataFrame = field(default_factory=pd.DataFrame)
    coordinate_system: str = "unknown"
    spot_diameter: float | None = None
    image_uri: str | None = None
    provenance: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "coordinates": _frame_to_records(self.coordinates),
            "coordinate_system": self.coordinate_system,
            "spot_diameter": self.spot_diameter,
            "image_uri": self.image_uri,
            "provenance": list(self.provenance),
        }


@dataclass(frozen=True)
class OmicsDataset:
    """Observation-by-feature omics matrix with explicit metadata and provenance."""

    matrix: pd.DataFrame
    obs: pd.DataFrame = field(default_factory=pd.DataFrame)
    var: pd.DataFrame = field(default_factory=pd.DataFrame)
    modality: str = "rna"
    source: str = ""
    normalized: pd.DataFrame | None = None
    spatial: SpatialMetadata | None = None
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        matrix = self.matrix.copy()
        matrix.index = matrix.index.map(str)
        matrix.columns = matrix.columns.map(str)
        object.__setattr__(self, "matrix", matrix)

        obs = self.obs.copy()
        if obs.empty:
            obs = pd.DataFrame(index=matrix.index)
        obs.index = obs.index.map(str)
        object.__setattr__(self, "obs", obs.reindex(matrix.index))

        var = self.var.copy()
        if var.empty:
            var = pd.DataFrame(index=matrix.columns)
        var.index = var.index.map(str)
        object.__setattr__(self, "var", var.reindex(matrix.columns))

        if self.normalized is not None:
            normalized = self.normalized.copy()
            normalized.index = normalized.index.map(str)
            normalized.columns = normalized.columns.map(str)
            object.__setattr__(self, "normalized", normalized.reindex(index=matrix.index, columns=matrix.columns))

    def to_dict(self) -> dict[str, Any]:
        return {
            "matrix": _frame_to_records(self.matrix),
            "obs": _frame_to_records(self.obs),
            "var": _frame_to_records(self.var),
            "modality": self.modality,
            "source": self.source,
            "normalized": _frame_to_records(self.normalized) if self.normalized is not None else None,
            "spatial": self.spatial.to_dict() if self.spatial else None,
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class QcMetrics:
    """Core single-cell quality-control metrics."""

    cell_total_counts: pd.Series
    cell_detected_features: pd.Series
    feature_detected_cells: pd.Series
    parameters: Mapping[str, Any] = field(default_factory=dict)
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_total_counts": _series_to_mapping(self.cell_total_counts),
            "cell_detected_features": _series_to_mapping(self.cell_detected_features),
            "feature_detected_cells": _series_to_mapping(self.feature_detected_cells),
            "parameters": _mapping_to_dict(self.parameters),
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class SingleCellWorkflowConfig:
    """Configuration for deterministic lightweight single-cell preprocessing."""

    target_sum: float = 10_000.0
    log1p: bool = True
    n_components: int = 2
    n_neighbors: int = 2
    cluster_distance_quantile: float = 0.5
    min_counts: float = 0.0
    min_detected_features: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_sum": self.target_sum,
            "log1p": self.log1p,
            "n_components": self.n_components,
            "n_neighbors": self.n_neighbors,
            "cluster_distance_quantile": self.cluster_distance_quantile,
            "min_counts": self.min_counts,
            "min_detected_features": self.min_detected_features,
        }


@dataclass(frozen=True)
class SingleCellWorkflowResult:
    """Structured output from QC, normalization, reduction, and clustering."""

    dataset: OmicsDataset
    normalized: OmicsDataset
    qc: QcMetrics
    embedding: pd.DataFrame
    neighbors: Mapping[str, tuple[str, ...]]
    clusters: pd.Series
    config: SingleCellWorkflowConfig
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset.to_dict(),
            "normalized": self.normalized.to_dict(),
            "qc": self.qc.to_dict(),
            "embedding": _frame_to_records(self.embedding),
            "neighbors": {str(cell): [str(neighbor) for neighbor in neighbors] for cell, neighbors in self.neighbors.items()},
            "clusters": _series_to_mapping(self.clusters),
            "config": self.config.to_dict(),
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class DifferentialExpressionResult:
    """Shared DEG result envelope for later Phase 3 plans."""

    table: pd.DataFrame
    groupby: str
    reference: str | None = None
    parameters: Mapping[str, Any] = field(default_factory=dict)
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "table": _frame_to_records(self.table),
            "groupby": self.groupby,
            "reference": self.reference,
            "parameters": _mapping_to_dict(self.parameters),
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class EnrichmentResult:
    """Shared enrichment result envelope for local gene-set analysis."""

    table: pd.DataFrame
    gene_sets: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    parameters: Mapping[str, Any] = field(default_factory=dict)
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "table": _frame_to_records(self.table),
            "gene_sets": {str(name): [str(gene) for gene in genes] for name, genes in self.gene_sets.items()},
            "parameters": _mapping_to_dict(self.parameters),
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class PathwayActivityResult:
    """Shared pathway-activity envelope for KEGG/KGML-linked omics evidence."""

    table: pd.DataFrame
    region_links: Mapping[str, JsonMapping] = field(default_factory=dict)
    hub_links: Mapping[str, JsonMapping] = field(default_factory=dict)
    parameters: Mapping[str, Any] = field(default_factory=dict)
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "table": _frame_to_records(self.table),
            "region_links": _mapping_to_dict(self.region_links),
            "hub_links": _mapping_to_dict(self.hub_links),
            "parameters": _mapping_to_dict(self.parameters),
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class MultiOmicsArtifact:
    """Shared multimodal artifact envelope for later integration plans."""

    modalities: Mapping[str, OmicsDataset]
    shared_obs: pd.DataFrame = field(default_factory=pd.DataFrame)
    spatial: SpatialMetadata | None = None
    embeddings: Mapping[str, pd.DataFrame] = field(default_factory=dict)
    parameters: Mapping[str, Any] = field(default_factory=dict)
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "modalities": {str(name): dataset.to_dict() for name, dataset in self.modalities.items()},
            "shared_obs": _frame_to_records(self.shared_obs),
            "spatial": self.spatial.to_dict() if self.spatial else None,
            "embeddings": {str(name): _frame_to_records(frame) for name, frame in self.embeddings.items()},
            "parameters": _mapping_to_dict(self.parameters),
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }
