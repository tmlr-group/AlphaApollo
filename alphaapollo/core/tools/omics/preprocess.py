"""Deterministic lightweight preprocessing helpers for single-cell style matrices."""
from __future__ import annotations

from collections import deque
from typing import Mapping

import numpy as np
import pandas as pd

from .models import OmicsDataset, QcMetrics, SingleCellWorkflowConfig, SingleCellWorkflowResult

__all__ = [
    "compute_qc_metrics",
    "compute_svd_embedding",
    "find_nearest_neighbors",
    "normalize_counts",
    "run_single_cell_workflow",
    "stable_graph_clusters",
]


def _numeric_matrix(dataset: OmicsDataset) -> pd.DataFrame:
    """Return the expression matrix as numeric values with stable labels."""

    matrix = dataset.matrix.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    matrix.index = matrix.index.map(str)
    matrix.columns = matrix.columns.map(str)
    return matrix.astype(float)


def compute_qc_metrics(dataset: OmicsDataset) -> QcMetrics:
    """Compute per-observation and per-feature QC metrics for an omics matrix."""

    matrix = _numeric_matrix(dataset)
    cell_total_counts = matrix.sum(axis=1)
    cell_detected_features = (matrix > 0).sum(axis=1)
    feature_detected_cells = (matrix > 0).sum(axis=0)
    return QcMetrics(
        cell_total_counts=cell_total_counts,
        cell_detected_features=cell_detected_features,
        feature_detected_cells=feature_detected_cells,
        parameters={"orientation": "observations_by_features"},
        provenance=dataset.provenance + ("compute_qc_metrics",),
        warnings=dataset.warnings,
    )


def normalize_counts(dataset: OmicsDataset, target_sum: float = 10_000.0, log1p: bool = True) -> OmicsDataset:
    """Library-size normalize counts and optionally log-transform them without mutating input."""

    matrix = _numeric_matrix(dataset)
    library_sizes = matrix.sum(axis=1)
    safe_library_sizes = library_sizes.replace(0, np.nan)
    scaled = matrix.div(safe_library_sizes, axis=0).fillna(0.0) * float(target_sum)
    if log1p:
        scaled = np.log1p(scaled)
    normalized = pd.DataFrame(scaled, index=matrix.index, columns=matrix.columns)
    warnings = list(dataset.warnings)
    if (library_sizes <= 0).any():
        zero_cells = tuple(str(cell) for cell in library_sizes.index[library_sizes <= 0])
        warnings.append(f"zero_library_size_cells:{','.join(zero_cells)}")
    return OmicsDataset(
        matrix=dataset.matrix,
        obs=dataset.obs,
        var=dataset.var,
        modality=dataset.modality,
        source=dataset.source,
        normalized=normalized,
        spatial=dataset.spatial,
        provenance=dataset.provenance + (f"normalize_counts:target_sum={float(target_sum)}:log1p={bool(log1p)}",),
        warnings=tuple(warnings),
    )


def _svd_sign_flip(scores: np.ndarray, loadings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply deterministic sign handling similar to sklearn's svd_flip."""

    if loadings.size == 0:
        return scores, loadings
    flipped_scores = scores.copy()
    flipped_loadings = loadings.copy()
    for component_idx in range(flipped_loadings.shape[0]):
        loading_vector = flipped_loadings[component_idx]
        if loading_vector.size == 0:
            continue
        anchor_idx = int(np.argmax(np.abs(loading_vector)))
        if loading_vector[anchor_idx] < 0:
            flipped_scores[:, component_idx] *= -1
            flipped_loadings[component_idx, :] *= -1
    return flipped_scores, flipped_loadings


def compute_svd_embedding(dataset: OmicsDataset, n_components: int = 2) -> pd.DataFrame:
    """Compute a deterministic PCA/SVD embedding from normalized or raw values."""

    matrix = dataset.normalized if dataset.normalized is not None else _numeric_matrix(dataset)
    values = np.asarray(matrix, dtype=float)
    if values.size == 0:
        columns = [f"PC{i + 1}" for i in range(max(0, int(n_components)))]
        return pd.DataFrame(index=matrix.index, columns=columns, dtype=float).fillna(0.0)

    centered = values - values.mean(axis=0, keepdims=True)
    max_components = max(0, min(int(n_components), centered.shape[0], centered.shape[1]))
    columns = [f"PC{i + 1}" for i in range(max(0, int(n_components)))]
    if max_components == 0:
        return pd.DataFrame(0.0, index=matrix.index, columns=columns)

    u, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
    scores = u[:, :max_components] * singular_values[:max_components]
    loadings = vh[:max_components, :]
    scores, _ = _svd_sign_flip(scores, loadings)

    if max_components < int(n_components):
        padding = np.zeros((scores.shape[0], int(n_components) - max_components), dtype=float)
        scores = np.hstack([scores, padding])
    return pd.DataFrame(scores, index=matrix.index, columns=columns)


def _pairwise_distances(embedding: pd.DataFrame) -> pd.DataFrame:
    values = np.asarray(embedding, dtype=float)
    if values.shape[0] == 0:
        return pd.DataFrame(index=embedding.index, columns=embedding.index, dtype=float)
    deltas = values[:, None, :] - values[None, :, :]
    distances = np.sqrt(np.sum(deltas * deltas, axis=2))
    return pd.DataFrame(distances, index=embedding.index, columns=embedding.index)


def find_nearest_neighbors(embedding: pd.DataFrame, n_neighbors: int = 2) -> dict[str, tuple[str, ...]]:
    """Find nearest-neighbor observation IDs with deterministic tie handling."""

    distances = _pairwise_distances(embedding)
    cell_ids = [str(cell) for cell in embedding.index]
    neighbor_count = max(0, min(int(n_neighbors), max(0, len(cell_ids) - 1)))
    neighbors: dict[str, tuple[str, ...]] = {}
    for cell_id in cell_ids:
        ordered = sorted(
            (str(other_id) for other_id in cell_ids if str(other_id) != cell_id),
            key=lambda other_id: (float(distances.loc[cell_id, other_id]), other_id),
        )
        neighbors[cell_id] = tuple(ordered[:neighbor_count])
    return neighbors


def stable_graph_clusters(
    embedding: pd.DataFrame,
    neighbors: Mapping[str, tuple[str, ...]],
    distance_quantile: float = 0.5,
) -> pd.Series:
    """Cluster observations as connected components over thresholded neighbor edges."""

    distances = _pairwise_distances(embedding)
    cell_ids = [str(cell) for cell in embedding.index]
    edge_distances: list[float] = []
    for cell_id, cell_neighbors in neighbors.items():
        for neighbor_id in cell_neighbors:
            if cell_id in distances.index and neighbor_id in distances.columns:
                edge_distances.append(float(distances.loc[cell_id, neighbor_id]))

    if not edge_distances:
        return pd.Series([0 for _ in cell_ids], index=embedding.index, name="cluster", dtype=int)

    quantile = min(1.0, max(0.0, float(distance_quantile)))
    threshold = float(np.quantile(edge_distances, quantile))
    adjacency = {cell_id: set() for cell_id in cell_ids}
    for cell_id, cell_neighbors in neighbors.items():
        for neighbor_id in cell_neighbors:
            if cell_id not in adjacency or neighbor_id not in adjacency:
                continue
            if float(distances.loc[cell_id, neighbor_id]) <= threshold:
                adjacency[cell_id].add(neighbor_id)
                adjacency[neighbor_id].add(cell_id)

    labels: dict[str, int] = {}
    next_label = 0
    for cell_id in cell_ids:
        if cell_id in labels:
            continue
        queue: deque[str] = deque([cell_id])
        labels[cell_id] = next_label
        while queue:
            current = queue.popleft()
            for neighbor_id in sorted(adjacency[current]):
                if neighbor_id in labels:
                    continue
                labels[neighbor_id] = next_label
                queue.append(neighbor_id)
        next_label += 1
    return pd.Series([labels[cell_id] for cell_id in cell_ids], index=embedding.index, name="cluster", dtype=int)


def _filter_dataset(dataset: OmicsDataset, qc: QcMetrics, config: SingleCellWorkflowConfig) -> tuple[OmicsDataset, tuple[str, ...]]:
    keep_mask = (qc.cell_total_counts >= float(config.min_counts)) & (qc.cell_detected_features >= int(config.min_detected_features))
    dropped = tuple(str(cell_id) for cell_id in qc.cell_total_counts.index[~keep_mask])
    if not dropped:
        return dataset, ()
    matrix = dataset.matrix.loc[keep_mask]
    obs = dataset.obs.loc[matrix.index]
    filtered = OmicsDataset(
        matrix=matrix,
        obs=obs,
        var=dataset.var,
        modality=dataset.modality,
        source=dataset.source,
        normalized=None,
        spatial=dataset.spatial,
        provenance=dataset.provenance + ("filter_qc_observations",),
        warnings=dataset.warnings + (f"filtered_cells:{','.join(dropped)}",),
    )
    return filtered, dropped


def run_single_cell_workflow(dataset: OmicsDataset, config: SingleCellWorkflowConfig | None = None) -> SingleCellWorkflowResult:
    """Run QC, normalization, deterministic reduction, and stable clustering."""

    workflow_config = config or SingleCellWorkflowConfig()
    qc = compute_qc_metrics(dataset)
    filtered_dataset, dropped = _filter_dataset(dataset, qc, workflow_config)
    normalized = normalize_counts(filtered_dataset, target_sum=workflow_config.target_sum, log1p=workflow_config.log1p)
    embedding = compute_svd_embedding(normalized, n_components=workflow_config.n_components)
    neighbors = find_nearest_neighbors(embedding, n_neighbors=workflow_config.n_neighbors)
    clusters = stable_graph_clusters(embedding, neighbors, distance_quantile=workflow_config.cluster_distance_quantile)
    warnings = list(dataset.warnings) + list(normalized.warnings)
    if dropped:
        warnings.append(f"workflow_filtered_cells:{','.join(dropped)}")
    return SingleCellWorkflowResult(
        dataset=dataset,
        normalized=normalized,
        qc=qc,
        embedding=embedding,
        neighbors=neighbors,
        clusters=clusters,
        config=workflow_config,
        provenance=dataset.provenance + ("run_single_cell_workflow",),
        warnings=tuple(dict.fromkeys(warnings)),
    )
