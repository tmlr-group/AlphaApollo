"""Lightweight omics analysis public package boundary."""
from __future__ import annotations

from .differential import compute_differential_expression
from .enrichment import run_gene_set_enrichment, score_pathway_activity
from .integration import integrate_modalities
from .models import (
    DifferentialExpressionResult,
    EnrichmentResult,
    MultiOmicsArtifact,
    OmicsDataset,
    PathwayActivityResult,
    QcMetrics,
    SingleCellWorkflowConfig,
    SingleCellWorkflowResult,
    SpatialMetadata,
)
from .preprocess import (
    compute_qc_metrics,
    compute_svd_embedding,
    find_nearest_neighbors,
    normalize_counts,
    run_single_cell_workflow,
    stable_graph_clusters,
)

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
    "compute_differential_expression",
    "compute_qc_metrics",
    "compute_svd_embedding",
    "find_nearest_neighbors",
    "integrate_modalities",
    "normalize_counts",
    "run_gene_set_enrichment",
    "score_pathway_activity",
    "run_single_cell_workflow",
    "stable_graph_clusters",
]
