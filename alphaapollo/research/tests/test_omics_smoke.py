"""Offline smoke coverage for the full public Phase 3 omics surface."""
from __future__ import annotations

import json

import pandas as pd

from alphaapollo.core.tools.kegg.centrality import KgmlPathwayRegion
from alphaapollo.core.tools.omics import (
    OmicsDataset,
    SpatialMetadata,
    compute_differential_expression,
    integrate_modalities,
    run_gene_set_enrichment,
    run_single_cell_workflow,
    score_pathway_activity,
)


def _single_cell_dataset() -> OmicsDataset:
    matrix = pd.DataFrame(
        {
            "GATA1": [100, 95, 0, 0],
            "KLF1": [90, 100, 0, 0],
            "IRF8": [0, 0, 80, 85],
            "SPI1": [0, 0, 75, 70],
            "ACTB": [20, 20, 20, 20],
        },
        index=["ery_1", "ery_2", "mono_1", "mono_2"],
    )
    obs = pd.DataFrame(
        {
            "lineage": ["erythroid", "erythroid", "myeloid", "myeloid"],
            "sample": ["toy", "toy", "toy", "toy"],
        },
        index=matrix.index,
    )
    return OmicsDataset(matrix=matrix, obs=obs, modality="rna", source="inline_smoke_counts", provenance=("fixture:smoke:rna",))


def test_public_omics_surface_reuses_structured_outputs_end_to_end():
    dataset = _single_cell_dataset()
    workflow = run_single_cell_workflow(dataset)
    deg = compute_differential_expression(workflow.normalized, groupby="lineage")
    enrichment = run_gene_set_enrichment(
        deg,
        {
            "erythroid_markers": ["GATA1", "KLF1"],
            "myeloid_markers": ["IRF8", "SPI1"],
        },
    )
    kgml_region = KgmlPathwayRegion(
        region_id="region:hsa00000:erythroid",
        anchor_node_id="1",
        node_ids=("1", "2"),
        representative_names=("GATA1", "KLF1"),
        relation_types=("PPrel",),
        subtypes=("activation:-->",),
        pathway_ids=("hsa00000",),
        provenance=("node:1:GATA1", "node:2:KLF1", "edge:1->2:PPrel:activation:-->"),
        score_components={"region_size": 2.0, "anchor_composite_score": 1.5},
    )
    activity = score_pathway_activity(deg, kgml_regions=[kgml_region])
    spatial = SpatialMetadata(
        coordinates=pd.DataFrame({"x": [0.0, 1.0, 0.0, 1.0], "y": [0.0, 0.0, 1.0, 1.0]}, index=dataset.matrix.index),
        coordinate_system="toy_grid",
        provenance=("fixture:smoke:spatial",),
    )
    artifact = integrate_modalities({"rna": workflow.normalized}, spatial=spatial)

    workflow_payload = workflow.to_dict()
    deg_payload = deg.to_dict()
    enrichment_payload = enrichment.to_dict()
    activity_payload = activity.to_dict()
    artifact_payload = artifact.to_dict()

    assert workflow_payload["clusters"] == {"ery_1": 0, "ery_2": 0, "mono_1": 1, "mono_2": 1}
    assert deg_payload["table"]["records"][0]["gene"] in {"GATA1", "KLF1"}
    assert enrichment_payload["table"]["records"][0]["term"] == "erythroid_markers"
    assert activity_payload["region_links"]["region:hsa00000:erythroid"]["pathway_ids"] == ["hsa00000"]
    assert activity_payload["table"]["records"][0]["overlap_genes"] == "GATA1;KLF1"
    assert artifact_payload["modalities"]["rna"]["normalized"]["columns"] == ["GATA1", "KLF1", "IRF8", "SPI1", "ACTB"]
    assert artifact_payload["spatial"]["coordinate_system"] == "toy_grid"

    downstream_bundle = {
        "workflow": workflow_payload,
        "deg": deg_payload,
        "enrichment": enrichment_payload,
        "pathway_activity": activity_payload,
        "multimodal": artifact_payload,
    }
    assert downstream_bundle["pathway_activity"]["table"]["records"][0]["source"] == "kgml_region"
    json.dumps(downstream_bundle, default=str)
