"""Offline tests for public multimodal and spatial omics integration."""
from __future__ import annotations

import json

import pandas as pd

from alphaapollo.core.tools.omics import OmicsDataset, SpatialMetadata, integrate_modalities


def _rna_dataset() -> OmicsDataset:
    matrix = pd.DataFrame(
        {
            "GATA1": [12, 14, 1],
            "KLF1": [10, 11, 0],
        },
        index=["cell_1", "cell_2", "cell_3"],
    )
    obs = pd.DataFrame(
        {
            "lineage": ["erythroid", "erythroid", "myeloid"],
            "batch": ["slide_a", "slide_a", "slide_a"],
        },
        index=matrix.index,
    )
    return OmicsDataset(matrix=matrix, obs=obs, modality="rna", source="rna_counts", provenance=("fixture:rna",))


def _protein_dataset() -> OmicsDataset:
    matrix = pd.DataFrame(
        {
            "CD71": [8, 9, 2],
            "CD14": [0, 1, 13],
        },
        index=["cell_1", "cell_2", "cell_3"],
    )
    obs = pd.DataFrame(
        {
            "lineage": ["erythroid", "erythroid", "myeloid"],
            "assay_batch": ["cite_a", "cite_a", "cite_a"],
        },
        index=matrix.index,
    )
    return OmicsDataset(matrix=matrix, obs=obs, modality="protein", source="protein_counts", provenance=("fixture:protein",))


def test_integrate_modalities_preserves_alignment_provenance_and_spatial_context():
    spatial = SpatialMetadata(
        coordinates=pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [5.0, 6.0, 7.0]}, index=["cell_1", "cell_2", "cell_3"]),
        coordinate_system="slide_pixels",
        spot_diameter=55.0,
        image_uri="file://toy-slide.png",
        provenance=("fixture:spatial",),
    )

    artifact = integrate_modalities({"rna": _rna_dataset(), "protein": _protein_dataset()}, spatial=spatial)

    assert list(artifact.modalities) == ["protein", "rna"]
    assert list(artifact.shared_obs.index) == ["cell_1", "cell_2", "cell_3"]
    assert artifact.shared_obs["lineage"].tolist() == ["erythroid", "erythroid", "myeloid"]
    assert artifact.shared_obs["assay_batch"].tolist() == ["cite_a", "cite_a", "cite_a"]
    assert artifact.spatial is not None
    assert list(artifact.spatial.coordinates.index) == ["cell_1", "cell_2", "cell_3"]
    assert "fixture:rna" in artifact.provenance
    assert "fixture:protein" in artifact.provenance
    assert "fixture:spatial" in artifact.provenance
    assert artifact.parameters["modality_names"] == ("protein", "rna")


def test_multimodal_artifact_to_dict_is_json_safe_and_reusable_by_downstream_agents():
    artifact = integrate_modalities({"rna": _rna_dataset(), "protein": _protein_dataset()})

    payload = artifact.to_dict()

    assert set(payload) == {"modalities", "shared_obs", "spatial", "embeddings", "parameters", "provenance", "warnings"}
    assert payload["parameters"]["method"] == "shared_observation_intersection"
    assert payload["parameters"]["shared_observation_count"] == 3
    assert payload["modalities"]["rna"]["matrix"]["columns"] == ["GATA1", "KLF1"]
    assert payload["modalities"]["protein"]["matrix"]["records"][2]["CD14"] == 13
    assert payload["shared_obs"]["index"] == ["cell_1", "cell_2", "cell_3"]
    assert payload["shared_obs"]["records"][0]["lineage"] == "erythroid"
    json.dumps(payload, default=str)
