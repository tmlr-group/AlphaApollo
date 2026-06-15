"""Offline tests for local enrichment and KGML-linked pathway activity."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from alphaapollo.core.tools.kegg.centrality import KgmlPathwayRegion
from alphaapollo.core.tools.omics import OmicsDataset, compute_differential_expression, run_gene_set_enrichment, score_pathway_activity

FIXTURE = Path(__file__).parent / "fixtures" / "omics" / "deg_groups.csv"
GENE_SETS = Path(__file__).parent / "fixtures" / "omics" / "gene_sets.json"


def _deg_result():
    frame = pd.read_csv(FIXTURE, index_col=0)
    obs = frame[["lineage"]].copy()
    dataset = OmicsDataset(matrix=frame.drop(columns=["lineage"]), obs=obs, source="deg_groups.csv", provenance=("fixture:omics/deg_groups.csv",))
    return compute_differential_expression(dataset, groupby="lineage")


def _gene_sets():
    return json.loads(GENE_SETS.read_text())


def test_local_gene_set_enrichment_ranks_planted_terms_first():
    deg = _deg_result()

    result = run_gene_set_enrichment(deg, _gene_sets())

    erythroid = result.table[result.table["group"] == "erythroid"].reset_index(drop=True)
    myeloid = result.table[result.table["group"] == "myeloid"].reset_index(drop=True)
    assert erythroid.loc[0, "term"] == "erythroid_markers"
    assert erythroid.loc[0, "overlap_genes"] == "GATA1;KLF1"
    assert myeloid.loc[0, "term"] == "myeloid_markers"
    assert myeloid.loc[0, "overlap_genes"] == "IRF8;SPI1"
    assert result.table["adjusted_p_value"].between(0, 1).all()
    payload = result.to_dict()
    assert payload["gene_sets"]["erythroid_markers"] == ["GATA1", "KLF1"]
    json.dumps(payload, default=str)


def test_pathway_activity_scores_kgml_region_with_overlap_and_provenance():
    deg = _deg_result()
    region = KgmlPathwayRegion(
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

    result = score_pathway_activity(deg, kgml_regions=[region], gene_sets={"erythroid_markers": ["GATA1", "KLF1"]})

    erythroid_regions = result.table[(result.table["group"] == "erythroid") & (result.table["source"] == "kgml_region")].reset_index(drop=True)
    assert erythroid_regions.loc[0, "region_id"] == "region:hsa00000:erythroid"
    assert erythroid_regions.loc[0, "overlap_count"] == 2
    assert erythroid_regions.loc[0, "overlap_genes"] == "GATA1;KLF1"
    assert erythroid_regions.loc[0, "activity_score"] > 0
    assert "node:1:GATA1" in erythroid_regions.loc[0, "provenance"]
    payload = result.to_dict()
    assert payload["region_links"]["region:hsa00000:erythroid"]["pathway_ids"] == ["hsa00000"]
    assert payload["table"]["columns"][0] == "region_id"
    json.dumps(payload, default=str)
