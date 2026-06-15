"""Offline tests for KGML hub scoring and centrality ranking."""
from __future__ import annotations

from pathlib import Path

import pytest

from alphaapollo.core.tools.kegg.centrality import (
    KgmlHubScore,
    KgmlPathwayRegion,
    activation_weighted_degree,
    compute_hub_scores,
    identify_pathway_regions,
    rank_hubs,
)
from alphaapollo.core.tools.kegg.graph import build_kgml_digraph
from alphaapollo.core.tools.kegg.kgml import parse_kgml


FIXTURE_PATH = Path("alphaapollo/research/tests/fixtures/kgml/centrality_trace.kgml")


def _load_graph():
    xml_text = FIXTURE_PATH.read_text(encoding="utf-8")
    return build_kgml_digraph(parse_kgml(xml_text))


def test_compute_hub_scores_ranks_the_activation_hub_deterministically():
    graph = _load_graph()

    scores = compute_hub_scores(graph)
    ranked = rank_hubs(scores)

    assert set(scores) == {"1", "2", "3", "4"}
    assert isinstance(ranked[0], KgmlHubScore)
    assert ranked[0].node_id == "2"
    assert ranked[0].entry_id == "2"
    assert ranked[0].kegg_names == ("hsa:1026",)
    assert ranked[0].degree == pytest.approx(1.0)
    assert ranked[0].in_degree == pytest.approx(1 / 3)
    assert ranked[0].out_degree == pytest.approx(2 / 3)
    assert ranked[0].betweenness == pytest.approx(1 / 3)
    assert ranked[0].activation_weighted_score == pytest.approx(1.0)
    assert ranked[0].rank == 1

    assert ranked[1].rank == 2
    assert ranked[-1].activation_weighted_score < 0


def test_activation_weighted_degree_distinguishes_activation_from_inhibition():
    graph = _load_graph()

    weighted = activation_weighted_degree(graph)

    assert weighted == {
        "1": pytest.approx(1.0),
        "2": pytest.approx(1.0),
        "3": pytest.approx(1.0),
        "4": pytest.approx(-1.0),
    }


def test_identify_pathway_regions_returns_a_stable_traceable_module():
    graph = _load_graph()

    regions = identify_pathway_regions(graph, seeds=("2",), min_size=2)

    assert len(regions) == 1
    assert isinstance(regions[0], KgmlPathwayRegion)
    region = regions[0]
    assert region.region_id == "region:path:hsa00030:2"
    assert region.anchor_node_id == "2"
    assert region.node_ids == ("1", "2", "3", "4")
    assert region.representative_names == ("TP53", "CDK2", "E2F1", "RB1")
    assert region.relation_types == ("PPrel",)
    assert region.subtypes == ("activation:activate", "inhibition:inhibit")
    assert region.pathway_ids == ("path:hsa00030",)
    assert region.provenance == (
        "node:1:TP53",
        "node:2:CDK2",
        "node:3:E2F1",
        "node:4:RB1",
        "edge:1->2:PPrel:activation:activate",
        "edge:2->3:PPrel:activation:activate",
        "edge:2->4:PPrel:inhibition:inhibit",
    )
    assert region.score_components["anchor_degree"] == pytest.approx(1.0)
    assert region.score_components["anchor_betweenness"] == pytest.approx(1 / 3)
    assert region.score_components["anchor_activation_weighted_score"] == pytest.approx(1.0)
    assert region.score_components["region_size"] == pytest.approx(4.0)
