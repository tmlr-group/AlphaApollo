"""Offline smoke coverage for the Phase 2 KGML graph-analysis surface."""
from __future__ import annotations

from pathlib import Path

from alphaapollo.core.tools.kegg import (
    KgmlPathwayRegion,
    build_kgml_digraph,
    identify_pathway_regions,
    parse_kgml,
    trace_topology_question,
)


FIXTURE_PATH = Path("alphaapollo/research/tests/fixtures/kgml/centrality_trace.kgml")


def test_phase2_graph_analysis_smoke_returns_traceable_topology_output():
    xml_text = FIXTURE_PATH.read_text(encoding="utf-8")
    graph = build_kgml_digraph(parse_kgml(xml_text))

    regions = identify_pathway_regions(graph, seeds=("2",), min_size=2)
    trace = trace_topology_question(graph, "Which nodes explain the CDK2-centered region?", seeds=("2",))

    assert len(regions) == 1
    assert isinstance(regions[0], KgmlPathwayRegion)
    assert regions[0].region_id == "region:path:hsa00030:2"
    assert trace.question == "Which nodes explain the CDK2-centered region?"
    assert trace.matched_node_ids == ("2",)
    assert trace.regions[0].region_id == regions[0].region_id
    assert trace.answer.startswith("CDK2-centered topology trace")
    assert trace.nodes[0].node_id == "2"
    assert trace.edges[0].source_node_id == "1"
    assert trace.edges[0].target_node_id == "2"
    assert trace.edges[0].relation_type == "PPrel"
    assert trace.edges[0].subtypes == ("activation:activate",)
