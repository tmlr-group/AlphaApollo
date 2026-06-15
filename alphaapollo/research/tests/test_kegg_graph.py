"""Offline tests for KGML graph construction and merge semantics."""
from __future__ import annotations

import networkx as nx
from pathlib import Path

from alphaapollo.core.tools.kegg.graph import build_kgml_digraph, merge_kgml_graphs
from alphaapollo.core.tools.kegg.kgml import parse_kgml


def test_build_kgml_digraph_preserves_entry_and_relation_metadata():
    xml_text = Path("alphaapollo/research/tests/fixtures/kgml/simple_activation.kgml").read_text(encoding="utf-8")
    pathway = parse_kgml(xml_text)

    graph = build_kgml_digraph(pathway)

    assert isinstance(graph, nx.DiGraph)
    assert set(graph.nodes) == {"1", "2"}
    assert graph.nodes["1"]["entry_id"] == "1"
    assert graph.nodes["1"]["kegg_names"] == ("hsa:7157",)
    assert graph.nodes["1"]["entry_type"] == "gene"
    assert graph.nodes["1"]["pathways"] == ("path:hsa04110",)
    assert graph.edges["1", "2"]["source_entry_id"] == "1"
    assert graph.edges["1", "2"]["target_entry_id"] == "2"
    assert graph.edges["1", "2"]["relation_type"] == "PPrel"
    assert graph.edges["1", "2"]["subtype_name"] == "activation"
    assert graph.edges["1", "2"]["subtype_value"] == "activate"
    assert graph.edges["1", "2"]["pathways"] == ("path:hsa04110",)


def test_build_kgml_digraph_explicitly_handles_group_members_and_duplicate_ids():
    xml_text = Path("alphaapollo/research/tests/fixtures/kgml/group_duplicate.kgml").read_text(encoding="utf-8")
    pathway = parse_kgml(xml_text)

    collapsed = build_kgml_digraph(pathway, expand_groups=False)
    expanded = build_kgml_digraph(pathway, expand_groups=True)

    assert collapsed.nodes["10"]["entry_id"] == "10"
    assert tuple(component.id for component in collapsed.nodes["10"]["components"]) == ("11", "12")
    assert collapsed.nodes["11"]["entry_id"] == "11"
    assert collapsed.nodes["12"]["entry_id"] == "12"
    assert collapsed.nodes["11"]["kegg_names"] == collapsed.nodes["12"]["kegg_names"] == ("hsa:1000", "TP53")
    assert collapsed.nodes["11"]["is_group_member"] is False
    assert collapsed.nodes["12"]["is_group_member"] is False
    assert not collapsed.has_edge("10", "11")
    assert not collapsed.has_edge("10", "12")

    assert expanded.nodes["11"]["is_group_member"] is True
    assert expanded.nodes["12"]["is_group_member"] is True
    assert expanded.nodes["11"]["group_ids"] == ("10",)
    assert expanded.nodes["12"]["group_ids"] == ("10",)
    assert expanded.has_edge("10", "11")
    assert expanded.has_edge("10", "12")
    assert expanded.edges["10", "11"]["relation_type"] == "group_membership"
    assert expanded.edges["10", "12"]["relation_type"] == "group_membership"


def test_merge_kgml_graphs_deduplicates_equivalent_edges_and_keeps_provenance():
    fixtures = (
        Path("alphaapollo/research/tests/fixtures/kgml/merge_overlap_a.kgml"),
        Path("alphaapollo/research/tests/fixtures/kgml/merge_overlap_b.kgml"),
    )
    graphs = [build_kgml_digraph(parse_kgml(path.read_text(encoding="utf-8"))) for path in fixtures]

    merged = merge_kgml_graphs(graphs)

    assert merged.number_of_edges() == 3
    assert merged.nodes["1"]["entry_id"] == "1"
    assert merged.nodes["1"]["pathways"] == ("path:hsa00010", "path:hsa00011")
    assert merged.has_edge("1", "2")
    assert merged.edges["1", "2"]["source_entry_id"] == "1"
    assert merged.edges["1", "2"]["target_entry_id"] == "2"
    assert merged.edges["1", "2"]["relation_type"] == "PPrel"
    assert merged.edges["1", "2"]["subtype_name"] == "activation"
    assert merged.edges["1", "2"]["subtype_value"] == "activate"
    assert merged.edges["1", "2"]["pathways"] == ("path:hsa00010", "path:hsa00011")
