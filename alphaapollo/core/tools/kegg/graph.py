"""Directed KGML graph construction helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import networkx as nx

from .centrality import trace_topology_question
from .kgml import KgmlEntry, KgmlPathway, KgmlRelation, KgmlSubtype

__all__ = [
    "KgmlGraphBuildResult",
    "build_kgml_digraph",
    "expand_group_nodes",
    "merge_kgml_graphs",
    "node_identity",
    "edge_identity",
    "trace_topology_question",
]


@dataclass(frozen=True)
class KgmlGraphBuildResult:
    """Summary of a KGML graph construction pass."""

    pathway_name: str
    graph: nx.DiGraph
    node_count: int
    edge_count: int


def _split_kegg_names(raw_name: str) -> tuple[str, ...]:
    return tuple(part for part in raw_name.split() if part)


def _unique_extend(values: Sequence[Any], extra: Sequence[Any]) -> tuple[Any, ...]:
    ordered: list[Any] = []
    for value in (*values, *extra):
        if value and value not in ordered:
            ordered.append(value)
    return tuple(ordered)


def _first_subtype(relation: KgmlRelation) -> KgmlSubtype:
    return relation.subtypes[0] if relation.subtypes else KgmlSubtype(name="", value="")


def node_identity(entry: KgmlEntry | Mapping[str, Any]) -> str:
    """Return the stable node identity grounded in the KGML entry ID."""

    if isinstance(entry, Mapping):
        entry_id = entry.get("entry_id") or entry.get("id") or ""
        return str(entry_id)
    return entry.id


def edge_identity(
    source: str,
    target: str,
    relation_type: str,
    subtype_name: str,
    subtype_value: str,
) -> tuple[str, str, str, str, str]:
    """Return the deterministic identity used for graph merge dedupe."""

    return (
        str(source),
        str(target),
        str(relation_type or ""),
        str(subtype_name or ""),
        str(subtype_value or ""),
    )


def _entry_payload(pathway: KgmlPathway, entry: KgmlEntry) -> dict[str, Any]:
    return {
        "entry_id": entry.id,
        "kegg_names": _split_kegg_names(entry.name),
        "kegg_name": entry.name,
        "entry_type": entry.type,
        "pathways": (pathway.name,) if pathway.name else (),
        "is_group": entry.type == "group",
        "is_group_member": False,
        "group_ids": (),
        "link": entry.link,
        "reaction": entry.reaction,
        "graphics": entry.graphics,
        "components": entry.components,
        "attributes": dict(entry.attributes),
    }


def _relation_payload(pathway: KgmlPathway, relation: KgmlRelation) -> dict[str, Any]:
    subtype = _first_subtype(relation)
    return {
        "source_entry_id": relation.entry1,
        "target_entry_id": relation.entry2,
        "relation_type": relation.type,
        "subtype_name": subtype.name,
        "subtype_value": subtype.value,
        "subtypes": relation.subtypes,
        "pathways": (pathway.name,) if pathway.name else (),
        "relations": (relation,),
    }


def build_kgml_digraph(
    pathway: KgmlPathway,
    *,
    expand_groups: bool = True,
    preserve_duplicates: bool = True,
) -> nx.DiGraph:
    """Build a directed KGML graph with explicit entry and relation metadata."""

    graph = nx.DiGraph()
    graph.graph["pathway"] = pathway.name
    graph.graph["pathway_title"] = pathway.title
    graph.graph["expand_groups"] = expand_groups
    graph.graph["preserve_duplicates"] = preserve_duplicates

    for entry in pathway.entries:
        graph.add_node(node_identity(entry), **_entry_payload(pathway, entry))

    if expand_groups:
        for group_entry in (entry for entry in pathway.entries if entry.type == "group"):
            for component in group_entry.components:
                member_id = component.id
                if member_id not in graph:
                    continue
                member_data = graph.nodes[member_id]
                member_data["is_group_member"] = True
                member_data["group_ids"] = _unique_extend(member_data["group_ids"], (group_entry.id,))
                if graph.has_edge(group_entry.id, member_id):
                    edge_data = graph.edges[group_entry.id, member_id]
                    edge_data["pathways"] = _unique_extend(edge_data["pathways"], (pathway.name,))
                else:
                    graph.add_edge(
                        group_entry.id,
                        member_id,
                        source_entry_id=group_entry.id,
                        target_entry_id=member_id,
                        relation_type="group_membership",
                        subtype_name="component",
                        subtype_value=member_id,
                        subtypes=(KgmlSubtype(name="component", value=member_id),),
                        pathways=(pathway.name,) if pathway.name else (),
                        relations=(),
                    )

    for relation in pathway.relations:
        source = node_identity({"entry_id": relation.entry1})
        target = node_identity({"entry_id": relation.entry2})
        if source not in graph or target not in graph:
            continue
        if graph.has_edge(source, target):
            edge_data = graph.edges[source, target]
            edge_data["relations"] = _unique_extend(edge_data["relations"], (relation,))
            edge_data["subtypes"] = _unique_extend(edge_data["subtypes"], relation.subtypes)
            edge_data["pathways"] = _unique_extend(edge_data["pathways"], (pathway.name,))
        else:
            graph.add_edge(source, target, **_relation_payload(pathway, relation))

    return graph


def expand_group_nodes(pathway: KgmlPathway) -> KgmlPathway:
    """Annotate a KGML pathway with explicit group membership metadata."""

    group_memberships = tuple(
        (entry.id, component.id)
        for entry in pathway.entries
        if entry.type == "group"
        for component in entry.components
    )
    attributes = dict(pathway.attributes)
    if group_memberships:
        attributes["group_memberships"] = group_memberships
    return KgmlPathway(
        name=pathway.name,
        org=pathway.org,
        number=pathway.number,
        title=pathway.title,
        image=pathway.image,
        link=pathway.link,
        raw_xml=pathway.raw_xml,
        entries=pathway.entries,
        relations=pathway.relations,
        reactions=pathway.reactions,
        attributes=attributes,
    )


def merge_kgml_graphs(graphs: Sequence[nx.DiGraph]) -> nx.DiGraph:
    """Merge KGML graphs while deduplicating equivalent directed edges."""

    merged = nx.DiGraph()
    merged.graph["pathways"] = ()

    for source_graph in graphs:
        source_pathway = str(source_graph.graph.get("pathway", ""))
        if source_pathway:
            merged.graph["pathways"] = _unique_extend(merged.graph["pathways"], (source_pathway,))

        for node_id, node_data in source_graph.nodes(data=True):
            if node_id not in merged:
                merged.add_node(node_id, **{key: value for key, value in node_data.items()})
                continue

            target_data = merged.nodes[node_id]
            target_data["pathways"] = _unique_extend(target_data.get("pathways", ()), node_data.get("pathways", ()))
            target_data["kegg_names"] = _unique_extend(target_data.get("kegg_names", ()), node_data.get("kegg_names", ()))
            target_data["group_ids"] = _unique_extend(target_data.get("group_ids", ()), node_data.get("group_ids", ()))
            target_data["components"] = _unique_extend(target_data.get("components", ()), node_data.get("components", ()))
            target_data["is_group_member"] = bool(target_data.get("is_group_member")) or bool(node_data.get("is_group_member"))
            target_data["is_group"] = bool(target_data.get("is_group")) or bool(node_data.get("is_group"))
            if not target_data.get("kegg_name") and node_data.get("kegg_name"):
                target_data["kegg_name"] = node_data["kegg_name"]
            if not target_data.get("entry_type") and node_data.get("entry_type"):
                target_data["entry_type"] = node_data["entry_type"]
            if not target_data.get("link") and node_data.get("link"):
                target_data["link"] = node_data["link"]
            if not target_data.get("reaction") and node_data.get("reaction"):
                target_data["reaction"] = node_data["reaction"]
            if not target_data.get("graphics") and node_data.get("graphics"):
                target_data["graphics"] = node_data["graphics"]
            target_attributes = dict(target_data.get("attributes", {}))
            target_attributes.update(node_data.get("attributes", {}))
            target_data["attributes"] = target_attributes

        for source, target, edge_data in source_graph.edges(data=True):
            identity = edge_identity(
                source,
                target,
                edge_data.get("relation_type", ""),
                edge_data.get("subtype_name", ""),
                edge_data.get("subtype_value", ""),
            )
            if merged.has_edge(source, target):
                target_edge = merged.edges[source, target]
                target_edge["pathways"] = _unique_extend(target_edge.get("pathways", ()), edge_data.get("pathways", ()))
                target_edge["relations"] = _unique_extend(target_edge.get("relations", ()), edge_data.get("relations", ()))
                target_edge["subtypes"] = _unique_extend(target_edge.get("subtypes", ()), edge_data.get("subtypes", ()))
                target_edge["source_entry_id"] = target_edge.get("source_entry_id", source)
                target_edge["target_entry_id"] = target_edge.get("target_entry_id", target)
                target_edge.setdefault("_edge_identities", tuple())
                target_edge["_edge_identities"] = _unique_extend(target_edge["_edge_identities"], (identity,))
                continue

            merged.add_edge(source, target, **{key: value for key, value in edge_data.items()})
            merged.edges[source, target]["_edge_identities"] = (identity,)

    return merged
