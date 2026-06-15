"""KGML hub scoring and centrality helpers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import networkx as nx

__all__ = [
    "KgmlCentralityResult",
    "KgmlHubScore",
    "KgmlPathwayRegion",
    "KgmlTopologyEdgeTrace",
    "KgmlTopologyNodeTrace",
    "KgmlTopologyTrace",
    "activation_weighted_degree",
    "compute_hub_scores",
    "identify_pathway_regions",
    "rank_hubs",
    "trace_topology_question",
]


_POSITIVE_TOKENS = {
    "activation",
    "activate",
    "activates",
    "induction",
    "stimulate",
    "stimulation",
    "upregulation",
    "phosphorylation",
}

_NEGATIVE_TOKENS = {
    "inhibition",
    "inhibit",
    "inhibits",
    "repression",
    "repress",
    "suppression",
    "suppress",
    "negative",
    "dephosphorylation",
}


@dataclass(frozen=True)
class KgmlHubScore:
    """Structured hub score for a KGML graph node."""

    node_id: str
    entry_id: str
    kegg_names: tuple[str, ...]
    degree: float
    in_degree: float
    out_degree: float
    betweenness: float
    activation_weighted_score: float
    composite_score: float
    rank: int = 0
    pathway_ids: tuple[str, ...] = ()
    entry_type: str = ""


@dataclass(frozen=True)
class KgmlCentralityResult:
    """Summary of a KGML centrality pass."""

    pathway_ids: tuple[str, ...]
    scores: Mapping[str, KgmlHubScore] = field(default_factory=dict)
    ranked: tuple[KgmlHubScore, ...] = ()


@dataclass(frozen=True)
class KgmlPathwayRegion:
    """Deterministic KGML module/region rooted in a seed node."""

    region_id: str
    anchor_node_id: str
    node_ids: tuple[str, ...]
    representative_names: tuple[str, ...]
    relation_types: tuple[str, ...]
    subtypes: tuple[str, ...]
    pathway_ids: tuple[str, ...]
    provenance: tuple[str, ...]
    score_components: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class KgmlTopologyNodeTrace:
    """Node-level evidence used to justify a topology-aware answer."""

    node_id: str
    entry_id: str
    kegg_names: tuple[str, ...]
    pathway_ids: tuple[str, ...]
    provenance: tuple[str, ...]
    score_components: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class KgmlTopologyEdgeTrace:
    """Edge-level evidence used to justify a topology-aware answer."""

    source_node_id: str
    target_node_id: str
    relation_type: str
    subtypes: tuple[str, ...]
    pathway_ids: tuple[str, ...]
    provenance: tuple[str, ...]


@dataclass(frozen=True)
class KgmlTopologyTrace:
    """Structured trace for a topology-aware KGML question."""

    question: str
    matched_node_ids: tuple[str, ...]
    nodes: tuple[KgmlTopologyNodeTrace, ...]
    edges: tuple[KgmlTopologyEdgeTrace, ...]
    regions: tuple[KgmlPathwayRegion, ...]
    hub_scores: tuple[KgmlHubScore, ...]
    answer: str
    provenance: tuple[str, ...]


def _node_pathways(node_data: Mapping[str, object]) -> tuple[str, ...]:
    pathways = node_data.get("pathways", ())
    if isinstance(pathways, Sequence) and not isinstance(pathways, (str, bytes)):
        return tuple(str(pathway) for pathway in pathways if pathway)
    if pathways:
        return (str(pathways),)
    return ()


def _node_label(node_data: Mapping[str, object]) -> str:
    graphics = node_data.get("graphics", ())
    if isinstance(graphics, Sequence) and not isinstance(graphics, (str, bytes)):
        for graphic in graphics:
            if isinstance(graphic, Mapping):
                name = str(graphic.get("name", "")).strip()
                if name:
                    return name
    kegg_names = node_data.get("kegg_names", ())
    if isinstance(kegg_names, Sequence) and not isinstance(kegg_names, (str, bytes)):
        for name in kegg_names:
            text = str(name).strip()
            if text:
                return text.split(":")[-1]
    entry_id = str(node_data.get("entry_id", "")).strip()
    return entry_id or str(node_data.get("node_id", "")).strip()


def _node_provenance(node_id: str, node_data: Mapping[str, object]) -> str:
    return f"node:{node_id}:{_node_label(node_data)}"


def _edge_subtype_pairs(edge_data: Mapping[str, object]) -> tuple[str, ...]:
    pairs: list[str] = []
    subtypes = edge_data.get("subtypes", ())
    if isinstance(subtypes, Sequence) and not isinstance(subtypes, (str, bytes)):
        for subtype in subtypes:
            name = str(getattr(subtype, "name", "")).strip()
            value = str(getattr(subtype, "value", "")).strip()
            if name or value:
                pairs.append(f"{name}:{value}")
    subtype_name = str(edge_data.get("subtype_name", "")).strip()
    subtype_value = str(edge_data.get("subtype_value", "")).strip()
    if not pairs and (subtype_name or subtype_value):
        pairs.append(f"{subtype_name}:{subtype_value}")
    return tuple(sorted(pair for pair in pairs if pair != ":"))


def _edge_provenance(source: str, target: str, edge_data: Mapping[str, object]) -> str:
    relation_type = str(edge_data.get("relation_type", "")).strip()
    subtypes = _edge_subtype_pairs(edge_data)
    if subtypes:
        subtype_repr = "|".join(subtypes)
    else:
        subtype_repr = ":"
    return f"edge:{source}->{target}:{relation_type}:{subtype_repr}"


def _edge_sign(edge_data: Mapping[str, object]) -> float:
    relation_type = str(edge_data.get("relation_type", "")).lower()
    if relation_type == "group_membership":
        return 0.0

    subtype_names: list[str] = []
    subtypes = edge_data.get("subtypes", ())
    if isinstance(subtypes, Sequence) and not isinstance(subtypes, (str, bytes)):
        for subtype in subtypes:
            name = getattr(subtype, "name", "")
            value = getattr(subtype, "value", "")
            subtype_names.extend([str(name).lower(), str(value).lower()])
    else:
        subtype_names.extend([relation_type])

    if any(token in candidate for candidate in subtype_names for token in _NEGATIVE_TOKENS):
        return -1.0
    if any(token in candidate for candidate in subtype_names for token in _POSITIVE_TOKENS):
        return 1.0
    return 0.0


def activation_weighted_degree(graph: nx.DiGraph) -> dict[str, float]:
    """Compute signed incident edge participation for each node."""

    scores = {node_id: 0.0 for node_id in graph.nodes}
    for source, target, edge_data in graph.edges(data=True):
        sign = _edge_sign(edge_data)
        if sign == 0.0:
            continue
        if source in scores:
            scores[source] += sign
        if target in scores:
            scores[target] += sign
    return scores


def _graph_pathway_ids(graph: nx.DiGraph) -> tuple[str, ...]:
    pathway_ids = []
    graph_pathways = graph.graph.get("pathways", ())
    if isinstance(graph_pathways, Sequence) and not isinstance(graph_pathways, (str, bytes)):
        pathway_ids.extend(str(pathway) for pathway in graph_pathways if pathway)
    elif graph_pathways:
        pathway_ids.append(str(graph_pathways))

    if not pathway_ids:
        graph_pathway = graph.graph.get("pathway", "")
        if graph_pathway:
            pathway_ids.append(str(graph_pathway))

    for _, node_data in graph.nodes(data=True):
        for pathway_id in _node_pathways(node_data):
            if pathway_id and pathway_id not in pathway_ids:
                pathway_ids.append(pathway_id)

    return tuple(pathway_ids)


def _sorted_region_node_ids(graph: nx.DiGraph, node_ids: Sequence[str]) -> tuple[str, ...]:
    def _sort_key(node_id: str) -> tuple[int, str]:
        try:
            return (0, f"{int(node_id):08d}")
        except ValueError:
            return (1, str(node_id))

    return tuple(sorted({str(node_id) for node_id in node_ids}, key=_sort_key))


def _region_provenance(graph: nx.DiGraph, node_ids: Sequence[str]) -> tuple[str, ...]:
    provenance: list[str] = []
    sorted_node_ids = _sorted_region_node_ids(graph, node_ids)
    for node_id in sorted_node_ids:
        node_data = graph.nodes[node_id]
        provenance.append(_node_provenance(node_id, node_data))

    region_nodes = set(sorted_node_ids)
    edge_provenance = [
        _edge_provenance(source, target, edge_data)
        for source, target, edge_data in graph.edges(data=True)
        if source in region_nodes and target in region_nodes
    ]
    provenance.extend(sorted(edge_provenance))
    return tuple(provenance)


def _region_score_components(graph: nx.DiGraph, seed_node_id: str, region_size: int) -> dict[str, float]:
    scores = compute_hub_scores(graph)
    seed_score = scores.get(seed_node_id)
    if seed_score is None:
        return {
            "anchor_degree": 0.0,
            "anchor_betweenness": 0.0,
            "anchor_activation_weighted_score": 0.0,
            "anchor_composite_score": 0.0,
            "region_size": float(region_size),
        }
    return {
        "anchor_degree": seed_score.degree,
        "anchor_betweenness": seed_score.betweenness,
        "anchor_activation_weighted_score": seed_score.activation_weighted_score,
        "anchor_composite_score": seed_score.composite_score,
        "region_size": float(region_size),
    }


def _normalized_degree(graph: nx.DiGraph) -> dict[str, float]:
    node_count = graph.number_of_nodes()
    if node_count <= 1:
        return {node_id: 0.0 for node_id in graph.nodes}
    denominator = float(node_count - 1)
    return {node_id: graph.degree(node_id) / denominator for node_id in graph.nodes}


def _normalized_in_degree(graph: nx.DiGraph) -> dict[str, float]:
    node_count = graph.number_of_nodes()
    if node_count <= 1:
        return {node_id: 0.0 for node_id in graph.nodes}
    denominator = float(node_count - 1)
    return {node_id: graph.in_degree(node_id) / denominator for node_id in graph.nodes}


def _normalized_out_degree(graph: nx.DiGraph) -> dict[str, float]:
    node_count = graph.number_of_nodes()
    if node_count <= 1:
        return {node_id: 0.0 for node_id in graph.nodes}
    denominator = float(node_count - 1)
    return {node_id: graph.out_degree(node_id) / denominator for node_id in graph.nodes}


def compute_hub_scores(graph: nx.DiGraph) -> dict[str, KgmlHubScore]:
    """Compute centrality-backed hub scores for a merged KGML graph."""

    if graph.number_of_nodes() == 0:
        return {}

    degree = _normalized_degree(graph)
    in_degree = _normalized_in_degree(graph)
    out_degree = _normalized_out_degree(graph)
    betweenness = nx.betweenness_centrality(graph, normalized=True) if graph.number_of_nodes() > 1 else {}
    activation = activation_weighted_degree(graph)
    max_abs_activation = max((abs(value) for value in activation.values()), default=0.0) or 1.0

    scores: dict[str, KgmlHubScore] = {}
    for node_id, node_data in graph.nodes(data=True):
        normalized_activation = activation.get(node_id, 0.0) / max_abs_activation
        composite_score = (
            degree.get(node_id, 0.0)
            + betweenness.get(node_id, 0.0)
            + in_degree.get(node_id, 0.0) * 0.5
            + out_degree.get(node_id, 0.0) * 0.5
            + normalized_activation
        )
        scores[node_id] = KgmlHubScore(
            node_id=str(node_id),
            entry_id=str(node_data.get("entry_id", node_id)),
            kegg_names=tuple(str(name) for name in node_data.get("kegg_names", ()) if name),
            degree=degree.get(node_id, 0.0),
            in_degree=in_degree.get(node_id, 0.0),
            out_degree=out_degree.get(node_id, 0.0),
            betweenness=betweenness.get(node_id, 0.0),
            activation_weighted_score=activation.get(node_id, 0.0),
            composite_score=composite_score,
            pathway_ids=_node_pathways(node_data),
            entry_type=str(node_data.get("entry_type", "")),
        )

    ranked = rank_hubs(scores)
    return {score.node_id: score for score in ranked}


def rank_hubs(scores: Mapping[str, KgmlHubScore], *, top_n: int | None = None) -> list[KgmlHubScore]:
    """Return hub scores ordered from strongest to weakest."""

    ranked = sorted(
        scores.values(),
        key=lambda score: (
            -score.composite_score,
            -score.degree,
            -score.betweenness,
            -score.activation_weighted_score,
            score.node_id,
        ),
    )
    ranked_with_ranks = [
        KgmlHubScore(
            node_id=score.node_id,
            entry_id=score.entry_id,
            kegg_names=score.kegg_names,
            degree=score.degree,
            in_degree=score.in_degree,
            out_degree=score.out_degree,
            betweenness=score.betweenness,
            activation_weighted_score=score.activation_weighted_score,
            composite_score=score.composite_score,
            rank=index,
            pathway_ids=score.pathway_ids,
            entry_type=score.entry_type,
        )
        for index, score in enumerate(ranked, start=1)
    ]
    if top_n is not None:
        return ranked_with_ranks[:top_n]
    return ranked_with_ranks


def _collect_seed_ids(graph: nx.DiGraph, seeds: Sequence[str] | None) -> tuple[str, ...]:
    if seeds:
        return tuple(dict.fromkeys(str(seed) for seed in seeds if str(seed)))

    group_nodes = [node_id for node_id, node_data in graph.nodes(data=True) if str(node_data.get("entry_type", "")) == "group"]
    if group_nodes:
        return tuple(sorted(group_nodes))

    ranked = rank_hubs(compute_hub_scores(graph), top_n=1)
    return tuple(score.node_id for score in ranked)


def identify_pathway_regions(
    graph: nx.DiGraph,
    seeds: Sequence[str] | None = None,
    min_size: int = 2,
) -> list[KgmlPathwayRegion]:
    """Return stable, traceable pathway regions for the supplied graph."""

    seed_ids = _collect_seed_ids(graph, seeds)
    if not seed_ids:
        return []

    undirected = graph.to_undirected(as_view=True)
    regions: list[KgmlPathwayRegion] = []
    seen_region_ids: set[str] = set()
    pathway_ids = _graph_pathway_ids(graph)

    for seed_node_id in seed_ids:
        if seed_node_id not in graph:
            continue

        if seed_node_id in undirected:
            region_node_ids = set(nx.ego_graph(undirected, seed_node_id, radius=1).nodes)
        else:
            region_node_ids = {seed_node_id}

        if len(region_node_ids) < min_size:
            weak_component = next((component for component in nx.weakly_connected_components(graph) if seed_node_id in component), {seed_node_id})
            region_node_ids = set(str(node_id) for node_id in weak_component)

        sorted_node_ids = _sorted_region_node_ids(graph, tuple(region_node_ids))
        region_id = f"region:{pathway_ids[0] if pathway_ids else 'graph'}:{seed_node_id}"
        if region_id in seen_region_ids:
            continue

        representative_names = tuple(_node_label(graph.nodes[node_id]) for node_id in sorted_node_ids)
        relation_types = tuple(
            sorted(
                {
                    str(edge_data.get("relation_type", ""))
                    for source, target, edge_data in graph.edges(data=True)
                    if source in region_node_ids and target in region_node_ids and str(edge_data.get("relation_type", ""))
                }
            )
        )
        subtypes = tuple(
            sorted(
                {
                    subtype
                    for source, target, edge_data in graph.edges(data=True)
                    if source in region_node_ids and target in region_node_ids
                    for subtype in _edge_subtype_pairs(edge_data)
                    if subtype
                }
            )
        )
        provenance = _region_provenance(graph, sorted_node_ids)
        region = KgmlPathwayRegion(
            region_id=region_id,
            anchor_node_id=seed_node_id,
            node_ids=sorted_node_ids,
            representative_names=representative_names,
            relation_types=relation_types,
            subtypes=subtypes,
            pathway_ids=pathway_ids,
            provenance=provenance,
            score_components=_region_score_components(graph, seed_node_id, len(sorted_node_ids)),
        )
        regions.append(region)
        seen_region_ids.add(region_id)

    return regions


def trace_topology_question(
    graph: nx.DiGraph,
    question: str,
    *,
    seeds: Sequence[str] | None = None,
    min_size: int = 2,
) -> KgmlTopologyTrace:
    """Return a structured evidence trace for a topology-aware KGML question."""

    seed_ids = _collect_seed_ids(graph, seeds)
    regions = identify_pathway_regions(graph, seeds=seed_ids, min_size=min_size)
    matched_nodes = tuple(seed_ids)
    if not regions and graph.number_of_nodes() > 0:
        regions = identify_pathway_regions(graph, seeds=None, min_size=min_size)

    primary_region = regions[0] if regions else None
    primary_nodes = list(primary_region.node_ids) if primary_region else []
    ordered_node_ids = list(dict.fromkeys([*matched_nodes, *primary_nodes]))
    if not ordered_node_ids and graph.number_of_nodes() > 0:
        ordered_node_ids = [next(iter(graph.nodes))]

    score_map = compute_hub_scores(graph)

    node_traces = tuple(
        KgmlTopologyNodeTrace(
            node_id=node_id,
            entry_id=str(graph.nodes[node_id].get("entry_id", node_id)),
            kegg_names=tuple(str(name) for name in graph.nodes[node_id].get("kegg_names", ()) if name),
            pathway_ids=_node_pathways(graph.nodes[node_id]),
            provenance=(_node_provenance(node_id, graph.nodes[node_id]),),
            score_components=(
                {
                    "degree": score.degree,
                    "betweenness": score.betweenness,
                    "activation_weighted_score": score.activation_weighted_score,
                    "composite_score": score.composite_score,
                }
                if (score := score_map.get(node_id)) is not None
                else {}
            ),
        )
        for node_id in ordered_node_ids
        if node_id in graph
    )

    region_node_set = set(primary_region.node_ids) if primary_region else set(ordered_node_ids)
    edge_traces = tuple(
        KgmlTopologyEdgeTrace(
            source_node_id=source,
            target_node_id=target,
            relation_type=str(edge_data.get("relation_type", "")),
            subtypes=_edge_subtype_pairs(edge_data),
            pathway_ids=tuple(str(pathway) for pathway in edge_data.get("pathways", ()) if pathway),
            provenance=(_edge_provenance(source, target, edge_data),),
        )
        for source, target, edge_data in sorted(
            (
                (source, target, edge_data)
                for source, target, edge_data in graph.edges(data=True)
                if source in region_node_set and target in region_node_set
            ),
            key=lambda item: (item[0], item[1], str(item[2].get("relation_type", "")), str(item[2].get("subtype_name", "")), str(item[2].get("subtype_value", ""))),
        )
    )

    hub_scores = tuple(rank_hubs(score_map, top_n=5))
    anchor_label = _node_label(graph.nodes[matched_nodes[0]]) if matched_nodes and matched_nodes[0] in graph else (_node_label(graph.nodes[ordered_node_ids[0]]) if ordered_node_ids else "graph")
    region_label = primary_region.region_id if primary_region else "region:graph:unresolved"
    answer = f"{anchor_label}-centered topology trace anchored on {region_label} with {len(node_traces)} nodes and {len(edge_traces)} edges."
    provenance = primary_region.provenance if primary_region else tuple()

    return KgmlTopologyTrace(
        question=question,
        matched_node_ids=matched_nodes,
        nodes=node_traces,
        edges=edge_traces,
        regions=tuple(regions),
        hub_scores=hub_scores,
        answer=answer,
        provenance=provenance,
    )
