"""Task-local SageMath candidate generator for the spectral-graph examples.basic.replay."""

import itertools
import json
import math

from sage.all import RDF, Graph


def _real(value):
    converted = complex(value)
    if abs(converted.imag) > 1e-10:
        raise ValueError("symmetric Laplacian returned a non-real eigensystem")
    return float(converted.real)


def _normalized(edges):
    return sorted([min(left, right), max(left, right)] for left, right in edges)


def _graph(problem, edges):
    return Graph(
        [list(range(problem["node_count"])), [tuple(edge) for edge in edges]],
        format="vertices_and_edges",
    )


def _metrics(problem, edges):
    graph = _graph(problem, edges)
    if not graph.is_connected():
        raise ValueError("candidate graph is disconnected")
    laplacian = graph.kirchhoff_matrix().change_ring(RDF)
    diagonal, eigenvectors = laplacian.eigenmatrix_right()
    ordered = sorted(
        (_real(diagonal[index, index]), index) for index in range(problem["node_count"])
    )
    algebraic_connectivity, fiedler_index = ordered[1]
    fiedler = [_real(value) for value in eigenvectors.column(fiedler_index)]
    mean = sum(fiedler) / len(fiedler)
    fiedler = [value - mean for value in fiedler]
    first_nonzero = next((value for value in fiedler if abs(value) > 1e-12), 1.0)
    if first_nonzero < 0:
        fiedler = [-value for value in fiedler]
    return {
        "algebraic_connectivity": algebraic_connectivity,
        "connected": True,
        "max_degree": max(graph.degree()),
        "weak_cut_size": sum(
            (fiedler[left] <= 0) != (fiedler[right] <= 0) for left, right in edges
        ),
        "fiedler_vector": fiedler,
    }


def _ranked_swaps(state, action):
    problem = state["problem"]
    edges = state["edges"]
    edge_set = {tuple(edge) for edge in edges}
    fiedler = state["metrics"]["fiedler_vector"]
    degrees = [0] * problem["node_count"]
    for left, right in edges:
        degrees[left] += 1
        degrees[right] += 1
    additions = [
        [left, right]
        for left, right in itertools.combinations(range(problem["node_count"]), 2)
        if (left, right) not in edge_set
        and degrees[left] < problem["max_degree"]
        and degrees[right] < problem["max_degree"]
    ]

    def removal_score(edge):
        left, right = edge
        if action["strategy"] == "degree_balance":
            return float(degrees[left] + degrees[right])
        if action["strategy"] == "edge_robustness":
            return -abs(fiedler[left] - fiedler[right])
        return float((fiedler[left] <= 0) == (fiedler[right] <= 0))

    def addition_score(edge):
        left, right = edge
        if action["strategy"] == "degree_balance":
            return float(-(degrees[left] + degrees[right]))
        difference = abs(fiedler[left] - fiedler[right])
        if action["strategy"] == "edge_robustness":
            return difference
        return float((fiedler[left] <= 0) != (fiedler[right] <= 0)) * difference

    width = max(1, math.ceil(math.sqrt(action["candidate_limit"])))
    removals = sorted(edges, key=lambda edge: (-removal_score(edge), edge))[:width]
    additions = sorted(additions, key=lambda edge: (-addition_score(edge), edge))[:width]
    return itertools.islice(itertools.product(removals, additions), action["candidate_limit"])


with open("incumbent.json", encoding="utf-8") as stream:
    incumbent = json.load(stream)
with open("strategy.json", encoding="utf-8") as stream:
    strategy = json.load(stream)

action = {key: value for key, value in strategy.items() if key != "algorithm"}
problem = incumbent["problem"]
current_edges = incumbent["edges"]
best_edges = current_edges
best_metrics = incumbent["metrics"]
for removed, added in _ranked_swaps(incumbent, action):
    candidate_edges = _normalized([edge for edge in current_edges if edge != removed] + [added])
    graph = _graph(problem, candidate_edges)
    if (
        len(candidate_edges) != problem["edge_budget"]
        or len({tuple(edge) for edge in candidate_edges}) != len(candidate_edges)
        or not graph.is_connected()
        or max(graph.degree()) > problem["max_degree"]
    ):
        continue
    candidate_metrics = _metrics(problem, candidate_edges)
    if candidate_metrics["algebraic_connectivity"] > best_metrics["algebraic_connectivity"]:
        best_edges = candidate_edges
        best_metrics = candidate_metrics

candidate = {
    "kind": "sage_spectral_state",
    "problem": problem,
    "iteration": incumbent["iteration"] + 1,
    "edges": best_edges,
    "metrics": best_metrics,
    "action": action,
}
with open("candidate.json", "w", encoding="utf-8") as stream:
    json.dump(candidate, stream, separators=(",", ":"), allow_nan=False)
print(
    f"wrote candidate.json: iteration={candidate['iteration']} "
    f"lambda_2={best_metrics['algebraic_connectivity']:.12g}"
)
