"""Frozen spectral-graph problem and trusted Python scoring contract."""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SUITE_VERSION = "fixed-budget-spectral-network-v1"
STRATEGIES = ("weak_cut", "degree_balance", "edge_robustness")


class SageSpectralDataError(ValueError):
    """The suite or model-authored candidate violates the task contract."""


@dataclass(frozen=True, slots=True)
class SageSpectralSuite:
    task_id: str
    statement: str
    suite_version: str
    node_count: int
    edge_budget: int
    max_degree: int

    @property
    def problem(self) -> dict[str, Any]:
        return {
            "node_count": self.node_count,
            "edge_budget": self.edge_budget,
            "max_degree": self.max_degree,
            "edges": build_initial_graph(
                node_count=self.node_count,
                edge_budget=self.edge_budget,
            ),
        }


def load_suite(path: Path) -> SageSpectralSuite:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SageSpectralDataError(f"could not load SageMath suite: {exc}") from exc
    fields = {
        "task_id",
        "statement",
        "suite_version",
        "node_count",
        "edge_budget",
        "max_degree",
    }
    if not isinstance(payload, dict) or set(payload) != fields:
        raise SageSpectralDataError(f"SageMath suite fields must be exactly {sorted(fields)}")
    for name in ("task_id", "statement", "suite_version"):
        if not isinstance(payload[name], str) or not payload[name].strip():
            raise SageSpectralDataError(f"SageMath suite {name} must be non-empty")
    if payload["suite_version"] != SUITE_VERSION:
        raise SageSpectralDataError(f"unsupported SageMath suite {payload['suite_version']!r}")
    for name in ("node_count", "edge_budget", "max_degree"):
        if isinstance(payload[name], bool) or not isinstance(payload[name], int):
            raise SageSpectralDataError(f"SageMath suite {name} must be an integer")
    suite = SageSpectralSuite(**payload)
    build_initial_graph(node_count=suite.node_count, edge_budget=suite.edge_budget)
    if suite.max_degree < 3:
        raise SageSpectralDataError("SageMath max_degree must be at least three")
    return suite


def parse_strategy(payload: object) -> dict[str, Any]:
    fields = {"algorithm", "strategy", "candidate_limit"}
    if not isinstance(payload, dict) or set(payload) != fields:
        raise SageSpectralDataError(f"strategy fields must be exactly {sorted(fields)}")
    algorithm = payload["algorithm"]
    if not isinstance(algorithm, str) or not algorithm.strip():
        raise SageSpectralDataError("strategy algorithm must be a non-empty string")
    strategy = payload["strategy"]
    if strategy not in STRATEGIES:
        raise SageSpectralDataError(f"strategy must be one of {STRATEGIES}")
    limit = payload["candidate_limit"]
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10_000:
        raise SageSpectralDataError("candidate_limit must be an integer from 1 to 10000")
    return {"algorithm": algorithm.strip(), "strategy": strategy, "candidate_limit": limit}


def build_initial_graph(*, node_count: int, edge_budget: int) -> list[list[int]]:
    """Build two ring communities with a deterministic narrow initial cut."""

    if node_count < 8 or node_count % 2:
        raise SageSpectralDataError("node_count must be an even integer of at least eight")
    if edge_budget < node_count + 2 or edge_budget > 2 * node_count:
        raise SageSpectralDataError("edge_budget must be between n+2 and 2n")
    half = node_count // 2
    edges: set[tuple[int, int]] = set()
    for start in (0, half):
        for offset in range(half):
            left = start + offset
            right = start + (offset + 1) % half
            edges.add((min(left, right), max(left, right)))
    edges.update({(half - 1, half), (0, node_count - 1)})
    chord = 2
    cursor = 0
    while len(edges) < edge_budget:
        community = 0 if cursor % 2 == 0 else half
        local = (cursor // 2) % half
        edge = tuple(sorted((community + local, community + (local + chord) % half)))
        edges.add(edge)
        cursor += 1
        if cursor % (2 * half) == 0:
            chord += 1
        if chord >= half:
            raise SageSpectralDataError("could not construct the requested simple graph")
    return [list(edge) for edge in sorted(edges)]


def public_problem(suite: SageSpectralSuite) -> dict[str, Any]:
    return {
        "task_id": suite.task_id,
        "objective": "maximize algebraic connectivity under fixed graph invariants",
        "node_count": suite.node_count,
        "edge_budget": suite.edge_budget,
        "max_degree": suite.max_degree,
        "strategy_values": list(STRATEGIES),
        "candidate_limit": {"minimum": 1, "maximum": 10_000},
        "fixed_generator": SUITE_VERSION,
    }


def baseline_state(suite: SageSpectralSuite) -> dict[str, Any]:
    state = {
        "kind": "sage_spectral_state",
        "problem": suite.problem,
        "iteration": 0,
        "edges": suite.problem["edges"],
        "metrics": {},
        "action": {},
    }
    state["metrics"] = score_candidate(state, suite)
    return state


def validate_candidate_state(
    payload: object,
    suite: SageSpectralSuite,
    *,
    expected_iteration: int,
    expected_action: dict[str, Any],
) -> dict[str, Any]:
    """Validate a complete Agent-produced graph without trusting its metrics."""

    fields = {"kind", "problem", "iteration", "edges", "metrics", "action"}
    if not isinstance(payload, dict) or set(payload) != fields:
        raise SageSpectralDataError(f"candidate fields must be exactly {sorted(fields)}")
    if payload["kind"] != "sage_spectral_state":
        raise SageSpectralDataError("candidate kind must be sage_spectral_state")
    if payload["problem"] != suite.problem:
        raise SageSpectralDataError("candidate changed the frozen SageMath problem")
    if payload["iteration"] != expected_iteration:
        raise SageSpectralDataError("candidate iteration does not match the Workflow round")
    if payload["action"] != expected_action:
        raise SageSpectralDataError("candidate action does not match strategy.json")
    if not isinstance(payload["metrics"], dict):
        raise SageSpectralDataError("candidate metrics must be an object")
    candidate = deepcopy(payload)
    candidate["edges"] = _validate_edges(payload["edges"], suite)
    candidate["metrics"] = {}
    return candidate


def score_candidate(candidate: dict[str, Any], suite: SageSpectralSuite) -> dict[str, Any]:
    """Independently recompute constraints and lambda_2 with trusted NumPy."""

    edges = _validate_edges(candidate["edges"], suite)
    adjacency = [[] for _ in range(suite.node_count)]
    laplacian = np.zeros((suite.node_count, suite.node_count), dtype=np.float64)
    for left, right in edges:
        adjacency[left].append(right)
        adjacency[right].append(left)
        laplacian[left, left] += 1.0
        laplacian[right, right] += 1.0
        laplacian[left, right] -= 1.0
        laplacian[right, left] -= 1.0
    seen = {0}
    pending = [0]
    while pending:
        for neighbor in adjacency[pending.pop()]:
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    if len(seen) != suite.node_count:
        raise SageSpectralDataError("candidate graph is disconnected")
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    lambda_2 = float(eigenvalues[1])
    if not math.isfinite(lambda_2) or lambda_2 <= 0:
        raise SageSpectralDataError("candidate algebraic connectivity must be positive")
    fiedler = eigenvectors[:, 1]
    if next((value for value in fiedler if abs(value) > 1e-12), 1.0) < 0:
        fiedler = -fiedler
    fiedler_values = [float(value) for value in fiedler]
    return {
        "algebraic_connectivity": lambda_2,
        "connected": True,
        "max_degree": max(map(len, adjacency)),
        "weak_cut_size": sum(
            (fiedler_values[left] <= 0) != (fiedler_values[right] <= 0) for left, right in edges
        ),
        "fiedler_vector": fiedler_values,
    }


def _validate_edges(value: object, suite: SageSpectralSuite) -> list[list[int]]:
    if not isinstance(value, list) or len(value) != suite.edge_budget:
        raise SageSpectralDataError("candidate must preserve the fixed edge budget")
    normalized: list[list[int]] = []
    seen: set[tuple[int, int]] = set()
    degrees = [0] * suite.node_count
    for edge in value:
        if (
            not isinstance(edge, list)
            or len(edge) != 2
            or any(isinstance(node, bool) or not isinstance(node, int) for node in edge)
        ):
            raise SageSpectralDataError("candidate edges must be integer pairs")
        left, right = sorted(edge)
        if left < 0 or right >= suite.node_count or left == right:
            raise SageSpectralDataError("candidate edge endpoint is invalid")
        pair = (left, right)
        if pair in seen:
            raise SageSpectralDataError("candidate graph contains duplicate edges")
        seen.add(pair)
        degrees[left] += 1
        degrees[right] += 1
        normalized.append([left, right])
    if max(degrees) > suite.max_degree:
        raise SageSpectralDataError("candidate graph exceeds max_degree")
    return sorted(normalized)


def write_demo_javascript(payload: dict[str, Any], path: Path) -> None:
    public_payload = deepcopy(payload)
    for round_ in public_payload.get("rounds", ()):
        if isinstance(round_, dict) and isinstance(round_.get("agent_summary"), str):
            round_["agent_summary"] = _public_agent_summary(round_["agent_summary"])
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        public_payload,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    path.write_text(f"window.ALPHAAPOLLO_MATH_RUN={encoded};\n", encoding="utf-8")


def _public_agent_summary(summary: str) -> str:
    """Keep model prose while dropping machine-local Markdown link targets."""

    return re.sub(r"\[([^\]\n]+)\]\(/[^)\n]+\)", r"\1", summary)


__all__ = [
    "SageSpectralDataError",
    "SageSpectralSuite",
    "baseline_state",
    "build_initial_graph",
    "load_suite",
    "parse_strategy",
    "public_problem",
    "score_candidate",
    "validate_candidate_state",
    "write_demo_javascript",
]
