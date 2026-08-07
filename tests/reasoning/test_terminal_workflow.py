# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The rendered view must show the topology that RAN, not the one configured.

``workflows/view.py`` renders from ``ProblemDecomposed`` payloads —
the plan layer's own audit record — rather than from the config. That is the
property worth pinning: a diagram derived from the config could stay plausible
while the executed topology drifted, and the display would quietly lie.

The streaming wrapper is checked for the same reason: it must observe without
altering what the real store persists.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning import workflows as _workflows  # noqa: F401
from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.workflows import view
from alphaapollo.reasoning.workflows.plan_modes import run_consensus_workflow
from tests.reasoning.test_plan_modes import ScriptedBackend, _config, _view

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "terminal_workflow.py"


def _load_module() -> Any:
    """Import the CLI by path: scripts/ is not a package."""

    spec = importlib.util.spec_from_file_location("terminal_workflow", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["terminal_workflow"] = module
    spec.loader.exec_module(module)
    return module


tw = _load_module()


# --------------------------------------------------------------- fixed topologies


def test_consensus_diagram_fans_n_branches_into_one_combiner() -> None:
    lines = view.fixed_diagram({"plan_mode": "consensus", "n_branches": 3})
    body = "\n".join(lines)
    assert [line for line in lines if "branch-" in line] != []
    for index in range(3):
        assert f"branch-{index}" in body
    assert "majority_vote (no LLM)" in body
    assert "answer" in body
    # The fan closes: exactly one opener and one closer, whatever N is.
    assert body.count("┐") == 1 and body.count("┘") == 1


def test_template_diagram_labels_each_branch_with_its_angle() -> None:
    lines = view.fixed_diagram(
        {"plan_mode": "template", "n_branches": 2, "angles": ["casework", "invariants"]}
    )
    body = "\n".join(lines)
    assert "[casework]" in body and "[invariants]" in body
    assert "synthesis" in body
    assert "majority_vote" not in body  # template combines by synthesis, not by vote


def test_branch_count_comes_from_the_record_not_the_angle_list() -> None:
    """A diagram built from the config could disagree with what ran; this one cannot.

    Here the record says 4 branches while only 2 angles are named -- the drawing
    must follow the record.
    """

    lines = view.fixed_diagram({"plan_mode": "template", "n_branches": 4, "angles": ["a", "b"]})
    assert len([line for line in lines if "branch-" in line]) == 4


def test_no_branches_draws_nothing() -> None:
    assert view.fixed_diagram({"plan_mode": "consensus", "n_branches": 0}) == []


# ------------------------------------------------------------------- dynamic DAGs


def _plan(*tasks: tuple[str, list[str], int]) -> dict[str, Any]:
    return {
        "plan_mode": "dynamic",
        "outcome": "valid",
        "max_agents": 8,
        "max_depth": 3,
        "tasks": [
            {"branch_id": f"task-{i}", "id": name, "depends_on": deps, "depth": depth}
            for i, (name, deps, depth) in enumerate(tasks)
        ],
    }


def test_dynamic_diagram_shows_every_edge() -> None:
    lines = view.dynamic_diagram(
        _plan(("setup", [], 0), ("speeds", [], 0), ("solve", ["setup", "speeds"], 1))
    )
    body = "\n".join(lines)
    # A fan-in is the case a tree renderer would silently drop one edge of.
    assert "task-0, task-1" in body
    assert body.count("◀── problem") == 2  # both roots
    assert "synthesis" in body


def test_dynamic_diagram_indents_by_dependency_depth() -> None:
    lines = view.dynamic_diagram(_plan(("a", [], 0), ("b", ["a"], 1), ("c", ["b"], 2)))
    rows = [line for line in lines if "task-" in line]
    indents = [len(row) - len(row.lstrip()) for row in rows]
    assert indents == sorted(indents) and len(set(indents)) == 3


def test_rejected_plan_draws_no_graph_and_says_nothing_ran() -> None:
    """The whole point of a rejection is that no task executed; the picture must
    not imply otherwise."""

    lines = view.dynamic_diagram(
        {"plan_mode": "dynamic", "outcome": "fallback", "tasks": [], "attempts": []}
    )
    body = "\n".join(lines)
    assert "no task ran" in body
    assert "vanilla fallback" in body
    assert "task-" not in body


def test_dynamic_diagram_uses_code_minted_branch_ids_not_model_ids() -> None:
    """A hostile proposed id must appear only as quoted data, never as a node label."""

    lines = view.dynamic_diagram(_plan(("../../etc/passwd", [], 0)))
    body = "\n".join(lines)
    assert "task-0" in body
    assert "id='../../etc/passwd'" in body  # quoted, as data
    assert not any(line.strip().startswith("../../") for line in lines)


# ---------------------------------------------------------------- streaming store


def test_streaming_store_observes_without_changing_what_is_persisted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Wrapping must not cost the trajectory anything: same events, same file."""

    def run(path: Path, *, wrapped: bool) -> list[str]:
        inner = build_store(path / "t.jsonl", path / "art")
        store = tw.StreamingStore(inner, clip=200, colour=False) if wrapped else inner
        run_consensus_workflow(
            _config(plan_mode="consensus", consensus_n=2),
            _view(),
            condition="no_tool",
            session_id="p0",
            store=store,
            solver_backend_factory=lambda _i: ScriptedBackend("\\boxed{4}"),
            verifier_backend_factory=lambda _i: ScriptedBackend("VERDICT: PASS"),
        )
        inner.close()
        return (path / "t.jsonl").read_text().splitlines()

    plain_dir = tmp_path / "plain"
    wrapped_dir = tmp_path / "wrapped"
    plain_dir.mkdir()
    wrapped_dir.mkdir()

    plain = run(plain_dir, wrapped=False)
    wrapped = run(wrapped_dir, wrapped=True)

    assert len(plain) == len(wrapped)
    # Event ids and timestamps differ per run; the shape and order must not.
    import json

    assert [json.loads(line)["type"] for line in plain] == [
        json.loads(line)["type"] for line in wrapped
    ]
    assert [json.loads(line)["branch_id"] for line in plain] == [
        json.loads(line)["branch_id"] for line in wrapped
    ]
    # And it actually narrated -- a silent wrapper would pass the assertions above.
    out = capsys.readouterr().out
    assert "PLAN consensus" in out
    assert "branch-0" in out


def test_streaming_store_delegates_unknown_attributes(tmp_path: Path) -> None:
    inner = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    store = tw.StreamingStore(inner, clip=100, colour=False)
    try:
        assert store.jsonl_path == inner.jsonl_path
        assert callable(store.put_blob)
    finally:
        inner.close()


def test_clip_zero_never_truncates() -> None:
    long_text = "x" * 5000
    assert tw._clip(long_text, 0) == long_text
    assert "[4900 more chars]" in tw._clip(long_text, 100)


# ------------------------------------------------------ author-written topologies


def _graph_payload(*nodes: dict[str, Any]) -> dict[str, Any]:
    return {
        "plan_mode": "graph",
        "topology": "agent_graph",
        "n_nodes": len(nodes),
        "answer_node": nodes[-1]["id"],
        "answer_branch_id": nodes[-1]["branch_id"],
        "nodes": list(nodes),
    }


def _node(branch: str, node_id: str, role: str, deps: list[str], depth: int, **extra: Any):
    return {
        "branch_id": branch,
        "id": node_id,
        "role": role,
        "depends_on": deps,
        "depth": depth,
        "model": extra.get("model"),
        "tools": extra.get("tools", []),
        "system_prompt_override": extra.get("own_prompt", False),
    }


def test_graph_diagram_names_each_node_role() -> None:
    """Roles matter here in a way they do not in the fixed modes: a verifier is a
    node with its own edges, so the picture has to say which node checks which."""

    lines = view.graph_diagram(
        _graph_payload(
            _node("node-0", "algebra", "solver", [], 1),
            _node("node-1", "check", "verifier", ["algebra"], 2),
            _node("node-2", "final", "synthesis", ["check"], 3),
        )
    )
    body = "\n".join(lines)
    assert "[solver]" in body and "[verifier]" in body and "[synthesis]" in body
    assert "◀── node-0" in body  # the verifier's edge, by code-minted id
    assert "◀ ANSWER" in body


def test_graph_diagram_marks_only_the_sink_as_the_answer() -> None:
    lines = view.graph_diagram(
        _graph_payload(
            _node("node-0", "a", "solver", [], 1),
            _node("node-1", "b", "synthesis", ["a"], 2),
        )
    )
    assert sum("◀ ANSWER" in line for line in lines) == 1


def test_graph_diagram_shows_per_node_overrides() -> None:
    lines = view.graph_diagram(
        _graph_payload(
            _node(
                "node-0",
                "coder",
                "solver",
                [],
                1,
                model="qwen3coder",
                tools=["python_code"],
                own_prompt=True,
            ),
            _node("node-1", "final", "synthesis", ["coder"], 2),
        )
    )
    body = "\n".join(lines)
    assert "qwen3coder" in body
    assert "tools=python_code" in body
    assert "own prompt" in body


def test_graph_diagram_uses_code_minted_ids_for_edges_not_author_ids() -> None:
    """An author id is data; only code-minted branch ids address a node."""

    lines = view.graph_diagram(
        _graph_payload(
            _node("node-0", "../../etc/passwd", "solver", [], 1),
            _node("node-1", "final", "synthesis", ["../../etc/passwd"], 2),
        )
    )
    body = "\n".join(lines)
    assert "◀── node-0" in body
    assert not any(line.strip().startswith("../../") for line in lines)


def test_empty_graph_draws_nothing() -> None:
    assert view.graph_diagram({"plan_mode": "graph", "nodes": []}) == []


# ----------------------------------------------------------------------- mermaid


def test_mermaid_shape_carries_the_role() -> None:
    """Shape, not a legend: a box computes, a hexagon judges, a stadium answers."""

    diagram = view.mermaid(
        _graph_payload(
            _node("node-0", "a", "solver", [], 1),
            _node("node-1", "v", "verifier", ["a"], 2),
            _node("node-2", "s", "synthesis", ["v"], 3),
        )
    )
    assert 'node_0["' in diagram  # solver: box
    assert "node_1{{" in diagram  # verifier: hexagon
    assert 'node_2(["' in diagram  # synthesis: stadium
    assert "class node_2 answer;" in diagram


def test_mermaid_draws_every_edge_and_roots_from_the_problem() -> None:
    diagram = view.mermaid(
        _graph_payload(
            _node("node-0", "a", "solver", [], 1),
            _node("node-1", "b", "solver", [], 1),
            _node("node-2", "s", "synthesis", ["a", "b"], 2),
        )
    )
    assert diagram.count("problem --> ") == 2  # both roots
    assert "node_0 --> node_2" in diagram
    assert "node_1 --> node_2" in diagram


def test_a_retry_is_drawn_dashed_because_it_is_not_a_graph_edge() -> None:
    """Drawing a replay as a solid edge would say the DAG has a cycle it does not."""

    payload = _graph_payload(
        _node("node-0", "draft", "solver", [], 1),
        _node("node-1", "check", "verifier", ["draft"], 2),
        _node("node-2", "final", "synthesis", ["check"], 3),
    )
    payload["retry_policies"] = [{"verifier": "check", "retry": ["draft"], "max_iterations": 2}]
    diagram = view.mermaid(payload)
    assert "node_1 -.on FAIL x2.-> node_0" in diagram
    assert "node_1 --> node_0" not in diagram  # never solid


def test_mermaid_node_keys_survive_a_retry_suffix() -> None:
    """``node-0~1`` is a valid branch id but not a valid Mermaid key."""

    assert view.mermaid_key("node-0~1") == "node_0_r1"
    assert "~" not in view.mermaid_key("node-0~1")


def test_mermaid_escapes_a_hostile_author_id() -> None:
    """Author ids are untrusted input and land in a quoted label."""

    diagram = view.mermaid(
        _graph_payload(
            _node("node-0", 'evil" <script>', "solver", [], 1),
            _node("node-1", "s", "synthesis", ['evil" <script>'], 2),
        )
    )
    assert "&quot;" in diagram and "&lt;script&gt;" in diagram
    assert "<script>" not in diagram


def test_mermaid_falls_back_to_the_fixed_topology_shape() -> None:
    """Consensus/template carry no node list; the diagram still has to render."""

    diagram = view.mermaid({"plan_mode": "consensus", "n_branches": 3})
    assert diagram.count("problem --> b") == 3
    assert "majority_vote" in diagram
    assert "class combine answer;" in diagram


def test_mermaid_shows_a_nodes_tool_grant() -> None:
    diagram = view.mermaid(
        _graph_payload(
            _node("node-0", "a", "solver", [], 1, tools=["python_code"]),
            _node("node-1", "b", "solver", [], 1, tools=[]),
            _node("node-2", "s", "synthesis", ["a", "b"], 2),
        )
    )
    assert "tools: python_code" in diagram
    assert "tools: none" in diagram  # explicit refusal is not the same as unset
