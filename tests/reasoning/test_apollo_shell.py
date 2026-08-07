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

"""``/graph`` must preview the run the executor would actually perform.

The shell's offline preview is the one place that derives a topology WITHOUT
running it, so it is the one place free to disagree with the executor. It must
therefore reuse the executor's own conversion, caps, depths and answer rule
rather than recomputing any of them -- a preview that computes its own is a
picture of a different run, and it is wrong in the silent direction: it still
draws something plausible.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.reasoning.workflows import load_config
from alphaapollo.reasoning.workflows.config import MAX_STATIC_DEPTH, MAX_STATIC_NODES
from alphaapollo.reasoning.workflows.graph import (
    _answer_node,
    _depths,
    nodes_from_specs,
    validate_graph,
)

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "scripts" / "apollo.py"
_EXAMPLES = sorted((_ROOT / "examples" / "reasoning").glob("agent_graph*.yaml"))


def _load_module() -> Any:
    """Import the CLI by path: scripts/ is not a package."""

    spec = importlib.util.spec_from_file_location("apollo", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["apollo"] = module
    spec.loader.exec_module(module)
    return module


apollo = _load_module()


class _Session:
    """The two attributes ``_dry_topology`` reads. No REPL, no terminal."""

    def __init__(self, config: Any) -> None:
        self.config = config
        self.console = _Console()


class _Console:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def print(self, *args: Any, **kwargs: Any) -> None:
        self.lines.append(" ".join(str(a) for a in args))


def _payload(config: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Run ``_dry_topology`` and capture the payload it hands the renderer."""

    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        apollo, "_print_topology", lambda console, payload: captured.update(payload)
    )
    apollo._dry_topology(_Session(config), [], seed=0)
    return captured


# ------------------------------------------------------- agreement with the executor


@pytest.mark.parametrize("path", _EXAMPLES, ids=lambda p: p.name)
def test_preview_depths_match_the_executor(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hardcoded depth flattens every layered graph into one indent level.

    ``view.graph_diagram`` lays nodes out BY depth, so a constant collapses a
    five-stage pipeline into a flat list that still renders without error.
    """

    config = load_config(path)
    payload = _payload(config, monkeypatch)

    nodes = validate_graph(
        nodes_from_specs(config.agents),
        max_agents=MAX_STATIC_NODES,
        max_depth=MAX_STATIC_DEPTH,
    ).nodes
    expected = _depths(nodes)
    assert {n["id"]: n["depth"] for n in payload["nodes"]} == expected
    # And the example is actually layered, so the assertion above has teeth.
    assert len(set(expected.values())) > 1


@pytest.mark.parametrize("path", _EXAMPLES, ids=lambda p: p.name)
def test_preview_answer_node_matches_the_executor(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``nodes[-1]`` is topological last, which is not the answer rule.

    The executor picks synthesis-when-present via ``_answer_node``; the two agree
    only by luck of declaration order.
    """

    config = load_config(path)
    payload = _payload(config, monkeypatch)

    nodes = validate_graph(
        nodes_from_specs(config.agents),
        max_agents=MAX_STATIC_NODES,
        max_depth=MAX_STATIC_DEPTH,
    ).nodes
    answer = _answer_node(nodes)
    assert answer is not None
    assert payload["answer_node"] == answer.id
    index = next(i for i, n in enumerate(nodes) if n.id == answer.id)
    assert payload["answer_branch_id"] == f"node-{index}"


def test_preview_answer_node_when_synthesis_is_not_topologically_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shipped examples all end in their synthesis sink; that is coincidence.

    Here a verifier over the same solver sorts AFTER the synthesis node, so
    ``nodes[-1]`` names the verifier -- a node whose ``final_answer`` the executor
    forces to ``None``. The preview would advertise an answer that cannot exist.
    """

    from dataclasses import replace

    from alphaapollo.reasoning.workflows.config import AgentSpec

    config = replace(
        load_config(_ROOT / "examples/reasoning/plan_modes.yaml"),
        plan_mode="static",
        agents=(
            AgentSpec(id="a", role="solver"),
            AgentSpec(id="s", role="synthesis", depends_on=("a",)),
            AgentSpec(id="v", role="verifier", depends_on=("a",)),
        ),
    )
    payload = _payload(config, monkeypatch)

    assert [n["id"] for n in payload["nodes"]] == ["a", "s", "v"]  # synthesis is not last
    assert payload["answer_node"] == "s"
    assert payload["answer_branch_id"] == "node-1"


def test_preview_uses_the_static_caps_not_the_proposal_caps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A written graph is bounded by MAX_STATIC_*, not by the dynamic budget.

    Previewing under tighter caps would reject a graph the executor accepts, so
    ``/graph`` would report a valid topology as invalid.
    """

    import alphaapollo.reasoning.workflows.graph as graph_module

    config = load_config(_EXAMPLES[0])
    seen: dict[str, Any] = {}
    real = graph_module.validate_graph

    def _spy(nodes: Any, *, max_agents: int, max_depth: int) -> Any:
        seen["max_agents"] = max_agents
        seen["max_depth"] = max_depth
        return real(nodes, max_agents=max_agents, max_depth=max_depth)

    monkeypatch.setattr(graph_module, "validate_graph", _spy)
    _payload(config, monkeypatch)

    assert seen == {"max_agents": MAX_STATIC_NODES, "max_depth": MAX_STATIC_DEPTH}


# ------------------------------------------------------------------ non-static modes


@pytest.mark.parametrize("mode", ["vanilla", "template", "consensus", "dynamic"])
def test_non_static_modes_say_so_instead_of_drawing(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only ``static`` has a shape known before anything runs.

    Built from the agent-free example on purpose: the config layer rejects
    ``agents:`` under any other mode, so there is no such thing as a non-static
    config that carries a topology to draw.
    """

    from dataclasses import replace

    config = replace(load_config(_ROOT / "examples/reasoning/plan_modes.yaml"), plan_mode=mode)
    session = _Session(config)
    monkeypatch.setattr(apollo, "_print_topology", lambda *a, **k: pytest.fail("drew"))
    apollo._dry_topology(session, [], seed=0)
    assert any(mode in line for line in session.console.lines)
