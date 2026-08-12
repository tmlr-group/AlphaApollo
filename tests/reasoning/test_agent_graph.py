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

"""Agent graph (#160 A4): a written topology of heterogeneous agents.

Two claims are under test. First, ``validate_graph`` is a pure verdict function:
every malformed topology is rejected with zero side effects, and the sink rule
makes exactly one node the run's answer. Second, executing a valid graph honors
what was written -- topological order, per-node model / prompt / tool overrides,
dependency-only visibility, code-minted branch ids and seeds -- and a ``verifier``
is a real node whose FAIL is recorded without ever becoming the run's answer.

All tests are offline and deterministic: fake ``ScriptedBackend`` roles, no API.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.common.generation.types import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
)
from alphaapollo.reasoning.runtimes.agent_runtime import (
    AgentResult,
    AgentTurn,
    TokenUsage,
    ToolExchange,
)
from alphaapollo.reasoning.workflows import ScriptedBackend
from alphaapollo.reasoning.workflows.config import AgentSpec, ToolConfig
from alphaapollo.reasoning.workflows.graph import (
    AgentNode,
    _node_result,
    _NodeRun,
    run_agent_graph,
    validate_graph,
)
from alphaapollo.reasoning.workflows.vanilla import _Verdict
from alphaapollo.schema.enums import Verdict
from tests.reasoning.workflow_test_support import _config, _view, build_store


class RequestSpy:
    """A backend that answers constantly but records every request it was handed."""

    def __init__(
        self, text: str = "\\boxed{4}", log: list[str] | None = None, name: str = ""
    ) -> None:
        self.text = text
        self.log = log
        self.name = name
        self.models: list[str] = []
        self.systems: list[str] = []
        self.prompts: list[str] = []
        self.seeds: list[int | None] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        messages = list(request.messages)
        self.models.append(request.model)
        self.systems.append(str(messages[0].get("content", "")))
        self.prompts.append("\n".join(str(m.get("content", "")) for m in messages))
        self.seeds.append(request.provider_options.get("seed"))
        if self.log is not None:
            self.log.append(self.name)
        return GenerationResponse(
            candidates=(GenerationCandidate(content=self.text, finish_reason="stop"),)
        )


def _events(traj_path: Path) -> list[dict]:
    return [json.loads(line) for line in traj_path.read_text().splitlines()]


def _run(tmp_path: Path, nodes, **kwargs):
    """Run a graph offline and return ``(outcome, trajectory events)``."""

    # A graph is what plan_mode "static" runs, so the default config says so: the
    # executor records the config's own mode, and a vanilla config here would put a
    # mode in the audit that no reader could have written in their YAML.
    config = kwargs.pop("config", None) or _config(
        plan_mode="static", agents=(AgentSpec(id="placeholder", role="solver"),)
    )
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    outcome = run_agent_graph(
        config,
        _view(),
        nodes=nodes,
        condition=kwargs.pop("condition", "no_tool"),
        session_id="p0",
        store=store,
        **kwargs,
    )
    store.close()
    return outcome, _events(tmp_path / "t.jsonl")


def _solvers(answers: dict[int, str], log: list[str] | None = None) -> dict[int, RequestSpy]:
    return {i: RequestSpy(text, log=log, name=str(i)) for i, text in answers.items()}


@pytest.mark.parametrize("role", ["solver", "verifier"])
def test_graph_node_result_preserves_python_repair_counters(role: str) -> None:
    def turn(index: int, ok: bool) -> AgentTurn:
        return AgentTurn(
            index=index,
            model_input=(),
            model_output="",
            tool=ToolExchange(request={"tool_id": "python"}, response=None, ok=ok),
            usage=TokenUsage(),
        )

    agent = AgentResult(
        final_text="done",
        turns=(turn(0, False), turn(1, True)),
        termination_reason="final",
        usage=TokenUsage(),
    )
    node = AgentNode(id=role, role=role)
    node_run = _NodeRun(
        node=node,
        position=0,
        branch_id="node-0",
        result=agent,
        answer=None if role == "verifier" else "1",
        verdict=_Verdict(Verdict.PASS, ()) if role == "verifier" else None,
    )

    result = _node_result(
        node_run,
        [node],
        {role: node_run},
        "python_code",
        "session",
        "digest",
        "traj.jsonl",
    )

    assert result.solver_python_tool_failures == (1 if role == "solver" else 0)
    assert result.verifier_python_tool_failures == (1 if role == "verifier" else 0)
    assert result.solver_python_tool_repairs == (1 if role == "solver" else 0)
    assert result.verifier_python_tool_repairs == (1 if role == "verifier" else 0)


# --------------------------------------------------------------------- validation


def test_valid_graph_returns_topological_order() -> None:
    # Declared bottom-up; execution order must be a's, then b's, then the sink.
    nodes = [
        AgentNode(id="s", role="synthesis", depends_on=("a", "b")),
        AgentNode(id="b", role="solver", depends_on=("a",)),
        AgentNode(id="a", role="solver"),
    ]
    verdict = validate_graph(nodes, max_agents=8, max_depth=3)
    assert verdict.ok
    assert verdict.errors == ()
    assert [node.id for node in verdict.nodes] == ["a", "b", "s"]


def test_empty_graph_rejected() -> None:
    verdict = validate_graph([], max_agents=8, max_depth=3)
    assert not verdict.ok
    assert verdict.nodes == ()
    assert "at least one" in verdict.errors[0]


def test_cycle_rejected() -> None:
    nodes = [
        AgentNode(id="a", role="solver", depends_on=("c",)),
        AgentNode(id="b", role="solver", depends_on=("a",)),
        AgentNode(id="c", role="solver", depends_on=("b",)),
    ]
    verdict = validate_graph(nodes, max_agents=8, max_depth=8)
    assert not verdict.ok
    assert "cycle" in verdict.errors[0]
    assert "'a', 'b', 'c'" in verdict.errors[0]


def test_self_dependency_rejected() -> None:
    nodes = [AgentNode(id="a", role="solver", depends_on=("a",))]
    verdict = validate_graph(nodes, max_agents=8, max_depth=3)
    assert not verdict.ok
    assert verdict.errors == ("node 'a' depends on itself",)


def test_dangling_dependency_rejected() -> None:
    nodes = [AgentNode(id="a", role="solver", depends_on=("ghost",))]
    verdict = validate_graph(nodes, max_agents=8, max_depth=3)
    assert not verdict.ok
    assert verdict.errors == ("node 'a' depends on unknown id 'ghost'",)


def test_duplicate_ids_rejected() -> None:
    nodes = [AgentNode(id="a", role="solver"), AgentNode(id="a", role="solver")]
    verdict = validate_graph(nodes, max_agents=8, max_depth=3)
    assert not verdict.ok
    assert "duplicate node id 'a'" in verdict.errors[0]


def test_unknown_role_rejected() -> None:
    nodes = [AgentNode(id="a", role="solver"), AgentNode(id="b", role="critic")]
    verdict = validate_graph(nodes, max_agents=8, max_depth=3)
    assert not verdict.ok
    assert "unknown role 'critic'" in verdict.errors[0]


def test_unknown_tool_rejected() -> None:
    nodes = [AgentNode(id="a", role="solver", tools=("python_code", "bash"))]
    verdict = validate_graph(nodes, max_agents=8, max_depth=3)
    assert not verdict.ok
    assert "unknown tool(s) ['bash']" in verdict.errors[0]
    # The one supported tool is still accepted on its own.
    assert validate_graph(
        [AgentNode(id="a", role="solver", tools=("python_code",))], max_agents=8, max_depth=3
    ).ok


def test_over_max_agents_rejected() -> None:
    nodes = [AgentNode(id=f"n{i}", role="solver") for i in range(5)]
    verdict = validate_graph(nodes, max_agents=4, max_depth=3)
    assert not verdict.ok
    assert verdict.errors == ("graph declares 5 agents but at most 4 are allowed",)
    # The cap is checked before the topology, so it fires even on a well-formed graph.
    assert validate_graph(nodes[:4], max_agents=4, max_depth=3).errors != verdict.errors


def test_over_max_depth_rejected() -> None:
    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="b", role="solver", depends_on=("a",)),
        AgentNode(id="c", role="solver", depends_on=("b",)),
    ]
    verdict = validate_graph(nodes, max_agents=8, max_depth=2)
    assert not verdict.ok
    assert verdict.errors == ("graph has a dependency chain of depth 3 but at most 2 is allowed",)
    assert validate_graph(nodes, max_agents=8, max_depth=3).ok


def test_two_synthesis_nodes_rejected() -> None:
    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="s1", role="synthesis", depends_on=("a",)),
        AgentNode(id="s2", role="synthesis", depends_on=("a",)),
    ]
    verdict = validate_graph(nodes, max_agents=8, max_depth=3)
    assert not verdict.ok
    assert "2 synthesis nodes" in verdict.errors[0]


def test_synthesis_with_a_dependent_rejected() -> None:
    # A synthesis node is the run's answer, so nothing may consume it.
    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="s", role="synthesis", depends_on=("a",)),
        AgentNode(id="after", role="solver", depends_on=("s",)),
    ]
    verdict = validate_graph(nodes, max_agents=8, max_depth=3)
    assert not verdict.ok
    assert verdict.errors == ("synthesis node 's' must be a sink, but ['after'] depend on it",)


def test_multiple_terminals_without_synthesis_rejected() -> None:
    # Two candidate answers and no code-owned rule to choose between them.
    nodes = [AgentNode(id="a", role="solver"), AgentNode(id="b", role="solver")]
    verdict = validate_graph(nodes, max_agents=8, max_depth=3)
    assert not verdict.ok
    assert "2 terminal answer nodes ['a', 'b']" in verdict.errors[0]
    # Adding the synthesis node fixes exactly that.
    assert validate_graph(
        [*nodes, AgentNode(id="s", role="synthesis", depends_on=("a", "b"))],
        max_agents=8,
        max_depth=3,
    ).ok


def test_graph_that_can_produce_no_answer_is_rejected() -> None:
    # Nothing here can answer: a chain of verifiers has no node whose output is a
    # solution. It is rejected at its root, which is a verifier with nothing to check.
    nodes = [
        AgentNode(id="v1", role="verifier", depends_on=("v2",)),
        AgentNode(id="v2", role="verifier"),
    ]
    verdict = validate_graph(nodes, max_agents=8, max_depth=3)
    assert not verdict.ok
    assert any("no work to consume" in error for error in verdict.errors)


def test_consumer_node_without_dependencies_rejected() -> None:
    nodes = [AgentNode(id="a", role="solver"), AgentNode(id="v", role="verifier")]
    verdict = validate_graph(nodes, max_agents=8, max_depth=3)
    assert not verdict.ok
    assert verdict.errors[0].startswith("node 'v' has role 'verifier' but depends on nothing")


def test_solver_then_verifier_is_valid_and_the_solver_is_the_answer_node() -> None:
    # The flagship A4 shape: the verifier is a leaf that JUDGES, not one that answers,
    # so the solver stays the graph's single answer-producing terminal.
    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="v", role="verifier", depends_on=("a",)),
    ]
    assert validate_graph(nodes, max_agents=8, max_depth=3).ok


def test_validate_graph_never_raises_on_junk() -> None:
    for junk in (None, 42, ["not a node"], [AgentNode(id="  ", role="solver")]):
        verdict = validate_graph(junk, max_agents=8, max_depth=3)  # type: ignore[arg-type]
        assert not verdict.ok
        assert verdict.nodes == ()
        assert verdict.errors


def test_duplicate_edges_are_deduped_not_rejected() -> None:
    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="s", role="synthesis", depends_on=("a", "a")),
    ]
    verdict = validate_graph(nodes, max_agents=8, max_depth=3)
    assert verdict.ok
    assert verdict.nodes[1].depends_on == ("a",)


# ---------------------------------------------------------------------- execution


def test_invalid_graph_raises_before_anything_runs(tmp_path: Path) -> None:
    spy = RequestSpy()
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    with pytest.raises(ValueError, match="invalid agent graph"):
        run_agent_graph(
            _config(),
            _view(),
            nodes=[AgentNode(id="a", role="solver", depends_on=("ghost",))],
            condition="no_tool",
            session_id="p0",
            store=store,
            solver_backend_factory=lambda i: spy,
        )
    store.close()
    assert spy.prompts == []
    # Zero side effects: not one backend call, not one trajectory event.
    trajectory = tmp_path / "t.jsonl"
    assert not trajectory.exists() or trajectory.read_text() == ""


def test_nodes_run_in_topological_order(tmp_path: Path) -> None:
    order: list[str] = []
    nodes = [
        AgentNode(id="c", role="synthesis", depends_on=("b",)),
        AgentNode(id="b", role="solver", depends_on=("a",)),
        AgentNode(id="a", role="solver"),
    ]
    spies = {
        i: RequestSpy(f"\\boxed{{{i}}}", log=order, name=name)
        for i, name in enumerate(["a", "b", "c"])
    }
    outcome, _ = _run(tmp_path, nodes, max_depth=3, solver_backend_factory=lambda i: spies[i])
    assert order == ["a", "b", "c"]
    assert [node.id for node in outcome.graph] == ["a", "b", "c"]
    assert outcome.final_answer == "2"  # the synthesis node ran last, at position 2


def test_node_sees_only_its_dependencies_outputs(tmp_path: Path) -> None:
    # diamond: a and b are independent; c depends on a only; s combines b and c.
    nodes = [
        AgentNode(id="a", role="solver", task="ALPHA"),
        AgentNode(id="b", role="solver", task="BETA"),
        AgentNode(id="c", role="solver", depends_on=("a",), task="GAMMA"),
        AgentNode(id="s", role="synthesis", depends_on=("b", "c")),
    ]
    spies = _solvers({i: f"work {i} \\boxed{{{10 + i}}}" for i in range(4)})
    outcome, _ = _run(tmp_path, nodes, max_depth=3, solver_backend_factory=lambda i: spies[i])

    # c depends on a (answer 10) and must not see b's work (answer 11).
    c_prompt = spies[2].prompts[0]
    assert "Agent a" in c_prompt and "10" in c_prompt
    assert "Agent b" not in c_prompt and "work 1" not in c_prompt
    # a is a root: no upstream section at all.
    assert "Results from the agents" not in spies[0].prompts[0]
    # The synthesis node sees exactly b and c, not a.
    s_prompt = spies[3].prompts[0]
    assert "Agent b" in s_prompt and "Agent c" in s_prompt
    assert "Agent a" not in s_prompt
    assert outcome.final_answer == "13"


def test_per_node_model_override_reaches_the_backend(tmp_path: Path) -> None:
    nodes = [
        AgentNode(id="a", role="solver", model="big-model"),
        AgentNode(id="b", role="solver"),
        AgentNode(id="s", role="synthesis", depends_on=("a", "b"), model="cheap-model"),
    ]
    spies = _solvers(dict.fromkeys(range(3), "\\boxed{4}"))
    _run(tmp_path, nodes, max_depth=3, solver_backend_factory=lambda i: spies[i])
    assert spies[0].models == ["big-model"]
    assert spies[2].models == ["cheap-model"]
    # Unset inherits the role config's model rather than a neighbour's override.
    assert spies[1].models == [_config().solver.model] == ["local"]


def test_per_node_system_prompt_override_reaches_the_backend(tmp_path: Path) -> None:
    nodes = [
        AgentNode(id="a", role="solver", system_prompt="YOU ARE A GEOMETER"),
        AgentNode(id="v", role="verifier", depends_on=("a",)),
    ]
    solver = RequestSpy("\\boxed{4}")
    verifier = RequestSpy("VERDICT: PASS")
    _run(
        tmp_path,
        nodes,
        solver_backend_factory=lambda i: solver,
        verifier_backend_factory=lambda i: verifier,
    )
    assert solver.systems == ["YOU ARE A GEOMETER"]
    # The verifier node did not inherit the solver node's override; it still gets the
    # condition-matched verifier prompt.
    assert "rigorous verifier" in verifier.systems[0]
    assert "GEOMETER" not in verifier.systems[0]


def test_unset_node_fields_inherit_the_role_config(tmp_path: Path) -> None:
    from alphaapollo.reasoning.workflows import RoleConfig

    config = _config(
        solver=RoleConfig(backend="fake", model="role-model", system_prompt="ROLE PROMPT")
    )
    spy = RequestSpy("\\boxed{4}")
    _run(
        tmp_path,
        [AgentNode(id="a", role="solver")],
        config=config,
        solver_backend_factory=lambda i: spy,
    )
    assert spy.models == ["role-model"]
    assert spy.systems == ["ROLE PROMPT"]


def test_per_node_tool_grant_reaches_the_runtime(tmp_path: Path) -> None:
    # Same condition, same config: only the node's own grant differs. ``tools=()`` is
    # an explicit refusal, distinct from an unset ``tools`` (which inherits the role's
    # grant) -- see test_unset_tools_inherit_the_role_grant.
    nodes = [
        AgentNode(id="tooled", role="solver", tools=("python_code",)),
        AgentNode(id="bare", role="solver", tools=()),
        AgentNode(id="s", role="synthesis", depends_on=("tooled", "bare"), tools=()),
    ]
    turns = iter(["compute\n<python_code>print(2+2)</python_code>", "so \\boxed{4}"])
    scripted = {
        0: ScriptedBackend(lambda _messages: next(turns)),
        1: ScriptedBackend("<python_code>print(9)</python_code>\n\\boxed{9}"),
        2: ScriptedBackend("\\boxed{4}"),
    }
    outcome, _ = _run(
        tmp_path,
        nodes,
        condition="python_code",
        max_depth=3,
        solver_backend_factory=lambda i: scripted[i],
    )
    tooled, bare, _synth = outcome.branch_results
    assert tooled.solver_tool_calls == 1  # the grant produced a real tool round-trip
    assert bare.solver_tool_calls == 0  # explicit refusal: the tag is just text
    assert bare.final_answer == "9"


def test_verifier_fail_is_recorded_and_is_not_the_answer(tmp_path: Path) -> None:
    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="v", role="verifier", depends_on=("a",)),
    ]
    outcome, events = _run(
        tmp_path,
        nodes,
        solver_backend_factory=lambda i: ScriptedBackend("\\boxed{4}"),
        # A verifier that both FAILs and boxes a number of its own: neither the
        # verdict nor that number may become the run's answer.
        verifier_backend_factory=lambda i: ScriptedBackend(
            "the answer is \\boxed{999}\nVERDICT: FAIL\nFEEDBACK: arithmetic slip"
        ),
    )
    solver_result, verifier_result = outcome.branch_results
    assert outcome.final_answer == "4"  # the solver node is the answer node
    assert verifier_result.final_answer is None
    # Recorded: on the checked node AND on the verifier's own result.
    assert solver_result.verdict == "fail"
    assert solver_result.verifier_passed is False
    assert verifier_result.verdict == "fail"
    failed = [e for e in events if e["type"] == "VerifierFailed"]
    assert len(failed) == 1
    assert failed[0]["branch_id"] == "node-1"
    assert failed[0]["payload"]["checked"] == ["a"]
    assert "arithmetic slip" in failed[0]["payload"]["feedback"]


def test_unverified_answer_node_reports_no_verdict(tmp_path: Path) -> None:
    outcome, _ = _run(
        tmp_path,
        [AgentNode(id="a", role="solver")],
        solver_backend_factory=lambda i: ScriptedBackend("\\boxed{4}"),
    )
    assert outcome.final_answer == "4"
    assert outcome.branch_results[0].verdict == "none"
    assert outcome.branch_results[0].verifier_passed is False


def test_verifier_passes_and_the_verdict_lands_on_the_checked_node(tmp_path: Path) -> None:
    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="v", role="verifier", depends_on=("a",)),
    ]
    outcome, events = _run(
        tmp_path,
        nodes,
        solver_backend_factory=lambda i: ScriptedBackend("\\boxed{4}"),
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: PASS"),
    )
    assert outcome.branch_results[0].verdict == "pass"
    assert outcome.branch_results[0].verifier_passed is True
    assert [e["type"] for e in events if e["type"].startswith("Verifier")] == ["VerifierPassed"]


def test_verifier_sees_both_solvers_it_depends_on(tmp_path: Path) -> None:
    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="b", role="solver"),
        AgentNode(id="v", role="verifier", depends_on=("a", "b")),
        AgentNode(id="s", role="synthesis", depends_on=("a", "b")),
    ]
    solvers = _solvers({0: "path a \\boxed{7}", 1: "path b \\boxed{9}", 3: "\\boxed{7}"})
    verifier = RequestSpy("VERDICT: FAIL\nFEEDBACK: they disagree")
    outcome, _ = _run(
        tmp_path,
        nodes,
        max_depth=3,
        solver_backend_factory=lambda i: solvers[i],
        verifier_backend_factory=lambda i: verifier,
    )
    prompt = verifier.prompts[0]
    assert "path a" in prompt and "path b" in prompt
    assert "Agent a" in prompt and "Agent b" in prompt
    # Both checked nodes carry the FAIL; the unverified synthesis node does not.
    assert [r.verdict for r in outcome.branch_results] == ["fail", "fail", "fail", "none"]
    assert outcome.final_answer == "7"


def test_nodes_get_distinct_seeds_at_the_backend(tmp_path: Path) -> None:
    """Offline, N identical transcripts and N independent ones look the same everywhere
    except at the seed the request carries -- so assert it there."""

    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="b", role="solver"),
        AgentNode(id="v", role="verifier", depends_on=("a", "b")),
        AgentNode(id="s", role="synthesis", depends_on=("a", "b")),
    ]
    solvers = {i: RequestSpy("\\boxed{4}") for i in (0, 1, 3)}
    verifier = RequestSpy("VERDICT: PASS")
    _run(
        tmp_path,
        nodes,
        seed=700,
        max_depth=3,
        solver_backend_factory=lambda i: solvers[i],
        verifier_backend_factory=lambda i: verifier,
    )
    seen = [solvers[0].seeds[0], solvers[1].seeds[0], verifier.seeds[0], solvers[3].seeds[0]]
    assert seen == [700, 701, 702, 703]
    assert len(set(seen)) == 4, "nodes sharing one seed are not independent samples"


def test_no_seed_stays_no_seed(tmp_path: Path) -> None:
    spy = RequestSpy("\\boxed{4}")
    _run(tmp_path, [AgentNode(id="a", role="solver")], solver_backend_factory=lambda i: spy)
    assert spy.seeds == [None]


# -------------------------------------------------------------------------- audit


def _plan_events(events: list[dict]) -> list[dict]:
    return [e for e in events if e["branch_id"] == "plan"]


def test_exactly_one_problem_decomposed_on_plan_before_any_node_runs(tmp_path: Path) -> None:
    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="b", role="solver"),
        AgentNode(id="s", role="synthesis", depends_on=("a", "b")),
    ]
    _, events = _run(
        tmp_path,
        nodes,
        max_depth=3,
        solver_backend_factory=lambda i: ScriptedBackend("\\boxed{4}"),
    )
    decomposed = [e for e in events if e["type"] == "ProblemDecomposed"]
    assert len(decomposed) == 1
    assert decomposed[0]["branch_id"] == "plan"
    # Every node emits before it runs, so being the first event on record is what
    # "before any node runs" means in the trajectory.
    assert events[0] is decomposed[0]
    assert {e["type"] for e in _plan_events(events)} == {"ProblemDecomposed", "SolutionPackaged"}


def test_audit_carries_the_validated_graph(tmp_path: Path) -> None:
    nodes = [
        AgentNode(id="a", role="solver", model="m-a", tools=("python_code",)),
        AgentNode(id="b", role="solver"),
        AgentNode(id="v", role="verifier", depends_on=("a",)),
        AgentNode(id="s", role="synthesis", depends_on=("a", "b")),
    ]
    outcome, events = _run(
        tmp_path,
        nodes,
        max_depth=3,
        solver_backend_factory=lambda i: ScriptedBackend("\\boxed{4}"),
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: PASS"),
    )
    payload = [e for e in events if e["type"] == "ProblemDecomposed"][0]["payload"]
    # The config's own mode, not a private name for this executor: a reader filtering
    # trajectories by the plan_mode they wrote in the YAML has to find them.
    assert payload["workflow_mode"] == "custom"
    assert payload["decided_by"] == "code"
    assert payload["n_nodes"] == 4
    assert payload["answer_node"] == "s"
    assert payload["answer_branch_id"] == "node-3"
    assert [(n["id"], n["role"], n["branch_id"], n["depth"]) for n in payload["nodes"]] == [
        ("a", "solver", "node-0", 1),
        ("b", "solver", "node-1", 1),
        ("v", "verifier", "node-2", 2),
        ("s", "synthesis", "node-3", 2),
    ]
    assert payload["edges"] == [["a", "v"], ["a", "s"], ["b", "s"]]
    assert payload["nodes"][0]["model"] == "m-a"
    assert payload["nodes"][0]["tools"] == ["python_code"]
    assert payload["nodes"][1]["model"] == "local"  # inherited, recorded as resolved
    # What was emitted and what the caller gets back are the same audit record (the
    # event additionally carries the store's own stamped fields).
    assert outcome.plan_audit is not None
    assert all(payload[key] == value for key, value in outcome.plan_audit.items())


def test_proposed_ids_never_reach_branch_id(tmp_path: Path) -> None:
    # Hostile ids: two that collide with the layer's own branch names, one that is a
    # path traversal. All are data; none may become a branch_id.
    nodes = [
        AgentNode(id="plan", role="solver"),
        AgentNode(id="node-0", role="solver"),
        AgentNode(id="../../x", role="solver"),
        AgentNode(id="synthesis", role="synthesis", depends_on=("plan", "node-0", "../../x")),
    ]
    outcome, events = _run(
        tmp_path,
        nodes,
        max_depth=3,
        solver_backend_factory=lambda i: ScriptedBackend("\\boxed{4}"),
    )
    assert {e["branch_id"] for e in events} == {"plan", "node-0", "node-1", "node-2", "node-3"}
    # The only events on "plan" are the layer's own; no node's work landed there.
    assert {e["type"] for e in _plan_events(events)} == {"ProblemDecomposed", "SolutionPackaged"}
    # The proposed ids survive as data in the audit, mapped to code-minted branches.
    assert [(n["id"], n["branch_id"]) for n in outcome.plan_audit["nodes"]] == [
        ("plan", "node-0"),
        ("node-0", "node-1"),
        ("../../x", "node-2"),
        ("synthesis", "node-3"),
    ]


def test_each_node_records_its_resolved_config_and_prompt(tmp_path: Path) -> None:
    nodes = [
        AgentNode(id="a", role="solver", model="m-a", system_prompt="CUSTOM", task="do a"),
        AgentNode(id="v", role="verifier", depends_on=("a",)),
    ]
    _, events = _run(
        tmp_path,
        nodes,
        seed=5,
        solver_backend_factory=lambda i: ScriptedBackend("\\boxed{4}"),
        verifier_backend_factory=lambda i: ScriptedBackend("VERDICT: PASS"),
    )
    understood = [e for e in events if e["type"] == "ProblemUnderstood"]
    assert [e["branch_id"] for e in understood] == ["node-0", "node-1"]
    agent = understood[0]["payload"]["agent"]
    assert agent == {
        "node_id": "a",
        "role": "solver",
        "depends_on": [],
        "model": "m-a",
        "system_prompt": "CUSTOM",
        # None, not []: this node never mentioned tools, so it inherits the role's
        # grant. The audit records the node's own declaration; what the grant
        # resolved to is `has_tools`, which the condition also governs.
        "tools": None,
        "has_tools": False,
        "seed": 5,
    }
    assert "do a" in understood[0]["payload"]["statement"]


def test_unset_tools_inherit_the_role_grant_and_an_empty_list_refuses(
    tmp_path: Path,
) -> None:
    """``None`` (unset) inherits; ``()`` refuses. The distinction is not cosmetic.

    With "unset" meaning "grant nothing", an author who writes a ``python_code`` arm
    and never mentions tools gets a tool-free run that still reports
    ``condition=python_code`` -- an honest-looking delta of exactly zero against the
    no_tool arm, which is the footgun the config's own fail-loud check exists for.
    """

    nodes = [
        AgentNode(id="inherits", role="solver", task="a"),
        AgentNode(id="refuses", role="solver", tools=(), task="b"),
        AgentNode(id="s", role="synthesis", depends_on=("inherits", "refuses"), tools=()),
    ]
    config = _config(
        plan_mode="static",
        agents=(AgentSpec(id="placeholder", role="solver"),),
        tools=ToolConfig(solver=("python_code",), verifier=("python_code",)),
    )
    _, events = _run(
        tmp_path,
        nodes,
        config=config,
        condition="python_code",
        max_depth=3,
        solver_backend_factory=lambda _i: ScriptedBackend("\\boxed{4}"),
    )
    grants = [
        (e["payload"]["agent"]["node_id"], e["payload"]["agent"]["has_tools"])
        for e in events
        if e["type"] == "ProblemUnderstood"
    ]
    assert grants == [("inherits", True), ("refuses", False), ("s", False)]


def test_the_condition_still_overrides_an_inherited_grant(tmp_path: Path) -> None:
    """Inheriting is not a way around the condition: no_tool grants nothing."""

    nodes = [AgentNode(id="a", role="solver", task="a")]
    config = _config(
        plan_mode="static",
        agents=(AgentSpec(id="placeholder", role="solver"),),
        tools=ToolConfig(solver=("python_code",), verifier=("python_code",)),
    )
    _, events = _run(
        tmp_path,
        nodes,
        config=config,
        condition="no_tool",
        solver_backend_factory=lambda _i: ScriptedBackend("\\boxed{4}"),
    )
    understood = [e for e in events if e["type"] == "ProblemUnderstood"]
    assert understood[0]["payload"]["agent"]["tools"] is None  # inherits...
    assert understood[0]["payload"]["agent"]["has_tools"] is False  # ...but no_tool wins
