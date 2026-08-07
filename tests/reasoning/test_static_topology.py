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

"""``plan_mode: static`` -- an author-written topology, from YAML to execution.

A written graph and a model-proposed plan share their DAG machinery but not their
validator or executor: ``AgentNode`` carries a role and per-node overrides that
``PlanTask`` has no notion of. What these tests pin is the config layer's parsing
and rejection, and the graph runner's own guarantees -- an audit shaped like
``dynamic``'s, and the caps appropriate to *trusted* input rather than to a
proposal.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.reasoning.eval.batch import _run_static, supported_plan_modes
from alphaapollo.reasoning.workflows.config import (
    MAX_STATIC_DEPTH,
    AgentSpec,
    WorkflowConfig,
    WorkflowConfigError,
    config_digest,
    parse_config,
)
from tests.reasoning.test_plan_modes import ScriptedBackend, _config, _view, build_store

_MINIMAL = {"version": 1, "kind": "vanilla"}


def _spec(**kwargs) -> dict:
    return {"id": "a", "role": "solver", **kwargs}


def _pipeline() -> tuple[AgentSpec, ...]:
    return (
        AgentSpec(id="algebra", role="solver", task="solve symbolically"),
        AgentSpec(id="numeric", role="solver", task="solve numerically"),
        AgentSpec(id="check", role="verifier", depends_on=("algebra", "numeric")),
        AgentSpec(id="final", role="synthesis", depends_on=("check",)),
    )


def _static_config(**kwargs) -> WorkflowConfig:
    base = _config(plan_mode="static", agents=_pipeline())
    return base if not kwargs else parse_config({**_MINIMAL, **kwargs})


# ------------------------------------------------------------------ config parsing


def test_agents_parse_from_a_yaml_style_mapping() -> None:
    config = parse_config(
        {
            **_MINIMAL,
            "plan_mode": "static",
            "agents": [
                {"id": "draft", "role": "solver", "task": "attempt it"},
                {"id": "check", "role": "verifier", "depends_on": ["draft"]},
            ],
        }
    )
    assert [a.id for a in config.agents] == ["draft", "check"]
    assert config.agents[1].depends_on == ("check",)[:0] + ("draft",)
    assert config.agents[0].model is None  # unset inherits the role config


def test_per_node_overrides_survive_parsing() -> None:
    config = parse_config(
        {
            **_MINIMAL,
            "plan_mode": "static",
            "agents": [
                {
                    "id": "coder",
                    "role": "solver",
                    "model": "qwen3coder",
                    "system_prompt": "you write code",
                    "tools": ["python_code"],
                }
            ],
        }
    )
    node = config.agents[0]
    assert node.model == "qwen3coder"
    assert node.system_prompt == "you write code"
    assert node.tools == ("python_code",)


@pytest.mark.parametrize(
    "agents",
    [
        [{"id": "", "role": "solver"}],  # empty id
        [{"id": "a", "role": "oracle"}],  # unknown role
        [{"id": "a", "role": "solver", "tools": ["rm_rf"]}],  # unknown tool
        [{"id": "a", "role": "solver", "depends_on": [""]}],  # blank edge
        [{"id": "a", "role": "solver", "colour": "red"}],  # unknown key
        {"a": {"role": "solver"}},  # a Mapping must not set the node count
        5,  # non-iterable
    ],
)
def test_malformed_agents_are_rejected_at_config_time(agents) -> None:
    with pytest.raises(WorkflowConfigError):
        parse_config({**_MINIMAL, "plan_mode": "static", "agents": agents})


def test_static_without_agents_is_a_config_error() -> None:
    with pytest.raises(WorkflowConfigError, match="requires a non-empty"):
        parse_config({**_MINIMAL, "plan_mode": "static"})


def test_agents_under_another_mode_are_a_config_error() -> None:
    """A written topology that would never run is a mistake, not a harmless default."""

    with pytest.raises(WorkflowConfigError, match="would never run"):
        parse_config({**_MINIMAL, "plan_mode": "consensus", "agents": [_spec()]})


def test_too_many_nodes_are_rejected() -> None:
    with pytest.raises(WorkflowConfigError, match="must not exceed"):
        parse_config(
            {
                **_MINIMAL,
                "plan_mode": "static",
                "agents": [{"id": f"n{i}", "role": "solver"} for i in range(40)],
            }
        )


# ---------------------------------------------------------------------- the digest


def test_agents_change_the_digest_under_static() -> None:
    """The written topology IS the experiment: two graphs are two experiments."""

    one = parse_config(
        {**_MINIMAL, "plan_mode": "static", "agents": [{"id": "a", "role": "solver"}]}
    )
    two = parse_config(
        {
            **_MINIMAL,
            "plan_mode": "static",
            "agents": [
                {"id": "a", "role": "solver"},
                {"id": "b", "role": "verifier", "depends_on": ["a"]},
            ],
        }
    )
    assert config_digest(one) != config_digest(two)


def test_adding_the_agents_field_did_not_move_the_vanilla_digest() -> None:
    """Completed pre-A4 runs must keep resuming."""

    assert config_digest(WorkflowConfig()) == "3e40cafa800c0af4"


# ------------------------------------------------------------------------ the seam


def test_static_is_wired_into_the_runner_table() -> None:
    assert "static" in supported_plan_modes()


# ----------------------------------------------------------------------- execution


def _run(tmp_path: Path, config: WorkflowConfig, answer: str = "\\boxed{4}"):
    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    try:
        return _run_static(
            config,
            _view(),
            condition="no_tool",
            session_id="p0",
            store=store,
            seed=0,
            solver_backend_factory=lambda _i: ScriptedBackend(answer),
            verifier_backend_factory=lambda _i: ScriptedBackend("VERDICT: PASS"),
        )
    finally:
        store.close()


def test_written_pipeline_runs_every_node_in_dependency_order(tmp_path: Path) -> None:
    outcome = _run(tmp_path, _config(plan_mode="static", agents=_pipeline()))
    assert len(outcome.branch_results) == 4

    events = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    starts = [e["branch_id"] for e in events if e["type"] == "ProblemUnderstood"]
    assert starts == ["node-0", "node-1", "node-2", "node-3"]
    # Code mints the branch ids; the author's names live in the audit record only.
    assert not any(e["branch_id"] in {"algebra", "check", "final"} for e in events)


def test_the_verifier_node_does_not_supply_the_run_answer(tmp_path: Path) -> None:
    """A verifier is a checking node, so the sink -- not the last verdict -- answers."""

    outcome = _run(tmp_path, _config(plan_mode="static", agents=_pipeline()))
    decisions = [
        json.loads(line)
        for line in (tmp_path / "t.jsonl").read_text().splitlines()
        if json.loads(line)["type"] == "ProblemDecomposed"
    ]
    payload = decisions[0]["payload"]
    assert payload["answer_node"] == "final"
    assert payload["answer_branch_id"] == "node-3"
    roles = {n["id"]: n["role"] for n in payload["nodes"]}
    assert roles["check"] == "verifier"
    assert outcome.final_answer == "4"


def test_audit_records_the_written_graph_before_it_runs(tmp_path: Path) -> None:
    _run(tmp_path, _config(plan_mode="static", agents=_pipeline()))
    lines = (tmp_path / "t.jsonl").read_text().splitlines()
    types = [json.loads(line)["type"] for line in lines]
    # The structural record precedes every node's first event.
    assert types.index("ProblemDecomposed") < types.index("ProblemUnderstood")

    payload = json.loads(lines[types.index("ProblemDecomposed")])["payload"]
    edges = {n["id"]: n["depends_on"] for n in payload["nodes"]}
    assert edges == {
        "algebra": [],
        "numeric": [],
        "check": ["algebra", "numeric"],
        "final": ["check"],
    }


def test_a_written_graph_is_not_throttled_by_the_dynamic_proposal_caps(
    tmp_path: Path,
) -> None:
    """The dynamic caps bound what an untrusted model may PROPOSE.

    An author's four-stage pipeline is deeper than the default ``dynamic_max_depth``
    of 2, and must still run: throttling trusted input to the proposal budget would
    reject a sensible pipeline because a model is not allowed to invent one.
    """

    config = _config(plan_mode="static", agents=_pipeline(), dynamic_max_depth=2)
    outcome = _run(tmp_path, config)
    assert len(outcome.branch_results) == 4


def test_a_cyclic_written_graph_is_still_rejected(tmp_path: Path) -> None:
    """Trusted does not mean unchecked: the graph must remain a DAG."""

    cyclic = (
        AgentSpec(id="a", role="solver", depends_on=("b",)),
        AgentSpec(id="b", role="solver", depends_on=("a",)),
    )
    with pytest.raises(ValueError, match="cycle"):
        _run(tmp_path, _config(plan_mode="static", agents=cyclic))


def test_a_graph_deeper_than_the_static_ceiling_is_rejected(tmp_path: Path) -> None:
    chain = tuple(
        AgentSpec(
            id=f"n{i}",
            role="solver",
            depends_on=() if i == 0 else (f"n{i - 1}",),
        )
        for i in range(MAX_STATIC_DEPTH + 2)
    )
    with pytest.raises(ValueError, match="depth"):
        _run(tmp_path, _config(plan_mode="static", agents=chain))


# ------------------------------------------------- eval-layer accounting (review B1/B2)


def _metrics_for(tmp_path: Path, agents, *, answer="\\boxed{2}", verdict="VERDICT: FAIL nope"):
    from alphaapollo.reasoning.eval.batch import _metrics

    store = build_store(tmp_path / "t.jsonl", tmp_path / "art")
    try:
        outcome = _run_static(
            _config(plan_mode="static", agents=agents),
            _view(),
            condition="no_tool",
            session_id="p0",
            store=store,
            seed=0,
            solver_backend_factory=lambda _i: ScriptedBackend(answer),
            verifier_backend_factory=lambda _i: ScriptedBackend(verdict),
        )
    finally:
        store.close()
    return outcome, _metrics(outcome)


def test_the_synthesis_node_is_billed_once_not_twice(tmp_path: Path) -> None:
    """For template/dynamic the synthesis step is a separate run; for a graph it is
    one of the nodes, so ``synthesis_result`` aliases an entry of ``branch_results``.
    Billing both would inflate every static run's cost -- silently, in the exact
    token column the paired comparison reads."""

    agents = (
        AgentSpec(id="a", role="solver"),
        AgentSpec(id="b", role="solver"),
        AgentSpec(id="s", role="synthesis", depends_on=("a", "b")),
    )
    outcome, metrics = _metrics_for(tmp_path, agents)
    assert outcome.synthesis_result is outcome.branch_results[-1]  # the aliasing
    spent = sum(r.usage.prompt_tokens + r.usage.completion_tokens for r in outcome.branch_results)
    assert metrics.prompt_tokens + metrics.completion_tokens == spent
    assert metrics.n_branches == 3


def test_the_answer_node_supplies_the_reported_verdict(tmp_path: Path) -> None:
    """A graph whose sink is a plain solver has no synthesis_result and no vote.
    Falling back to branch_results[0] would report the FIRST node in topological
    order, so a verifier that FAILed the answer-producing node would vanish from the
    eval table and rounds/termination would be attributed to an unrelated node."""

    agents = (
        AgentSpec(id="a", role="solver"),
        AgentSpec(id="b", role="solver", depends_on=("a",)),
        AgentSpec(id="v", role="verifier", depends_on=("b",)),
    )
    outcome, metrics = _metrics_for(tmp_path, agents)
    answer_index = outcome.plan_audit["nodes"].index(
        next(
            n
            for n in outcome.plan_audit["nodes"]
            if n["branch_id"] == outcome.plan_audit["answer_branch_id"]
        )
    )
    answering = outcome.branch_results[answer_index]
    assert metrics.verdict == answering.verdict
    assert metrics.rounds == answering.rounds
    assert metrics.termination_reason == answering.termination_reason
    # ...and that is emphatically not node 0, which is what the bug reported.
    assert metrics.verdict != outcome.branch_results[0].verdict


def test_both_plan_branch_events_carry_the_configured_mode(tmp_path: Path) -> None:
    """A summary tagged with a private executor name is invisible to a reader
    filtering trajectories by the plan_mode they wrote in their YAML."""

    agents = (
        AgentSpec(id="a", role="solver"),
        AgentSpec(id="s", role="synthesis", depends_on=("a",)),
    )
    _metrics_for(tmp_path, agents)
    modes = {
        json.loads(line)["type"]: json.loads(line)["payload"].get("plan_mode")
        for line in (tmp_path / "t.jsonl").read_text().splitlines()
        if json.loads(line)["branch_id"] == "plan"
    }
    assert modes == {"ProblemDecomposed": "static", "SolutionPackaged": "static"}


# ------------------------------------------------- reachability (review S5) + types


def test_a_node_whose_work_reaches_nothing_is_rejected() -> None:
    """A synthesis node suspends the one-terminal rule, so terminality alone would
    let a solver run, bill a full agent turn, and be discarded in silence."""

    from alphaapollo.reasoning.workflows.graph import AgentNode, validate_graph

    orphan = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="b", role="solver"),  # feeds nothing
        AgentNode(id="s", role="synthesis", depends_on=("a",)),
    ]
    result = validate_graph(orphan, max_agents=32, max_depth=8)
    assert not result.ok
    assert "'b'" in result.errors[0] and "reaches the answer node" in result.errors[0]


def test_a_fully_disconnected_component_is_rejected() -> None:
    from alphaapollo.reasoning.workflows.graph import AgentNode, validate_graph

    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="s", role="synthesis", depends_on=("a",)),
        AgentNode(id="x", role="solver"),
        AgentNode(id="xv", role="verifier", depends_on=("x",)),
    ]
    assert not validate_graph(nodes, max_agents=32, max_depth=8).ok


def test_a_verifier_that_feeds_nothing_is_still_legitimate() -> None:
    """A verifier's product is its verdict, which the trajectory records whether or
    not a downstream node reads it -- a check that only wants to be on the record is
    a shape, not wasted work."""

    from alphaapollo.reasoning.workflows.graph import AgentNode, validate_graph

    nodes = [
        AgentNode(id="a", role="solver"),
        AgentNode(id="v", role="verifier", depends_on=("a",)),  # audit-only
        AgentNode(id="s", role="synthesis", depends_on=("a",)),
    ]
    assert validate_graph(nodes, max_agents=32, max_depth=8).ok


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "a", "role": "solver", "depends_on": 5},
        {"id": "a", "role": "solver", "tools": 5},
        {"id": "a", "role": "solver", "model": 7},
        {"id": "a", "role": "solver", "system_prompt": 7},
        {"id": "a", "role": "solver", "task": 7},
    ],
)
def test_wrongly_typed_agent_fields_fail_at_config_time(bad) -> None:
    """Not at run time: a non-string `model` would otherwise reach the runtime and
    die inside the batch's per-cell `except Exception`, turning a deterministic
    config typo into one plausible-looking error record per cell."""

    with pytest.raises(WorkflowConfigError):
        parse_config({**_MINIMAL, "plan_mode": "static", "agents": [bad]})
