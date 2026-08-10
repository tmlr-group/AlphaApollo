"""Safety and execution tests for ``workflow.mode: auto``."""

from __future__ import annotations

import json

import pytest

from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.workflows import (
    EvaluationConfig,
    RoleConfig,
    ScriptedBackend,
    ToolConfig,
    WorkflowConfig,
    WorkflowConfigError,
    WorkflowSpec,
    parse_config,
    run_auto_workflow,
    validate_plan,
)
from alphaapollo.schema import Domain, ProblemView


def _config() -> WorkflowConfig:
    return WorkflowConfig(
        workflow=WorkflowSpec(mode="auto", max_agents=4, max_depth=2),
        solver=RoleConfig(backend="fake"),
        verifier=RoleConfig(backend="fake"),
        tools=ToolConfig(solver=("python_code",), verifier=()),
        evaluation=EvaluationConfig(conditions=("no_tool",), k=1),
        max_rounds=1,
    )


def _plan(*tasks: tuple[str, str, list[str]]) -> str:
    return json.dumps(
        [
            {"id": identifier, "task": task, "depends_on": dependencies}
            for identifier, task, dependencies in tasks
        ]
    )


def test_auto_config_is_explicit_and_capped() -> None:
    config = parse_config(
        {
            "version": 1,
            "kind": "vanilla",
            "workflow": {"mode": "auto", "max_agents": 4, "max_depth": 2},
        }
    )
    assert config.workflow.mode == "auto"
    assert (config.workflow.max_agents, config.workflow.max_depth) == (4, 2)


@pytest.mark.parametrize(
    "key,value", (("max_agents", 0), ("max_agents", 33), ("max_depth", 0), ("max_depth", 9))
)
def test_auto_caps_fail_at_config_time(key: str, value: int) -> None:
    with pytest.raises(WorkflowConfigError, match=key):
        parse_config({"version": 1, "kind": "vanilla", "workflow": {"mode": "auto", key: value}})


def test_auto_rejects_preset_fields() -> None:
    with pytest.raises(WorkflowConfigError, match="only used by mode 'preset'"):
        parse_config(
            {"version": 1, "kind": "vanilla", "workflow": {"mode": "auto", "preset": "single"}}
        )


def test_validator_orders_a_valid_dag() -> None:
    result = validate_plan(
        _plan(("a", "first", []), ("b", "second", ["a"])), max_agents=4, max_depth=2
    )
    assert result.ok
    assert [task.id for task in result.tasks] == ["a", "b"]


@pytest.mark.parametrize(
    "raw,reason",
    (
        ("not json", "valid JSON"),
        ("[]", "non-empty"),
        (_plan(("a", "x", ["missing"])), "unknown id"),
        (_plan(("a", "x", ["a"])), "cycle"),
    ),
)
def test_validator_rejects_invalid_plans(raw: str, reason: str) -> None:
    result = validate_plan(raw, max_agents=4, max_depth=2)
    assert not result.ok
    assert reason in " ".join(result.errors)


def test_validator_rejects_over_cap_before_execution() -> None:
    result = validate_plan(
        _plan(("a", "x", []), ("b", "x", []), ("c", "x", [])),
        max_agents=2,
        max_depth=2,
    )
    assert not result.ok and "maximum is 2" in result.errors[0]


def test_valid_auto_plan_runs_on_the_graph_executor(tmp_path) -> None:
    plan = _plan(("solve", "solve it", []), ("check", "check it", ["solve"]))
    answers = {0: plan, 2: "\\boxed{4}", 3: "\\boxed{4}", 4: "\\boxed{4}"}
    store = build_store(tmp_path / "traj.jsonl", tmp_path / "artifacts")
    try:
        outcome = run_auto_workflow(
            _config(),
            ProblemView(statement="2+2?", domain=Domain.MATH),
            condition="no_tool",
            session_id="p0",
            store=store,
            solver_backend_factory=lambda index: ScriptedBackend(answers.get(index, plan)),
            verifier_backend_factory=lambda _index: ScriptedBackend("VERDICT: PASS"),
        )
    finally:
        store.close()
    assert outcome.plan_mode == "auto"
    assert outcome.final_answer == "4"
    assert len(outcome.branch_results) == 3  # two tasks + code-added synthesis
    assert outcome.plan_audit["outcome"] == "valid"


def test_two_invalid_proposals_fall_back_once(tmp_path) -> None:
    store = build_store(tmp_path / "traj.jsonl", tmp_path / "artifacts")
    try:
        outcome = run_auto_workflow(
            _config(),
            ProblemView(statement="2+2?", domain=Domain.MATH),
            condition="no_tool",
            session_id="p0",
            store=store,
            solver_backend_factory=lambda index: ScriptedBackend(
                "not json" if index < 2 else "\\boxed{4}"
            ),
            verifier_backend_factory=lambda _index: ScriptedBackend("VERDICT: PASS"),
        )
    finally:
        store.close()
    assert outcome.final_answer == "4"
    assert len(outcome.planner_results) == 2
    assert len(outcome.branch_results) == 1
    assert outcome.plan_audit["outcome"] == "fallback"
