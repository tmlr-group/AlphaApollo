from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from alphaapollo.applications.optimization.aflow_contracts import WorkflowEvaluation
from alphaapollo.applications.optimization.aflow_serialization import (
    classify_workflow_change,
    materialize_workflow_candidate,
    workflow_to_json,
)
from alphaapollo.workflows.config import ConfigError, WorkflowConfig, parse_run_config


def _config(tmp_path: Path):  # noqa: ANN202 - compact test fixture
    return parse_run_config(
        {
            "version": 1,
            "workflow": {
                "version": 1,
                "name": "toy-workflow",
                "roles": [
                    {
                        "id": "solver",
                        "target": "solver",
                        "system_prompt": "Solve the problem.",
                        "tools": [],
                    },
                    {
                        "id": "reviewer",
                        "target": "solver",
                        "system_prompt": "Review the proposed solution.",
                        "tools": [],
                    },
                ],
                "steps": [
                    {"id": "solve", "kind": "agent", "role": "solver"},
                    {"id": "final", "kind": "agent", "role": "reviewer", "output": True},
                ],
                "entry_step": "solve",
                "transitions": [{"source": "solve", "target": "final"}],
            },
            "dataset": {"path": "tasks.jsonl"},
            "runtimes": {
                "solver": {
                    "type": "alphaapollo",
                    "options": {
                        "backend": {
                            "type": "openai_compatible",
                            "options": {
                                "base_url": "http://localhost/v1",
                                "api_key": "test",
                            },
                        },
                        "model": "test-model",
                    },
                }
            },
            "verifiers": {},
            "environment": {
                "type": "default",
                "options": {
                    "max_steps": 8,
                    "max_tool_calls": 4,
                    "tool_timeout_s": 30,
                    "execution_mode": "isolated",
                    "feedback_mode": "differentiated",
                    "enable_python_code": False,
                },
            },
            "output": {"directory": str(tmp_path / "output"), "format": "jsonl"},
        },
        base_dir=tmp_path,
    )


def _workflow_mapping(config) -> dict[str, object]:  # noqa: ANN001
    return json.loads(workflow_to_json(config.workflow))


def test_complete_workflow_json_round_trips(tmp_path: Path) -> None:
    base = _config(tmp_path)

    candidate, change = materialize_workflow_candidate(
        base,
        base.workflow,
        workflow_to_json(base.workflow).replace("Solve the problem.", "Solve carefully."),
    )

    assert isinstance(candidate.workflow, WorkflowConfig)
    assert candidate.workflow.roles[0].system_prompt == "Solve carefully."
    assert change.kind == "prompt"
    assert change.paths == ("roles[solver].system_prompt",)


def test_complete_candidate_replaces_only_workflow(tmp_path: Path) -> None:
    base = _config(tmp_path)
    raw = _workflow_mapping(base)
    raw["roles"][0]["system_prompt"] = "Use a constructive solution."

    candidate, _ = materialize_workflow_candidate(base, base.workflow, raw)

    assert candidate.dataset == base.dataset
    assert candidate.runtimes == base.runtimes
    assert candidate.verifiers == base.verifiers
    assert candidate.environment == base.environment
    assert candidate.execution == base.execution
    assert candidate.scoring == base.scoring
    assert candidate.output == base.output


def test_candidate_may_add_one_complete_apollo_step(tmp_path: Path) -> None:
    base = _config(tmp_path)
    raw = _workflow_mapping(base)
    raw["steps"].append(
        {
            "id": "review",
            "kind": "agent",
            "role": "reviewer",
            "input_template": "Improve the complete upstream answer.\n\n{previous_output}",
            "candidate_from": None,
            "output": False,
        }
    )
    raw["transitions"] = [
        {"source": "solve", "target": "review", "condition": "always", "max_iterations": None},
        {"source": "review", "target": "final", "condition": "always", "max_iterations": None},
    ]

    candidate, change = materialize_workflow_candidate(base, base.workflow, raw)

    assert [step.id for step in candidate.workflow.steps] == ["solve", "final", "review"]
    assert change.kind == "topology"
    assert "steps[review]" in change.paths


def test_candidate_rejects_change_outside_aflow_search_families(tmp_path: Path) -> None:
    base = _config(tmp_path)
    raw = _workflow_mapping(base)
    raw["roles"][0]["tools"] = ["python"]

    with pytest.raises(ConfigError, match="fixed role fields"):
        materialize_workflow_candidate(base, base.workflow, raw)


def test_candidate_rejects_role_input_template_that_policy_cannot_authorize(
    tmp_path: Path,
) -> None:
    base = _config(tmp_path)
    raw = _workflow_mapping(base)
    raw["roles"][0]["input_template"] = "Rewrite this task: {problem}"

    with pytest.raises(ConfigError, match="fixed role fields"):
        materialize_workflow_candidate(base, base.workflow, raw)


def test_candidate_rejects_role_topology_that_policy_cannot_authorize(tmp_path: Path) -> None:
    base = _config(tmp_path)
    raw = _workflow_mapping(base)
    raw["roles"][0]["id"] = "renamed-solver"
    raw["steps"][0]["role"] = "renamed-solver"

    with pytest.raises(ConfigError, match="preserve role identities"):
        materialize_workflow_candidate(base, base.workflow, raw)


def test_candidate_rejects_changes_outside_workflow_schema(tmp_path: Path) -> None:
    base = _config(tmp_path)
    raw = _workflow_mapping(base)
    raw["dataset"] = {"path": "other.jsonl"}

    with pytest.raises(ConfigError, match="unknown workflow config keys"):
        materialize_workflow_candidate(base, base.workflow, raw)


def test_candidate_rejects_multiple_semantic_modifications(tmp_path: Path) -> None:
    base = _config(tmp_path)
    raw = _workflow_mapping(base)
    raw["roles"][0]["system_prompt"] = "Use a constructive solution."
    raw["ensemble"] = {"replicas": 2, "strategy": "majority_vote", "selection_key": "exact_text"}

    with pytest.raises(ConfigError, match="exactly one semantic modification"):
        materialize_workflow_candidate(base, base.workflow, raw)


def test_candidate_rejects_no_modification(tmp_path: Path) -> None:
    base = _config(tmp_path)

    with pytest.raises(ConfigError, match="must differ"):
        classify_workflow_change(base.workflow, base.workflow)


@pytest.mark.parametrize(
    ("score", "avg_cost", "total_cost"),
    [(0.8, 0.1, 0.2), (0, 0, 0)],
)
def test_workflow_evaluation_is_finite_and_cost_bearing(
    score: float,
    avg_cost: float,
    total_cost: float,
) -> None:
    evaluation = WorkflowEvaluation("trial-000001-label", "label", score, avg_cost, total_cost)

    assert asdict(evaluation) == {
        "candidate_id": "trial-000001-label",
        "proposal_label": "label",
        "score": score,
        "avg_cost": avg_cost,
        "total_cost": total_cost,
    }


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("trial-1", "label", float("nan"), 0, 0), "score"),
        (("trial-1", "label", 1, -1, 0), "avg_cost"),
    ],
)
def test_workflow_evaluation_rejects_invalid_measurements(args, message: str) -> None:  # noqa: ANN001
    with pytest.raises(ValueError, match=message):
        WorkflowEvaluation(*args)
