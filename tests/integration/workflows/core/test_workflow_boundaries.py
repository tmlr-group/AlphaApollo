from __future__ import annotations

import pytest

from alphaapollo.records.workflow.checkpoints import IncrementalWorkflowRecorder
from alphaapollo.records.workflow.storage import agent_trajectory_record
from alphaapollo.workflows import Workflow, WorkflowPlan
from alphaapollo.workflows.config import parse_workflow_config
from alphaapollo.workflows.data import IncrementalWorkflowRecorder as DataRecorder
from alphaapollo.workflows.data import agent_trajectory_record as data_trajectory_record
from alphaapollo.workflows.graph import condition_matches, select_transition


def _config():
    return parse_workflow_config(
        {
            "version": 1,
            "name": "boundary-test",
            "roles": [
                {
                    "id": "solver",
                    "target": "primary",
                    "system_prompt": "Solve the public problem.",
                }
            ],
            "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
            "entry_step": "solve",
        }
    )


@pytest.mark.parametrize(
    ("condition", "outcome", "expected"),
    [
        ("always", "agent", True),
        ("passed", "pass", True),
        ("failed", "pass", False),
        ("not_passed", "inconclusive", True),
    ],
)
def test_graph_condition_semantics_are_typed_and_shared(
    condition: str,
    outcome: str,
    expected: bool,
) -> None:
    assert condition_matches(condition, outcome) is expected


def test_graph_transition_selection_shares_order_and_budget_rules() -> None:
    class Transition:
        def __init__(self, condition: str, target: str, max_iterations: int | None = None):
            self.condition = condition
            self.target = target
            self.max_iterations = max_iterations

    routes = (
        (0, Transition("failed", "retry", max_iterations=1)),
        (1, Transition("not_passed", "fallback")),
    )

    assert select_transition(routes, {}, "fail")[1].target == "retry"
    assert select_transition(routes, {0: 1}, "fail")[1].target == "fallback"


def test_workflow_plan_owns_topology_and_workflow_is_legacy_alias() -> None:
    plan = WorkflowPlan.from_config(_config())

    assert Workflow is WorkflowPlan
    assert isinstance(plan, Workflow)
    assert plan.entry_step == "solve"
    assert plan.output_step_id == "solve"


def test_data_persistence_names_remain_compatibility_facades() -> None:
    assert DataRecorder is IncrementalWorkflowRecorder
    assert data_trajectory_record is agent_trajectory_record
