"""Compose numeric robot capabilities into an ordinary one-task Workflow."""

from __future__ import annotations

from dataclasses import dataclass

from alphacore.environments.robotics.mujoco import MujocoEpisode, MujocoScene

from alphaapollo.domains.robotics.numeric import (
    CONTROL,
    NumericObservation,
    PositionGoal,
    PositionGoalCheck,
    _NumericEnvironment,
    _NumericExecutor,
    mujoco_identity,
)
from alphaapollo.records.workflow.models import WorkflowResult
from alphaapollo.workflows import WorkflowEnvironmentBinding, WorkflowInput, run_workflow
from alphaapollo.workflows.setup.domains.admission import require_single_task


@dataclass(frozen=True, slots=True)
class MujocoRunResult:
    workflows: tuple[WorkflowResult, ...]
    observations: tuple[NumericObservation, ...]
    goal_checks: tuple[PositionGoalCheck, ...] = ()


def run_mujoco(
    config,
    *,
    task_id: str,
    instruction: str,
    scene: MujocoScene,
    goal: PositionGoal | None = None,
    max_tool_calls: int | None = None,
    control=None,
    event_observer=None,
) -> MujocoRunResult:
    """Compose numeric controls with optional caller-owned task-goal feedback.

    With no goal, finalization remains caller-judged. A supplied goal binds the
    task predicate into configuration identity; unmet final candidates yield
    non-executing policy feedback within the same owned episode and turn budget.
    Core enforces finite control bounds and the simulator-step limit. A terminal
    simulator status refuses further controls; Workflow may still request the
    model's final answer. No benchmark task or backend success is fabricated.
    MuJoCo is imported by Core only when this owned episode is initialized.
    """
    require_single_task(config)
    identity = mujoco_identity(scene, goal=goal, max_tool_calls=max_tool_calls)
    executor = _NumericExecutor(MujocoEpisode(scene), goal)
    environment = _NumericEnvironment(executor, max_tool_calls)
    binding = WorkflowEnvironmentBinding.for_environment(
        environment, tool_specs=(CONTROL,), identity=identity
    )
    results = run_workflow(
        config,
        inputs=[WorkflowInput(task_id, instruction)],
        environment_binding=binding,
        execution_control=control,
        event_observer=event_observer,
    )
    return MujocoRunResult(
        tuple(results), tuple(executor.observations), tuple(executor.goal_checks)
    )
