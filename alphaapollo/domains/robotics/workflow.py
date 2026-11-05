"""Project a Core MuJoCo episode into an ordinary one-task Workflow."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace

from alphacore.environments.robotics.mujoco import MujocoEpisode, MujocoScene
from alphacore.environments.robotics.schemas import (
    PublicRobotResetResult,
    PublicRobotTransition,
    RobotAction,
)
from alphacore.execution.tools.base import ToolError, ToolResponse, ToolSpec
from alphacore.execution.tools.registry import ToolCatalog

from alphaapollo.domains._workflow import require_single_task
from alphaapollo.records.workflow import WorkflowResult
from alphaapollo.tool_execution.environments.default import (
    DefaultEnvironment,
    ExecutorToolBridge,
    ToolBridgeResult,
)
from alphaapollo.workflows import WorkflowEnvironmentBinding, WorkflowInput, run_workflow

CONTROL = ToolSpec(
    "mujoco_control",
    "Apply actuator controls in the scene's declared order and units.",
    {
        "type": "object",
        "properties": {
            "controls": {
                "type": "array",
                "minItems": 1,
                "maxItems": 64,
                "items": {"type": "number"},
            }
        },
        "required": ["controls"],
        "additionalProperties": False,
    },
)


@dataclass(frozen=True, slots=True)
class NumericObservation:
    """Selected world-frame numeric evidence; no image handles or benchmark labels."""

    position_m: tuple[float, float, float]
    timestamp: str
    simulator_steps_executed: int
    episode_steps_used: int
    terminated: bool
    truncated: bool
    success: bool | None
    termination_reason: str | None


@dataclass(frozen=True, slots=True)
class PositionGoalCheck:
    """Caller task evidence, distinct from a simulator's success/status contract."""

    axis: str
    target_m: float
    tolerance_m: float
    observed_m: float
    residual_m: float
    within_tolerance: bool


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


@dataclass(frozen=True, slots=True)
class PositionGoal:
    """An optional public position predicate over the selected body's world frame."""

    axis: str
    target_m: float
    tolerance_m: float

    def __post_init__(self):
        if self.axis not in ("x", "y", "z"):
            raise ValueError("axis must be x, y or z")
        for name in ("target_m", "tolerance_m"):
            object.__setattr__(self, name, _finite_number(getattr(self, name), name))
        if self.tolerance_m <= 0:
            raise ValueError("tolerance_m must be positive")

    def evaluate(self, observation: NumericObservation) -> PositionGoalCheck:
        if not isinstance(observation, NumericObservation):
            raise TypeError("goal requires NumericObservation")
        value = _finite_number(
            observation.position_m[("x", "y", "z").index(self.axis)], "selected position"
        )
        residual = value - self.target_m
        if not math.isfinite(residual):
            raise ValueError("position residual must be finite")
        return PositionGoalCheck(
            self.axis,
            self.target_m,
            self.tolerance_m,
            float(value),
            residual,
            abs(residual) <= self.tolerance_m,
        )


@dataclass(frozen=True, slots=True)
class MujocoRunResult:
    workflows: tuple[WorkflowResult, ...]
    observations: tuple[NumericObservation, ...]
    goal_checks: tuple[PositionGoalCheck, ...] = ()


def mujoco_identity(
    scene: MujocoScene, *, goal: PositionGoal | None = None, max_tool_calls: int | None = None
) -> dict:
    """Config attribution binds the complete self-contained scene and reset bounds."""
    if not isinstance(scene, MujocoScene):
        raise TypeError("scene must be Core MujocoScene")
    if goal is not None and not isinstance(goal, PositionGoal):
        raise TypeError("goal must be PositionGoal")
    if max_tool_calls is not None and (
        isinstance(max_tool_calls, bool)
        or not isinstance(max_tool_calls, int)
        or max_tool_calls < 1
    ):
        raise ValueError("max_tool_calls must be a positive integer")
    identity = {
        "kind": "numeric_mujoco",
        "xml_sha256": scene.sha256,
        "end_effector_body": scene.end_effector_body,
        "initial_qpos": list(scene.initial_qpos),
        "steps_per_action": scene.steps_per_action,
        "max_simulator_steps": scene.max_simulator_steps,
    }
    if goal is not None:
        identity["task_goal"] = {"kind": "position_goal_v1", **asdict(goal)}
    if max_tool_calls is not None:
        identity["max_tool_calls"] = max_tool_calls
    return identity


class _NumericExecutor:
    def __init__(self, episode, goal=None):
        self.goal = goal
        self.goal_checks = []
        self.episode = episode
        self.catalog = ToolCatalog((CONTROL,))
        self.observations = []

    def retain(self, observation, status, delta):
        state = observation.proprioception
        if state is None or state.end_effector_position_m is None:
            raise ValueError("numeric scene must publish its selected body position")
        previous = self.observations[-1].episode_steps_used if self.observations else 0
        if status.episode_steps_used != previous + delta:
            raise ValueError("episode cumulative steps disagree with the actual transition delta")
        record = NumericObservation(
            tuple(state.end_effector_position_m),
            observation.observation_timestamp,
            delta,
            status.episode_steps_used,
            status.terminated,
            status.truncated,
            status.success,
            status.termination_reason,
        )
        payload = asdict(record)
        check = self.goal.evaluate(record) if self.goal is not None else None
        if check is not None:
            payload["task_goal"] = asdict(check)
        text = json.dumps(payload, allow_nan=False)
        self.observations.append(record)
        if check is not None:
            self.goal_checks.append(check)
        return text

    def preflight(self, request, context):
        del context
        if self.episode.status().done:
            return ToolError(
                "policy",
                "episode_done",
                "Episode is terminal; no action dispatched.",
                request.call_id,
                request.tool_id,
            )
        return None

    def execute(self, request, context):
        del context
        if request.tool_id != CONTROL.tool_id:
            raise ValueError("numeric scene admits only mujoco_control")
        result = self.episode.execute(RobotAction(request.tool_id, dict(request.arguments)))
        if not isinstance(result, PublicRobotTransition):
            raise TypeError("episode must return PublicRobotTransition")
        text = self.retain(result.observation, result.status, result.simulator_steps_executed)
        return ToolResponse(request.call_id, request.tool_id, stdout=text, stdout_format="json")

    def close(self):
        self.episode.close()


class _NumericBridge(ExecutorToolBridge):
    """Reject an unmet task's final candidate without executing another action."""

    def __init__(self, executor, max_tool_calls):
        super().__init__(
            executor, allowed_tool_ids=(CONTROL.tool_id,), max_tool_calls=max_tool_calls
        )
        self.numeric_executor = executor

    def dispatch(self, action, context):
        result = super().dispatch(action, context)
        if result.model_output is not None and self.numeric_executor.goal is not None:
            check = self.numeric_executor.goal_checks[-1]
            if not check.within_tolerance:
                return ToolBridgeResult(
                    refusal_code="goal_not_met",
                    refusal_message=json.dumps(
                        {
                            "task_goal": asdict(check),
                            "instruction": (
                                "Task goal is not met. Continue using the actual numeric evidence "
                                "within the remaining call and turn budgets."
                            ),
                        },
                        allow_nan=False,
                    ),
                )
        return result


class _NumericEnvironment(DefaultEnvironment):
    def __init__(self, executor, max_tool_calls=None):
        super().__init__(tool_bridge=_NumericBridge(executor, max_tool_calls))
        self.executor = executor

    def init(self, context):
        initial = super().init(context)
        reset = self.executor.episode.reset()
        if not isinstance(reset, PublicRobotResetResult):
            raise TypeError("episode must return PublicRobotResetResult")
        text = self.executor.retain(reset.observation, reset.status, 0)
        return replace(
            initial, observation=initial.observation + "\nInitial numeric observation: " + text
        )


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
