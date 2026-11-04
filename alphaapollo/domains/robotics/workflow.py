"""Project a Core MuJoCo episode into an ordinary one-task Workflow."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace

from alphacore.environments.robotics.mujoco import MujocoEpisode, MujocoScene
from alphacore.environments.robotics.schemas import (
    PublicRobotResetResult,
    PublicRobotTransition,
    RobotAction,
)
from alphacore.execution.tools.base import ToolError, ToolResponse, ToolSpec
from alphacore.execution.tools.registry import ToolCatalog

from alphaapollo.common.environment.default import DefaultEnvironment, ExecutorToolBridge
from alphaapollo.domains._workflow import require_single_task
from alphaapollo.workflows import WorkflowEnvironmentBinding, WorkflowInput, run_workflow
from alphaapollo.workflows.records import WorkflowResult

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
class MujocoRunResult:
    workflows: tuple[WorkflowResult, ...]
    observations: tuple[NumericObservation, ...]


def mujoco_identity(scene: MujocoScene) -> dict:
    """Config attribution binds the complete self-contained scene and reset bounds."""
    if not isinstance(scene, MujocoScene):
        raise TypeError("scene must be Core MujocoScene")
    return {
        "kind": "numeric_mujoco",
        "xml_sha256": scene.sha256,
        "end_effector_body": scene.end_effector_body,
        "initial_qpos": list(scene.initial_qpos),
        "steps_per_action": scene.steps_per_action,
        "max_simulator_steps": scene.max_simulator_steps,
    }


class _NumericExecutor:
    def __init__(self, episode):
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
        self.observations.append(record)
        return json.dumps(asdict(record), allow_nan=False)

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


class _NumericEnvironment(DefaultEnvironment):
    def __init__(self, executor):
        super().__init__(
            tool_bridge=ExecutorToolBridge(executor, allowed_tool_ids=(CONTROL.tool_id,))
        )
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
    config, *, task_id: str, instruction: str, scene: MujocoScene, control=None, event_observer=None
) -> MujocoRunResult:
    """Compose numeric MuJoCo controls; the caller judges task success from evidence.

    Core enforces finite control bounds and the simulator-step limit. A terminal
    simulator status refuses further controls; Workflow may still request the
    model's final answer. No benchmark task or backend success is fabricated.
    MuJoCo is imported by Core only when this owned episode is initialized.
    """
    require_single_task(config)
    identity = mujoco_identity(scene)
    executor = _NumericExecutor(MujocoEpisode(scene))
    environment = _NumericEnvironment(executor)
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
    return MujocoRunResult(tuple(results), tuple(executor.observations))
