"""One constructed native episode shared by direct EEF and learned-policy tools."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from alphaapollo.common.execution.robotics import PublicRobotObservation
from alphaapollo.common.execution.robotics.backends import LiberoBackend
from alphaapollo.common.execution.tools import ToolCatalog
from alphaapollo.common.execution.tools.robotics import PRIMITIVE_ACTION_LAYOUT
from alphaapollo.common.execution.tools.robotics.vla import VLAResult
from alphaapollo.common.execution.workspace import ArtifactStore
from alphaapollo.common.generation import GenerationResponse, ToolCall
from alphaapollo.reasoning.robotics import EpisodeInteraction, RuntimeAgentEpisodeRunner
from alphaapollo.reasoning.runtime import AlphaApolloAgentRuntime
from tests.common.execution.robotics.test_control_arm import PoseEnv
from tests.common.execution.robotics.test_libero_backend import _action, _context, _Suite, _task


class _ImagePoseEnv(PoseEnv):
    oracle_checks = 0

    def _obs(self):
        raw = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        return {
            **super()._obs(),
            "agentview_image": raw + self.steps,
            "robot0_eye_in_hand_image": raw + 100 + self.steps,
        }

    def check_success(self):
        self.oracle_checks += 1
        return super().check_success()


def _png(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def _latest_public_observation(request):
    observations = []
    for message in request.messages:
        content = message.get("content")
        texts = (
            [content]
            if isinstance(content, str)
            else [block.get("text", "") for block in content or () if block.get("type") == "text"]
        )
        for text in texts:
            try:
                payload = json.loads(text)
            except ValueError:
                continue
            if isinstance(payload, dict) and "observation" in payload:
                observations.append(payload)
    return observations[-1]


class _ScriptedPlanner:
    """Decisions receive only the same public messages a model receives."""

    def __init__(self, instruction, decisions):
        self.instruction = instruction
        self.decisions = iter(decisions)
        self.observations = []
        self.last_direct_arguments = None

    def generate_batch(self, requests):
        assert len(requests) == 1
        request = requests[0]
        assert {tool["function"]["name"] for tool in request.tools} == {
            "control_arm",
            "vla_act",
            "view_env_state",
        }
        current = _latest_public_observation(request)
        self.observations.append(current)
        tool, steps = next(self.decisions)
        if tool == "vla_act":
            arguments = {"instruction": self.instruction, "max_actions": steps}
        elif tool == "view_env_state":
            arguments = {}
        elif tool == "stale_direct":
            tool = "control_arm"
            arguments = dict(self.last_direct_arguments)
        else:
            measured = current["observation"]["proprio"]
            target = list(measured["end_effector_position_m"])
            target[0] += 0.02
            arguments = {
                "position": target,
                "quaternion_xyzw": measured["end_effector_quaternion_xyzw"],
                "gripper_closed": True,
                "steps": steps,
                "episode_steps_used": current["episode_steps_used"],
                "reason": "approach from the latest observed EEF pose",
            }
            self.last_direct_arguments = dict(arguments)
        return [
            GenerationResponse(
                request_id=request.request_id,
                group_id=request.group_id,
                sample_id=request.sample_id,
                content="",
                tool_calls=(
                    ToolCall(
                        id=f"action-{len(self.observations)}",
                        name=tool,
                        arguments=json.dumps(arguments),
                    ),
                ),
            )
        ]


class _NativeChunkAdapter:
    action_layout = PRIMITIVE_ACTION_LAYOUT

    def __init__(self):
        self.calls = []

    def infer(self, *, observation, prompt):
        assert isinstance(observation, PublicRobotObservation)
        self.calls.append((observation, prompt))
        return VLAResult(
            actions=tuple(_action() for _ in range(5)),
            provider="constructed-native-chunk",
            model="fixture",
        )


def _run_hybrid(tmp_path, *, horizon, succeeds_after, decisions):
    env = _ImagePoseEnv(succeeds_after=succeeds_after)
    store = ArtifactStore(tmp_path / "artifacts")
    backend = LiberoBackend(
        artifact_store=store,
        suite_loader=lambda *args: _Suite(),
        env_factory=lambda *args, **kwargs: env,
        image_encoder=_png,
    )
    task, context = _task(), _context()
    reset = backend.reset(task, context)
    interaction = EpisodeInteraction(
        backend=backend,
        task=task,
        reset_context=context,
        reset=reset,
        observation=reset.observation,
        policy_horizon=horizon,
    )
    adapter = _NativeChunkAdapter()
    planner = _ScriptedPlanner(task.instruction, decisions)
    runner = RuntimeAgentEpisodeRunner(
        adapter=adapter,
        quarantine=lambda error: pytest.fail(f"unexpected VLA quarantine: {error}"),
        load_artifact=store.get,
        system_prompt="Choose either direct EEF control or the VLA on this same episode.",
        prediction_horizon=5,
        replan_steps=4,
        max_vla_actions=5,
        tool_timeout_s=None,
        runtime_max_turns=8,
        tool_ids=("control_arm", "vla_act", "view_env_state"),
        image_frame="libero_policy",
    )
    runtime = AlphaApolloAgentRuntime(
        planner,
        model="constructed-planner",
        environment_factory=runner.environment_factory,
        max_turns=8,
        tools=tuple(
            spec.to_openai_tool() for spec in ToolCatalog(runner.tool_specs()).list_specs()
        ),
    )
    runner.bind_runtime(runtime)
    try:
        outcome = runner(interaction)
        return env, interaction, planner, adapter, outcome
    finally:
        backend.close()


def test_one_episode_switches_direct_vla_direct_and_rejects_stale_pose(tmp_path):
    env, interaction, planner, adapter, outcome = _run_hybrid(
        tmp_path,
        horizon=8,
        succeeds_after=7,
        decisions=[
            ("control_arm", 2),
            ("vla_act", 3),
            ("view_env_state", 0),
            ("stale_direct", 0),
            ("control_arm", 10),
        ],
    )
    assert env.reset_calls == 1
    assert env.oracle_checks > 0
    assert len(env.actions) == interaction.policy_steps == 7
    assert interaction.success is True
    assert [item.action.kind for item in interaction.actions] == [
        "eef_pose",
        "eef_pose",
        "continuous",
        "continuous",
        "continuous",
        "eef_pose",
        "eef_pose",
    ]
    assert [obs["episode_steps_used"] for obs in planner.observations] == [0, 2, 5, 5, 5]
    assert [obs["remaining_steps"] for obs in planner.observations] == [8, 6, 3, 3, 3]
    assert planner.observations[3]["tool"]["tool_id"] == "view_env_state"
    assert "stale" in planner.observations[-1]["tool"]["error"]
    assert planner.observations[-1]["tool"]["isError"] is True
    for obs in planner.observations:
        assert obs["observation"]["proprio"]["end_effector_position_m"][0] == pytest.approx(
            obs["episode_steps_used"] * 0.01
        )
    assert len(adapter.calls) == 1
    observation, prompt = adapter.calls[0]
    assert observation.proprioception.end_effector_position_m[0] == pytest.approx(0.02)
    assert prompt == planner.instruction
    evidence = outcome.evidence["vla_inferences"]
    assert len(evidence) == 1
    assert evidence[0]["native_action_count"] == 5
    assert evidence[0]["exposed_action_count"] == 3


def test_vla_uses_only_budget_remaining_after_direct_steps(tmp_path):
    env, interaction, planner, adapter, outcome = _run_hybrid(
        tmp_path,
        horizon=6,
        succeeds_after=None,
        decisions=[("control_arm", 4), ("vla_act", 5)],
    )
    assert env.reset_calls == 1
    assert len(env.actions) == interaction.policy_steps == 6
    assert interaction.success is False
    assert interaction.remaining_policy_steps == 0
    assert [obs["episode_steps_used"] for obs in planner.observations] == [0, 4]
    assert planner.observations[-1]["remaining_steps"] == 2
    assert len(adapter.calls) == 1
    evidence = outcome.evidence["vla_inferences"][0]
    assert evidence["native_action_count"] == 5
    assert evidence["exposed_action_count"] == 2
    assert evidence["remaining_policy_steps"] == 2
