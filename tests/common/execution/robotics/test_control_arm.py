"""Constructed OSC fixture: real Apollo Episode/tool/backend path, no simulator."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from alphaapollo.common.execution.robotics import BackendRobotEpisode
from alphaapollo.common.execution.robotics.pose import osc_action, rotation_error
from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.robotics import DirectPoseTool
from tests.common.execution.robotics.test_libero_backend import _backend, _context, _Env, _task


def _controller():
    return SimpleNamespace(
        name="OSC_POSE",
        use_delta=True,
        input_min=-1,
        input_max=1,
        output_min=np.array([-0.02] * 3 + [-0.4] * 3),
        output_max=np.array([0.02] * 3 + [0.4] * 3),
    )


class PoseEnv(_Env):
    action_dim = 7

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        controller = _controller()
        controller.control_dim = 6
        self.robots = [SimpleNamespace(controller=controller, gripper=SimpleNamespace(dof=1))]

    def _obs(self):
        return {
            **super()._obs(),
            "robot0_eef_pos": [self.steps * 0.01, 0.1, 0.2],
            "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
        }


def _request(**overrides):
    return ToolRequest(
        call_id="move",
        tool_id="control_arm",
        arguments={
            "position": [0.04, 0.1, 0.2],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            "gripper_closed": True,
            "steps": 10,
            "episode_steps_used": 0,
            "reason": "approach",
            **overrides,
        },
    )


@pytest.fixture
def pose_episode(tmp_path):
    env = PoseEnv(succeeds_after=3)
    backend = _backend(env, tmp_path / "artifacts")
    episode = BackendRobotEpisode(backend=backend, task=_task(), reset_context=_context())
    episode.reset()
    try:
        yield env, episode, DirectPoseTool(episode)
    finally:
        episode.close()


def test_real_tool_path_recomputes_scaled_action_and_stops_on_success(pose_episode):
    env, episode, tool = pose_episode
    result = tool.execute(_request(), ExecutionContext(session_id="test"))
    assert result.exit_code == 0
    assert json.loads(result.stdout)["simulator_steps_executed"] == 3
    assert json.loads(result.stdout)["stop_reason"] == "episode_terminal"
    assert episode.status().success is True
    assert [v[0] for v in env.actions] == pytest.approx([1.0, 1.0, 1.0])
    assert all(v[-1] == 1 for v in env.actions)


def test_tool_respects_remaining_budget_and_refuses_stale_replay(pose_episode):
    env, episode, tool = pose_episode
    result = tool.execute(
        _request(position=[0.02, 0.1, 0.2]), ExecutionContext(session_id="test", max_steps=2)
    )
    assert result.exit_code == 0
    assert json.loads(result.stdout)["episode_steps_used"] == 2
    assert json.loads(result.stdout)["stop_reason"] == "step_limit"
    assert json.loads(result.stdout)["command_completed"] is False
    assert [v[0] for v in env.actions] == pytest.approx([1.0, 0.5])
    stale = tool.execute(_request(), ExecutionContext(session_id="test"))
    assert stale.exit_code != 0
    assert "stale" in stale.stdout
    assert len(env.actions) == 2


@pytest.mark.parametrize(
    "overrides",
    [
        {"position": [0.051, 0.1, 0.2]},
        {"quaternion_xyzw": [0, 0, 0, 0]},
        {"steps": True},
        {"steps": 11},
        {"gripper_closed": 1},
        {"position": [True, 0, 0]},
        {"quaternion_xyzw": [0, 0, 1, 0]},
    ],
)
def test_bad_command_never_steps(pose_episode, overrides):
    env, _, tool = pose_episode
    response = tool.execute(_request(**overrides), ExecutionContext(session_id="test"))
    assert response.exit_code != 0
    assert env.actions == []


def test_incompatible_controller_never_steps(pose_episode):
    env, _, tool = pose_episode
    env.robots[0].controller.use_delta = False
    result = tool.execute(_request(), ExecutionContext(session_id="test"))
    assert result.exit_code != 0
    assert env.actions == []


def test_timeout_between_steps_returns_exact_partial_progress(pose_episode, monkeypatch):
    import alphaapollo.common.execution.tools.robotics.control_arm as module

    env, _, tool = pose_episode
    ticks = iter([0.0, 0.0, 2.0])
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    result = tool.execute(_request(), ExecutionContext(session_id="test", timeout_s=1))
    assert result.exit_code == 0
    assert json.loads(result.stdout)["simulator_steps_executed"] == 1
    assert json.loads(result.stdout)["stop_reason"] == "timeout"
    assert len(env.actions) == 1


def test_uncertain_execution_never_reports_zero_or_replays(pose_episode, monkeypatch):
    env, _, tool = pose_episode

    def broken_step(action):
        env.actions.append(action)
        raise RuntimeError("response lost after command submission")

    monkeypatch.setattr(env, "step", broken_step)
    result = tool.execute(_request(), ExecutionContext(session_id="test"))
    assert result.exit_code != 0
    payload = json.loads(result.stdout)
    assert payload["progress_uncertain"] is True
    assert "simulator_steps_executed" not in payload
    assert len(env.actions) == 1


def test_world_rotation_and_quaternion_sign_match_independent_scipy_reference():
    current = Rotation.from_euler("xyz", [0.3, -0.2, 1.1])
    delta = Rotation.from_rotvec([0.1, -0.2, 0.15])
    target = delta * current
    for sign in (1, -1):
        actual = rotation_error((sign * target.as_quat()).tolist(), current.as_quat().tolist())
        assert actual == pytest.approx(delta.as_rotvec())
    values = osc_action(
        _controller(),
        position=[0, 0, 0],
        current_position=[0, 0, 0],
        quaternion_xyzw=target.as_quat().tolist(),
        current_quaternion=current.as_quat().tolist(),
        gripper_closed=False,
    )
    assert values[3:6] == pytest.approx(delta.as_rotvec() / 0.4)
    assert values[-1] == -1


def test_configured_native_horizon_reaches_environment_factory(tmp_path):
    from alphaapollo.common.execution.robotics.backends import LiberoBackend
    from alphaapollo.common.execution.workspace import ArtifactStore
    from tests.common.execution.robotics.test_libero_backend import _Suite

    calls = []

    def factory(*args, **kwargs):
        calls.append(kwargs)
        return PoseEnv()

    backend = LiberoBackend(
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        native_horizon=2011,
        suite_loader=lambda *args: _Suite(),
        env_factory=factory,
        image_encoder=lambda image: b"png",
    )
    try:
        backend.reset(_task(), _context())
        assert calls[0]["horizon"] == 2011
    finally:
        backend.close()


@pytest.mark.parametrize("image_frame", ["upright", "libero_policy"])
def test_agent_runtime_executes_pose_tool_without_a_vla_adapter(tmp_path, image_frame):
    import base64
    import io

    from PIL import Image

    from alphaapollo.common.execution.robotics.backends import LiberoBackend
    from alphaapollo.common.execution.tools import ToolCatalog
    from alphaapollo.common.execution.workspace import ArtifactStore
    from alphaapollo.common.generation import GenerationResponse, ToolCall
    from alphaapollo.reasoning.robotics import EpisodeInteraction, RuntimeAgentEpisodeRunner
    from alphaapollo.reasoning.runtime import AlphaApolloAgentRuntime
    from tests.common.execution.robotics.test_libero_backend import _Suite

    raw = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)

    class ImagePoseEnv(PoseEnv):
        def _obs(self):
            return {
                **super()._obs(),
                "agentview_image": raw + self.steps,
                "robot0_eye_in_hand_image": raw + 100 + self.steps,
            }

    def png(image):
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="PNG")
        return buffer.getvalue()

    env = ImagePoseEnv(succeeds_after=3)
    store = ArtifactStore(tmp_path / "artifacts")
    backend = LiberoBackend(
        artifact_store=store,
        suite_loader=lambda *args: _Suite(),
        env_factory=lambda *args, **kwargs: env,
        image_encoder=png,
    )
    task, context = _task(), _context()
    reset = backend.reset(task, context)
    interaction = EpisodeInteraction(
        backend=backend,
        task=task,
        reset_context=context,
        reset=reset,
        observation=reset.observation,
        policy_horizon=20,
    )
    runner = RuntimeAgentEpisodeRunner(
        adapter=None,
        quarantine=None,
        load_artifact=store.get,
        system_prompt="Use control_arm.",
        prediction_horizon=10,
        replan_steps=5,
        max_vla_actions=25,
        tool_timeout_s=None,
        runtime_max_turns=4,
        tool_ids=("control_arm", "finish"),
        image_frame=image_frame,
    )

    class Generation:
        calls = 0

        def generate_batch(self, requests):
            assert {t["function"]["name"] for t in requests[0].tools} == {"control_arm", "finish"}
            observations = []
            for message in requests[0].messages:
                content = message.get("content")
                texts = (
                    [content]
                    if isinstance(content, str)
                    else [b.get("text", "") for b in content or () if b.get("type") == "text"]
                )
                for text in texts:
                    try:
                        payload = json.loads(text)
                    except ValueError:
                        continue
                    if isinstance(payload, dict) and "observation" in payload:
                        observations.append(payload)
            current = observations[-1]
            measured = current["observation"]["proprio"]
            assert measured["end_effector_position_m"] == pytest.approx(
                [self.calls * 0.02, 0.1, 0.2]
            )
            assert measured["end_effector_frame"] == "world"
            assert current["remaining_steps"] == 20 - self.calls * 2
            assert current["remaining_calls"] == 4 - self.calls
            blocks = [
                block
                for message in requests[0].messages
                if isinstance(message.get("content"), (list, tuple))
                for block in message["content"]
                if block.get("type") == "image_url"
            ]
            # The first pair and the newest feedback pair must both match the
            # old script pixel-for-pixel, independently for external and wrist.
            assert len(blocks) == 2 * (self.calls + 1)
            for index, block in enumerate(blocks[-2:]):
                pixels = np.asarray(
                    Image.open(
                        io.BytesIO(base64.b64decode(block["image_url"]["url"].split(",", 1)[1]))
                    )
                )
                source = raw + index * 100 + self.calls * 2
                expected = source[::-1, ::-1] if image_frame == "libero_policy" else source[::-1]
                np.testing.assert_array_equal(pixels, expected)
            steps_used = current["episode_steps_used"]
            target = list(measured["end_effector_position_m"])
            target[0] += 0.02
            self.calls += 1
            return [
                GenerationResponse(
                    request_id=request.request_id,
                    group_id=request.group_id,
                    sample_id=request.sample_id,
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="move",
                            name="control_arm",
                            arguments=json.dumps(
                                dict(
                                    _request(
                                        position=target,
                                        quaternion_xyzw=measured["end_effector_quaternion_xyzw"],
                                        steps=2,
                                        episode_steps_used=steps_used,
                                    ).arguments
                                )
                            ),
                        ),
                    ),
                )
                for request in requests
            ]

    runtime = AlphaApolloAgentRuntime(
        Generation(),
        model="fixture",
        environment_factory=runner.environment_factory,
        max_turns=4,
        tools=tuple(s.to_openai_tool() for s in ToolCatalog(runner.tool_specs()).list_specs()),
    )
    runner.bind_runtime(runtime)
    try:
        outcome = runner(interaction)
        assert interaction.success is True
        assert interaction.policy_steps == 3
        assert outcome.evidence["vla_inferences"] == []
        assert all(a.action.kind == "eef_pose" for a in interaction.actions)
    finally:
        backend.close()
