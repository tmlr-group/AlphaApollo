"""CPU contract tests for the native RPC boundary, not Isaac Sim validation."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import (
    ROBODOJO_POLICY_CONFIG,
    RoboDojoOpenPIAdapter,
)
from alphaapollo.domains.robotics.runtime import (
    BackendRobotEpisode,
    EpisodeResetContext,
    RobotAction,
    RobotTask,
)
from alphaapollo.domains.robotics.runtime.backends.robodojo import (
    ROBODOJO_REVISION,
    RoboDojoBackend,
)
from alphaapollo.domains.robotics.tools.control_arm import DirectPoseTool, control_arm_spec
from alphaapollo.tool_execution.tools import ExecutionContext, ToolCatalog, ToolRequest
from alphaapollo.tool_execution.workspace import ArtifactStore


class NativeRPC:
    def __init__(self):
        self.calls, self.actions = [], []
        self.tick = 0
        self.closed = False
        self.bad_ack = False
        self.fail_step = False
        self.positions = [[0.0, 0.0, 0.2], [0.3, 0.0, 0.2]]

    def request(self, op, **kwargs):
        self.calls.append((op, kwargs))
        if op == "metadata":
            return dict(
                simulator="RoboDojo",
                robot_adapter="dual_arx_x5",
                action_dim=14,
                action_horizon=50,
                frame="environment_origin",
                task="build_tower",
                gripper_semantics="continuous_0_closed_1_open",
            )
        if op == "reset":
            assert kwargs["seed"] == 3
            return dict(
                episode_id="native",
                step_id=0,
                instruction="build the tower",
                metadata=dict(eval_seed=7, layout_id=3),
            )
        assert kwargs["episode_id"] == "native" and kwargs["step_id"] == self.tick
        if op == "teacher_observation":
            image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
            return dict(
                states=np.arange(14, dtype=float) / 20,
                eef_positions=np.asarray(self.positions),
                eef_quaternions_wxyz=np.asarray([[1, 0, 0, 0], [1, 0, 0, 0]]),
                cam_high=image,
                cam_left_wrist=image + 20,
                cam_right_wrist=image + 40,
                instruction="build the tower",
                private_goal="must not leak",
            )
        if op == "eef_joint_target":
            for target in kwargs["targets"].values():
                assert target["quaternion_wxyz"] == [1, 0, 0, 0]
            return dict(physical_steps=0, action=[0.0] * 14)
        if op == "chunk_step":
            self.actions.extend(kwargs["actions"])
            self.tick += 1
            if self.fail_step:
                raise TimeoutError("ACK lost after motion")
            done = self.tick == 3
            return dict(
                episode_id="native",
                step_id=self.tick + int(self.bad_ack),
                steps=[
                    dict(
                        valid=True,
                        executed_action=np.asarray(kwargs["actions"][0], dtype=np.float32),
                        step_id=self.tick,
                        terminated=done,
                        truncated=False,
                        success=done,
                    )
                ],
            )
        if op == "finish_pilot":
            return {}
        raise AssertionError(op)

    def close(self):
        self.closed = True


def task():
    return RobotTask(
        "tower-3", "robodojo", "build the tower", ROBODOJO_REVISION, {"native_task": "build_tower"}
    )


@pytest.fixture
def setup(tmp_path):
    rpc = NativeRPC()
    store = ArtifactStore(tmp_path / "artifacts")
    backend = RoboDojoBackend(client=rpc, artifact_store=store)
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    yield SimpleNamespace(rpc=rpc, backend=backend, episode=episode, store=store)
    episode.close()


def targets():
    return {
        name: dict(position=p, quaternion_xyzw=[0, 0, 0, 1], gripper_closed=True)
        for name, p in (("left", [0.01, 0, 0.2]), ("right", [0.31, 0, 0.2]))
    }


def test_dual_observation_and_control_preserve_identity_and_native_step_counts(setup):
    observation = setup.episode.observe()
    assert observation.observation_timestamp
    assert observation.observation_timestamp == setup.backend.observe().timestamp
    assert set(observation.arms) == {"left", "right"}
    assert observation.proprioception is None
    assert observation.arms["right"].gripper_opening == 0.65
    assert observation.arms["left"].end_effector_frame == "environment_origin"
    assert [v.name for v in observation.rgb_views] == [
        "fixed_camera",
        "left_wrist_camera",
        "right_wrist_camera",
    ]
    assert "private_goal" not in repr(observation)
    assert setup.episode.status().success is None
    before = len(setup.rpc.calls)
    setup.episode.observe()
    assert len(setup.rpc.calls) == before
    spec = control_arm_spec(("left", "right"))
    ToolCatalog((spec,))
    request = ToolRequest(
        "move",
        "control_arm",
        dict(targets=targets(), steps=10, episode_steps_used=0, reason="approach with both arms"),
    )
    result = DirectPoseTool(setup.episode).execute(request, ExecutionContext(session_id="test"))
    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["simulator_steps_executed"] == 3
    assert setup.episode.status().success is True
    assert len(setup.rpc.actions) == 3
    assert sum(op == "eef_joint_target" for op, _ in setup.rpc.calls) == 3


@pytest.mark.parametrize("change", ["missing_arm", "far_target", "non_unit", "stale"])
def test_invalid_dual_tool_command_never_calls_worker(setup, change):
    values = targets()
    step = 0
    if change == "missing_arm":
        values.pop("right")
    if change == "far_target":
        values["left"]["position"][0] = 1
    if change == "non_unit":
        values["left"]["quaternion_xyzw"] = [0, 0, 0, 0]
    if change == "stale":
        step = 1
    before = len(setup.rpc.calls)
    result = DirectPoseTool(setup.episode).execute(
        ToolRequest(
            "move",
            "control_arm",
            dict(targets=values, steps=1, episode_steps_used=step, reason="test"),
        ),
        ExecutionContext(session_id="test"),
    )
    assert result.exit_code != 0
    assert len(setup.rpc.calls) == before


def test_direct_and_vla_switch_within_same_episode(setup):
    pose = setup.backend.execute(RobotAction("eef_pose", {"targets": targets()}))
    values = [0.0] * 14
    values[6], values[13] = 0.2, 0.8
    joint = setup.backend.execute(RobotAction("joint_position", {"values": values}))
    assert setup.rpc.tick == 2
    assert setup.rpc.actions[-1][6] == 0.2 and setup.rpc.actions[-1][13] == 0.8
    assert pose.info["control_source"] == "eef_pose"
    assert joint.info["control_source"] == "joint_position"
    assert sum(op == "reset" for op, _ in setup.rpc.calls) == 1
    with pytest.raises(RuntimeError, match="already reset"):
        setup.backend.reset(task(), context=EpisodeResetContext("again", 3, 7))


def test_native_ik_uses_the_same_quaternion_normalization_as_the_tool(setup):
    values = targets()
    values["left"]["quaternion_xyzw"] = [0, 0, 0, 1.0005]
    setup.backend.execute(RobotAction("eef_pose", {"targets": values}))
    request = next(args for op, args in setup.rpc.calls if op == "eef_joint_target")
    assert request["targets"]["left"]["quaternion_wxyz"] == [1, 0, 0, 0]


@pytest.mark.parametrize("failure", ["bad_ack", "fail_step"])
def test_motion_uncertainty_poisoned_without_retry(setup, failure):
    setattr(setup.rpc, failure, True)
    with pytest.raises((ValueError, TimeoutError)):
        setup.backend.execute(RobotAction("joint_position", {"values": [0.0] * 14}))
    with pytest.raises(RuntimeError):
        setup.backend.execute(RobotAction("joint_position", {"values": [0.0] * 14}))
    with pytest.raises(RuntimeError, match="uncertain"):
        setup.backend.status()
    assert setup.rpc.tick == 1 and setup.rpc.closed


class Policy:
    def __init__(self):
        self.index = 0
        self.inputs = None
        self.bad_sequence = False

    def get_server_metadata(self):
        from alphaapollo.domains.robotics.runtime.backends.harness import REVISION

        return dict(
            checkpoint_sha256="a" * 64,
            config=ROBODOJO_POLICY_CONFIG,
            action_horizon=50,
            action_dim=14,
            backend="OpenPI/JAX",
            inferences=0,
            harness_revision=REVISION,
            implementation="native_harness",
            warmup_inferences=1,
        )

    def infer(self, inputs):
        self.inputs = inputs
        actions = np.zeros((50, 14), np.float32)
        actions[:, 6], actions[:, 13] = -0.2, 0.7
        index = self.index
        self.index += 1
        return dict(
            actions=actions,
            policy_identity=dict(
                checkpoint_sha256="a" * 64, inference_index=index + int(self.bad_sequence)
            ),
        )


class SharedPolicy(Policy):
    producer = "fresh"

    def get_server_metadata(self):
        return {
            **super().get_server_metadata(),
            "implementation": "native_harness_batched_v1",
            "server_id": "owned",
            "session_id": "fresh",
            "policy_rng_seed": 0,
            "session_rng": "post_native_warmup",
            "alphaapollo": {"harness_service_id": "native"},
        }

    def infer(self, inputs):
        response = super().infer(inputs)
        if self.producer is not None:
            response["policy_identity"]["session_id"] = self.producer
        return response


@pytest.mark.parametrize("producer", [None, "foreign"])
def test_shared_openpi_rejects_unverified_producer(setup, producer):
    peer = SharedPolicy()
    peer.producer = producer
    adapter = RoboDojoOpenPIAdapter(
        policy=peer, load_artifact=setup.store.get, checkpoint_sha256="a" * 64, server_id="owned"
    )
    with pytest.raises(ValueError, match="producing session"):
        adapter.infer(observation=setup.episode.observe(), prompt="test")


def test_memory_rollout_records_first_validated_chunk(setup, tmp_path, monkeypatch):
    from unittest.mock import Mock

    from alphaapollo.domains.robotics.policy.serving import robodojo

    peer = SharedPolicy()
    peer.producer = "model-session"
    peer._ws = Mock()
    monkeypatch.setattr(robodojo, "connect_robodojo_policy", lambda **kwargs: peer)
    policy = robodojo.RoboDojoPolicy(
        options=dict(
            port=1234,
            startup_timeout_s=1,
            shutdown_timeout_s=1,
            checkpoint_sha256="a" * 64,
            reuse_for_task=True,
        ),
        load_artifact=setup.store.get,
        server_id="owned",
    )

    def infer(*, invalid=False):
        prediction = policy.iter_infer(observation=setup.episode.observe(), prompt="test")
        response = peer.infer(next(prediction))
        response.update(
            alphaapollo_harness_service_id="native",
            alphaapollo_policy_scope="task",
            alphaapollo_policy_session_id=peer.producer,
        )
        if invalid:
            response["actions"][0, 0] = np.nan
        try:
            prediction.send(response)
        except StopIteration as done:
            return done.value
        pytest.fail("Expected one action chunk")

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    try:
        policy.start(first)
        assert policy.metadata["session_id"] == "fresh"
        assert policy.metadata["inference_session_id"] is None
        assert infer().metadata["inference_index"] == 0
        assert infer().metadata["inference_index"] == 1
        recorded = json.loads((first / "policy-identity.json").read_text())
        assert recorded["session_id"] == "fresh"
        assert (recorded["inference_session_id"], recorded["first_inference_index"]) == (
            "model-session",
            0,
        )
        policy.start(second)
        with pytest.raises(ValueError, match="finite 50x14"):
            infer(invalid=True)
        recorded = json.loads((second / "policy-identity.json").read_text())
        assert recorded["session_id"] == "fresh"
        assert (
            recorded["inference_session_id"] is None and recorded["first_inference_index"] is None
        )
    finally:
        policy.close()


def test_episode_sampling_reaches_robodojo_policy_and_evidence(setup):
    from alphaapollo.domains.robotics.policy.sampling import episode_sampling

    class EpisodePolicy(SharedPolicy):
        def get_server_metadata(self):
            return {
                **super().get_server_metadata(),
                "session_rng": "episode_v1",
                "alphaapollo": {"sampling": "episode_v1"},
            }

        def infer(self, inputs):
            response = super().infer(inputs)
            return {**response, "alphaapollo_sampling": inputs["alphaapollo_sampling"]}

    policy = EpisodePolicy()
    adapter = RoboDojoOpenPIAdapter(
        policy=policy, load_artifact=setup.store.get, checkpoint_sha256="a" * 64, server_id="owned"
    )
    with episode_sampling(suite="robodojo", task_uid="task", rollout_index=3, seed=7):
        result = adapter.infer(observation=setup.episode.observe(), prompt="build the tower")
    assert result.metadata["sampling"] == policy.inputs["alphaapollo_sampling"]
    assert result.metadata["sampling"]["index"] == 0
    assert result.metadata["inference_session_id"] == "fresh"


def test_policy_images_state_quaternion_and_continuous_grippers(setup):
    policy = Policy()
    adapter = RoboDojoOpenPIAdapter(
        policy=policy, load_artifact=setup.store.get, checkpoint_sha256="a" * 64
    )
    result = adapter.infer(observation=setup.episode.observe(), prompt="build the tower")
    assert len(result.actions) == 50
    np.testing.assert_allclose(policy.inputs["state"], np.arange(14) / 20)
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    np.testing.assert_array_equal(policy.inputs["images"]["cam_high"], image.transpose(2, 0, 1))
    assert set(policy.inputs) == {"state", "prompt", "images"}
    assert result.actions[0].arguments["values"][6] == 0
    assert result.actions[0].arguments["values"][13] == pytest.approx(0.7)
    assert result.metadata["formal_provenance_verified"] is False
    assert not any(key.startswith("sampler_") for key in result.metadata)
    policy.bad_sequence = True
    with pytest.raises(ValueError, match="sequence"):
        adapter.infer(observation=setup.episode.observe(), prompt="build the tower")
    with pytest.raises(RuntimeError, match="fresh server"):
        adapter.infer(observation=setup.episode.observe(), prompt="build the tower")


@pytest.mark.parametrize("field", ["instruction", "eval_seed", "layout_id"])
def test_mismatched_reset_is_invalid_and_never_steps(tmp_path, field):
    class WrongIdentity(NativeRPC):
        def request(self, op, **kwargs):
            reply = super().request(op, **kwargs)
            if op == "reset":
                if field == "instruction":
                    reply["instruction"] = "a different task"
                else:
                    reply["metadata"][field] = 99
            return reply

    rpc = WrongIdentity()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path))
    with pytest.raises(ValueError):
        backend.reset(task(), EpisodeResetContext("apollo", 3, 7))
    assert rpc.closed and not rpc.actions
    with pytest.raises(RuntimeError, match="already reset"):
        backend.reset(task(), EpisodeResetContext("apollo", 3, 7))
    backend.close()


def test_external_codec_path_is_not_accepted(tmp_path):
    from alphaapollo.domains.robotics.runtime.backends.robodojo import connect_robodojo

    path = tmp_path / "hybrid_rollout/robodojo/robodojo_server/protocol.py"
    path.parent.mkdir(parents=True)
    path.write_text("raise AssertionError('untrusted codec must not execute')")
    with pytest.raises(TypeError, match="source_checkout"):
        connect_robodojo(source_checkout=str(tmp_path), host="127.0.0.1", port=1, timeout_s=1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("config", "pi05_libero"),
        ("inferences", 1),
        ("checkpoint_sha256", "b" * 64),
        ("action_dim", 7),
        ("implementation", "legacy_session"),
        ("warmup_inferences", 0),
    ],
)
def test_wrong_or_used_policy_server_rejected(setup, field, value):
    class WrongPolicy(Policy):
        def get_server_metadata(self):
            return {**super().get_server_metadata(), field: value}

    with pytest.raises(ValueError, match="fresh identified"):
        RoboDojoOpenPIAdapter(
            policy=WrongPolicy(), load_artifact=setup.store.get, checkpoint_sha256="a" * 64
        )


@pytest.mark.parametrize("connect_timeout", [None, 0.05])
def test_connected_worker_uses_rpc_timeout_for_delayed_responses(
    tmp_path, monkeypatch, connect_timeout
):
    import socket
    import threading

    from alphaapollo.domains.robotics.runtime.backends import robodojo

    connect_budgets = []
    create_connection = socket.create_connection

    def tracked_connect(address, *, timeout):
        connect_budgets.append(timeout)
        return create_connection(address, timeout=timeout)

    monkeypatch.setattr(socket, "create_connection", tracked_connect)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        client = robodojo.connect_robodojo(
            host="127.0.0.1",
            port=listener.getsockname()[1],
            timeout_s=2,
            connect_timeout_s=connect_timeout,
        )
        peer, _ = listener.accept()
        release = threading.Event()

        def respond():
            release.wait(0.15)
            peer.sendall(b"ready")

        thread = threading.Thread(target=respond)
        thread.start()
        try:
            assert client.socket.recv(5) == b"ready"
            assert client.socket.gettimeout() == 2
            assert connect_budgets == [2 if connect_timeout is None else connect_timeout]
        finally:
            release.set()
            thread.join(timeout=3)
            client.close()
            peer.close()


def test_external_panel_worker_preserves_native_rpc_compatibility(tmp_path):
    from dataclasses import replace

    from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import PROTOCOL

    class PanelRPC(NativeRPC):
        def request(self, op, **kwargs):
            reply = super().request(op, **kwargs)
            if op == "metadata":
                reply["max_episode_steps"] = 1050
            if op == "reset":
                reply["metadata"].update(layout_selection="native_harness", rollout_index=3)
                reply["metadata"]["evaluation_case"] = {
                    "case_id": "external-case",
                    "panel_sha256": "a" * 64,
                }
            return reply

    rpc = PanelRPC()
    value = replace(
        task(),
        backend_metadata={
            "native_task": "build_tower",
            "protocol": PROTOCOL,
            "max_episode_steps": 1050,
            "case": {"case_id": "external-case", "rollout_index": 3},
            "panel_sha256": "a" * 64,
        },
    )
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "artifacts"))
    try:
        result = backend.reset(value, EpisodeResetContext("external", 3, 7))
        assert result.observation.state["instruction"] == "build the tower"
        assert any(op == "reset" for op, _ in rpc.calls)
    finally:
        backend.close()


def test_harness_request_generator_matches_single_request_inference(setup):
    """iter_infer yields the same request infer() sends and validates the same response."""
    policy = Policy()
    served = {
        **policy.get_server_metadata(),
        "alphaapollo": {"harness_service_id": "service-1"},
    }
    policy.get_server_metadata = lambda: served
    adapter = RoboDojoOpenPIAdapter(
        policy=policy, load_artifact=setup.store.get, checkpoint_sha256="a" * 64
    )
    observation = setup.episode.observe()
    prediction = adapter.iter_infer(observation=observation, prompt="build the tower")
    request = next(prediction)
    assert set(request) == {"state", "prompt", "images"}
    np.testing.assert_allclose(request["state"], np.arange(14) / 20)
    assert request["prompt"] == "build the tower"
    response = {
        **policy.infer(request),
        "alphaapollo_harness_service_id": "service-1",
        "alphaapollo_policy_scope": "context",
        "alphaapollo_policy_session_id": "producer-1",
    }
    response["policy_identity"]["session_id"] = "producer-1"
    with pytest.raises(StopIteration) as finished:
        prediction.send(response)
    result = finished.value.value
    assert result.metadata["inference_session_id"] == "producer-1"
    assert len(result.actions) == 50 and result.metadata["inference_index"] == 0
    assert result.actions[0].arguments["values"][13] == pytest.approx(0.7)
    # The next request continues the per-adapter sequence exactly like infer().
    second = adapter.infer(observation=setup.episode.observe(), prompt="build the tower")
    assert second.metadata["inference_index"] == 1


def test_harness_request_generator_rejects_foreign_or_unidentified_services(setup):
    policy = Policy()
    adapter = RoboDojoOpenPIAdapter(
        policy=policy, load_artifact=setup.store.get, checkpoint_sha256="a" * 64
    )
    observation = setup.episode.observe()
    # A server without a harness service identity cannot serve harness execution ...
    prediction = adapter.iter_infer(observation=observation, prompt="build the tower")
    with pytest.raises(ValueError, match="--harness-port"):
        next(prediction)
    # ... but the legacy connection path remains available to the same adapter.
    legacy = adapter.iter_infer(observation=observation, prompt="x", require_harness=False)
    request = next(legacy)
    with pytest.raises(StopIteration):
        legacy.send(policy.infer(request))
    served = {**policy.get_server_metadata(), "alphaapollo": {"harness_service_id": "service-1"}}
    policy.get_server_metadata = lambda: served
    adapter = RoboDojoOpenPIAdapter(
        policy=policy, load_artifact=setup.store.get, checkpoint_sha256="a" * 64
    )
    prediction = adapter.iter_infer(observation=observation, prompt="build the tower")
    request = next(prediction)
    with pytest.raises(ValueError, match="different model-service"):
        prediction.send({**policy.infer(request), "alphaapollo_harness_service_id": "other"})
    with pytest.raises(RuntimeError, match="fresh server"):
        adapter.infer(observation=observation, prompt="build the tower")


@pytest.mark.parametrize(
    ("scope", "session", "model_session"),
    [
        ("context", "task-session", "task-session"),
        ("task", "", ""),
        ("task", "other-task", "other-task"),
        ("task", "task-session", "foreign"),
    ],
)
def test_memory_stream_rejects_wrong_scope_or_changed_producer(
    setup, scope, session, model_session
):
    policy = Policy()
    metadata = {**policy.get_server_metadata(), "alphaapollo": {"harness_service_id": "native"}}
    policy.get_server_metadata = lambda: metadata
    adapter = RoboDojoOpenPIAdapter(
        policy=policy, load_artifact=setup.store.get, checkpoint_sha256="a" * 64, task_session=True
    )
    for index, (reply_scope, producer) in enumerate([("task", "task-session"), (scope, session)]):
        prediction = adapter.iter_infer(observation=setup.episode.observe(), prompt="test")
        response = {
            **policy.infer(next(prediction)),
            "alphaapollo_harness_service_id": "native",
            "alphaapollo_policy_scope": reply_scope,
            "alphaapollo_policy_session_id": producer,
        }
        response["policy_identity"]["session_id"] = "task-session" if index == 0 else model_session
        if index == 0:
            with pytest.raises(StopIteration):
                prediction.send(response)
        else:
            with pytest.raises(ValueError, match="producing .*session"):
                prediction.send(response)


class _ReplacementLayoutRPC(NativeRPC):
    def __init__(self):
        super().__init__()
        self.rollout = 3
        self.offset = 0

    def request(self, op, **kwargs):
        if op == "next_episode":
            self.calls.append((op, kwargs))
            return {"ready": True}
        if op == "reset":
            self.calls.append((op, kwargs))
            return dict(
                episode_id="native",
                step_id=0,
                instruction="build the tower",
                metadata=dict(
                    eval_seed=7,
                    layout_id=kwargs["seed"] + self.offset,
                    layout_selection="native_harness",
                    rollout_index=self.rollout,
                    evaluation_case={"case_id": "fixed-case", "panel_sha256": "a" * 64},
                ),
            )
        reply = super().request(op, **kwargs)
        if op == "metadata":
            reply["max_episode_steps"] = 1050
        return reply


def _panel_task(rollout):
    from dataclasses import replace

    from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import PROTOCOL

    return replace(
        task(),
        backend_metadata={
            "native_task": "build_tower",
            "protocol": PROTOCOL,
            "max_episode_steps": 1050,
            "case": {"case_id": "fixed-case", "rollout_index": rollout},
            "panel_sha256": "a" * 64,
        },
    )


@pytest.mark.parametrize(("strict", "offset"), [(False, 0), (False, 1), (True, 0), (True, 1)])
def test_exact_layout_gate_refuses_only_requested_replacements_before_observation(
    tmp_path, strict, offset
):
    rpc = _ReplacementLayoutRPC()
    rpc.offset = offset
    backend = RoboDojoBackend(
        client=rpc,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        require_exact_layout=strict,
    )
    try:
        if strict and offset:
            with pytest.raises(ValueError, match="replacement layout"):
                backend.reset(_panel_task(3), EpisodeResetContext("fixed", 3, 7))
            assert rpc.closed and not rpc.actions
            assert not any(op == "teacher_observation" for op, _ in rpc.calls)
            with pytest.raises(RuntimeError, match="No valid RoboDojo observation"):
                backend.observe()
        else:
            result = backend.reset(_panel_task(3), EpisodeResetContext("fixed", 3, 7))
            assert result.info["native_reset"]["metadata"]["layout_id"] == 3 + offset
            assert not rpc.actions
    finally:
        backend.close()


@pytest.mark.parametrize("offset", [0, 1])
def test_fast_subset_always_requires_its_exact_layout(tmp_path, offset):
    from dataclasses import replace

    from alphaapollo.domains.robotics.runtime.backends.robodojo.adapter import FAST_PROTOCOL

    rpc = _ReplacementLayoutRPC()
    rpc.offset = offset
    rpc.rollout = 1
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "artifacts"))
    fast_task = replace(
        task(),
        backend_metadata={
            "native_task": "build_tower",
            "protocol": FAST_PROTOCOL,
            "max_episode_steps": 1050,
            "case": {"case_id": "fixed-case", "rollout_index": 1},
            "panel_sha256": "a" * 64,
        },
    )
    try:
        if offset:
            with pytest.raises(ValueError, match="replacement layout"):
                backend.reset(fast_task, EpisodeResetContext("fixed", 1, 7))
            assert rpc.closed and not rpc.actions
        else:
            result = backend.reset(fast_task, EpisodeResetContext("fixed", 1, 7))
            assert result.info["native_reset"]["metadata"]["layout_id"] == 1
    finally:
        backend.close()


def test_exact_layout_gate_survives_task_stream_advance(tmp_path):
    rpc = _ReplacementLayoutRPC()
    backend = RoboDojoBackend(
        client=rpc,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        require_exact_layout=True,
    )
    try:
        backend.reset(_panel_task(3), EpisodeResetContext("first", 3, 7))
        backend.finish(reason="decision_budget")
        backend.next_episode(case_file="next-case.json", output="next-output")
        rpc.rollout = 4
        rpc.offset = 1
        with pytest.raises(ValueError, match="replacement layout"):
            backend.reset(_panel_task(4), EpisodeResetContext("second", 4, 7))
        assert rpc.closed and not rpc.actions
    finally:
        backend.close()


@pytest.mark.parametrize("value", [None, 1, "true"])
def test_exact_layout_option_rejects_non_boolean_before_client_use(tmp_path, value):
    rpc = NativeRPC()
    with pytest.raises(TypeError, match="require_exact_layout must be a boolean"):
        RoboDojoBackend(
            client=rpc,
            artifact_store=ArtifactStore(tmp_path / "artifacts"),
            require_exact_layout=value,
        )
    assert rpc.calls == []


def test_external_backend_option_is_consumed_before_rpc_connection(tmp_path, monkeypatch):
    from alphaapollo.domains.robotics.runtime.backends import robodojo
    from alphaapollo.workflows.setup.robotics.backends import _robodojo_robot_backend

    rpc = _ReplacementLayoutRPC()
    rpc.offset = 1
    connected = []

    def connect(**kwargs):
        connected.append(kwargs)
        return rpc

    monkeypatch.setattr(robodojo, "connect_robodojo", connect)
    backend = _robodojo_robot_backend(
        {
            "type": "robodojo",
            "options": {
                "host": "127.0.0.1",
                "port": 12345,
                "require_exact_layout": True,
            },
        },
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
    )
    try:
        assert connected == [{"host": "127.0.0.1", "port": 12345, "timeout_s": 300.0}]
        with pytest.raises(ValueError, match="replacement layout"):
            backend.reset(_panel_task(3), EpisodeResetContext("external-fixed", 3, 7))
        assert not rpc.actions
    finally:
        backend.close()


def test_managed_depth_reaches_same_native_observation(setup, monkeypatch):
    from alphaapollo.domains.robotics.runtime.backends.robodojo.session import (
        ManagedRoboDojoBackend,
    )

    managed = object.__new__(ManagedRoboDojoBackend)
    managed.worker = {"enable_depth": True}
    managed._backend = setup.backend

    def sample(op, **args):
        assert op == "depth_sample" and args == dict(camera="fixed_camera", pixel_x=1, pixel_y=0)
        return dict(
            step_id=setup.rpc.tick,
            depth_m=0.5,
            width=3,
            height=2,
            intrinsics=np.eye(3).tolist(),
            extrinsics=np.eye(4).tolist(),
        )

    monkeypatch.setattr(setup.backend, "_active_request", sample)
    point = managed.back_project(camera="fixed_camera", pixel_x=1, pixel_y=0)
    assert point.world_xyz == pytest.approx([0.5, 0, 0.5])
    assert point.observation_timestamp == setup.backend.observe().timestamp
    managed.worker["enable_depth"] = False
    with pytest.raises(RuntimeError, match="disabled"):
        managed.back_project(camera="fixed_camera", pixel_x=1, pixel_y=0)


@pytest.mark.parametrize("wrong", ["service", "session"])
def test_shared_model_response_must_match_its_handshake(setup, wrong):
    from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import (
        ROBODOJO_SHARED_IMPLEMENTATION,
    )

    peer = Policy()
    original_metadata = peer.get_server_metadata
    peer.get_server_metadata = lambda: {
        **original_metadata(),
        "implementation": ROBODOJO_SHARED_IMPLEMENTATION,
        "service_id": "service-a",
        "session_id": "session-a",
    }
    original_infer = peer.infer

    def infer(inputs):
        response = original_infer(inputs)
        response["service_id"] = "service-b" if wrong == "service" else "service-a"
        response["policy_identity"]["session_id"] = (
            "session-b" if wrong == "session" else "session-a"
        )
        return response

    peer.infer = infer
    adapter = RoboDojoOpenPIAdapter(
        policy=peer,
        load_artifact=setup.store.get,
        checkpoint_sha256="a" * 64,
        implementation=ROBODOJO_SHARED_IMPLEMENTATION,
    )
    with pytest.raises(ValueError, match="service/session identity"):
        adapter.infer(observation=setup.episode.observe(), prompt="tower")
    with pytest.raises(RuntimeError, match="fresh server"):
        adapter.infer(observation=setup.episode.observe(), prompt="tower")


@pytest.mark.parametrize(
    "policy_name, buckets", [("power_of_two", [1, 2, 3]), ("fixed_max_batch", [3])]
)
@pytest.mark.parametrize("wrong", [None, "policy", "bucket", "missing", "boolean_bucket"])
def test_declared_sampler_identity_is_verified_and_retained(setup, policy_name, buckets, wrong):
    from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import (
        ROBODOJO_SHARED_IMPLEMENTATION,
    )

    class SharedPolicy(Policy):
        def get_server_metadata(self):
            return {
                **super().get_server_metadata(),
                "implementation": ROBODOJO_SHARED_IMPLEMENTATION,
                "service_id": "shared",
                "session_id": "session",
                "sampler_bucket_policy": policy_name,
                "sampler_buckets": buckets,
                "max_batch": 3,
            }

        def infer(self, inputs):
            response = super().infer(inputs)
            response["service_id"] = "shared"
            response["policy_identity"].update(
                session_id="session",
                sampler_bucket_policy="other" if wrong == "policy" else policy_name,
            )
            response["batch_timing"] = {
                "bucket_size": 9 if wrong == "bucket" else True if wrong == "boolean_bucket" else 3,
            }
            if wrong == "missing":
                del response["policy_identity"]["sampler_bucket_policy"]
            return response

    adapter = RoboDojoOpenPIAdapter(
        policy=SharedPolicy(),
        load_artifact=setup.store.get,
        checkpoint_sha256="a" * 64,
        implementation=ROBODOJO_SHARED_IMPLEMENTATION,
    )
    if wrong:
        with pytest.raises(ValueError, match="sampler bucket identity"):
            adapter.infer(observation=setup.episode.observe(), prompt="tower")
        with pytest.raises(RuntimeError, match="fresh server"):
            adapter.infer(observation=setup.episode.observe(), prompt="tower")
    else:
        result = adapter.infer(observation=setup.episode.observe(), prompt="tower")
        assert result.metadata["sampler_bucket_policy"] == policy_name
        assert result.metadata["sampler_buckets"] == buckets
        assert result.metadata["sampler_bucket_size"] == 3
        assert result.metadata["service_id"] == "shared"


@pytest.mark.parametrize(
    "metadata",
    [
        {"sampler_bucket_policy": "unknown", "sampler_buckets": [2]},
        {"sampler_bucket_policy": "fixed_max_batch"},
        {"sampler_bucket_policy": "fixed_max_batch", "sampler_buckets": []},
        {"sampler_bucket_policy": "fixed_max_batch", "sampler_buckets": [True]},
        {"sampler_buckets": [2]},
    ],
)
def test_malformed_sampler_identity_is_rejected_before_loading_images(setup, metadata):
    peer = Policy()
    original = peer.get_server_metadata
    peer.get_server_metadata = lambda: {**original(), **metadata}
    with pytest.raises(ValueError, match="sampler bucket"):
        RoboDojoOpenPIAdapter(
            policy=peer,
            load_artifact=lambda _: pytest.fail("must not load"),
            checkpoint_sha256="a" * 64,
        )


def test_legacy_shared_service_without_sampler_declaration_remains_compatible(setup):
    from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import (
        ROBODOJO_SHARED_IMPLEMENTATION,
    )

    class LegacySharedPolicy(Policy):
        def get_server_metadata(self):
            return {
                **super().get_server_metadata(),
                "implementation": ROBODOJO_SHARED_IMPLEMENTATION,
                "service_id": "legacy-service",
                "session_id": "legacy-session",
            }

        def infer(self, inputs):
            response = super().infer(inputs)
            response["service_id"] = "legacy-service"
            response["policy_identity"]["session_id"] = "legacy-session"
            return response

    adapter = RoboDojoOpenPIAdapter(
        policy=LegacySharedPolicy(),
        load_artifact=setup.store.get,
        checkpoint_sha256="a" * 64,
        implementation=ROBODOJO_SHARED_IMPLEMENTATION,
    )
    for index in [0, 1]:
        result = adapter.infer(observation=setup.episode.observe(), prompt="tower")
        assert len(result.actions) == 50
        assert result.metadata["inference_index"] == index
        assert result.metadata["service_id"] == "legacy-service"
        assert not any(key.startswith("sampler_") for key in result.metadata)


@pytest.mark.parametrize(
    "policy_name, buckets, max_batch",
    [
        ("fixed_max_batch", [1, 2], 2),
        ("fixed_max_batch", [2, 2], 2),
        ("fixed_max_batch", [3], 2),
        ("fixed_max_batch", [2], None),
        ("fixed_max_batch", [2], True),
        ("fixed_max_batch", [2], 0),
        ("power_of_two", [2, 1], 2),
        ("power_of_two", [1, 2, 2], 2),
        ("power_of_two", [1, 3], 3),
        ("power_of_two", [1, 2, 4], 3),
        ("power_of_two", [1, 2], 4),
    ],
)
def test_contradictory_sampler_declaration_is_rejected_before_image_loading(
    setup, policy_name, buckets, max_batch
):
    peer = Policy()
    original = peer.get_server_metadata
    peer.get_server_metadata = lambda: {
        **original(),
        "sampler_bucket_policy": policy_name,
        "sampler_buckets": buckets,
        "max_batch": max_batch,
    }
    with pytest.raises(ValueError, match="sampler bucket"):
        RoboDojoOpenPIAdapter(
            policy=peer,
            load_artifact=lambda _: pytest.fail("must not load images"),
            checkpoint_sha256="a" * 64,
        )
    assert peer.inputs is None
