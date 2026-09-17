"""Constructed simulator tests; no physics or GPU parity claim."""

from __future__ import annotations

import threading
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from alphaapollo.common.execution.robotics.backends.libero import LiberoBackend as HarnessBackend
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotTask,
)
from alphaapollo.common.execution.workspace import ArtifactStore


def task(**changes):
    metadata = dict(
        suite="libero_spatial",
        task_order_index=0,
        task_index=0,
        task_name="pick",
        problem_folder="libero_spatial",
        bddl_file="pick.bddl",
        init_states_file="pick.pruned_init",
        source_revision="8f1084e3132a39270c3a13ebe37270a43ece2a01",
    )
    metadata.update(changes)
    return RobotTask("task-0", "libero", "pick", "libero-v1.0.1", metadata)


def context(index=1, seed=7):
    return EpisodeResetContext("episode-1", index, seed)


def action(gripper=-0.2):
    return RobotAction("continuous", {"values": [0.1, 0, 0, 0, 0, 0, gripper]})


class Simulator:
    def __init__(self, **kwargs):
        self.steps = 0
        self.seeds = []
        self.actions = []
        self.threads = []
        self.closed = False
        self.initial = None
        self.env = SimpleNamespace(done=False)
        self.failure = False
        self.mismatch = False
        self.initial_success = False

    def seed(self, value):
        self.seeds.append(value)

    def reset(self):
        self.threads.append(threading.get_ident())
        self.steps = 0
        return self.observe()

    def set_init_state(self, state):
        self.initial = state
        return self.observe()

    def observe(self):
        return {
            "agentview_image": np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8),
            "robot0_eye_in_hand_image": np.zeros((1, 2, 3), dtype=np.uint8),
            "robot0_joint_pos": np.zeros(7),
            "robot0_gripper_qpos": np.zeros(2),
            "robot0_eef_pos": np.zeros(3),
            "robot0_eef_quat": np.array([0, 0, 0, 1]),
        }

    def step(self, values):
        self.threads.append(threading.get_ident())
        self.steps += 1
        self.actions.append(values)
        if self.failure:
            raise RuntimeError("response lost after step")
        return self.observe(), 1.0, False if self.mismatch else self.check_success(), {}

    def check_success(self):
        return self.initial_success or self.steps == 2

    def close(self):
        self.threads.append(threading.get_ident())
        self.closed = True


class Benchmark:
    """Small contract fixture; the separate upstream test uses the real adapter."""

    def __init__(self, **options):
        self.options = options
        self._env = Simulator()
        self._env.seed(options["env_seed"])

    def get_tasks(self):
        return [
            {
                "task_id": 0,
                "suite": "libero_spatial",
                "name": "pick",
                "task_obj": SimpleNamespace(
                    name="pick",
                    language="pick",
                    problem_folder="libero_spatial",
                    bddl_file="pick.bddl",
                    init_states_file="pick.pruned_init",
                ),
            }
        ]

    async def start_episode(self, selected):
        self.selected = selected
        self._env.reset()
        raw = self._env.set_init_state(selected["episode_idx"])
        self._last_result = SimpleNamespace(obs=raw, done=False, reward=0)

    async def apply_action(self, requested):
        values = list(requested["actions"])
        values[-1] = -1.0 if values[-1] < 0 else 1.0
        raw, reward, done, info = self._env.step(values)
        self._last_result = SimpleNamespace(obs=raw, reward=reward, done=done, info=info)

    def cleanup(self):
        self._env.close()


@pytest.fixture
def backend(tmp_path):
    instances = []

    def factory(**options):
        value = Benchmark(**options)
        instances.append(value)
        return value

    value = HarnessBackend(artifact_store=ArtifactStore(tmp_path), factory=factory)
    yield value, instances
    value.close()


def test_reset_mapping_and_cached_observations(backend):
    value, instances = backend
    reset = value.reset(task(), context())
    benchmark = instances[0]
    assert benchmark.options["num_steps_wait"] == 0
    assert benchmark.options["env_seed"] == 7
    assert benchmark.selected["episode_idx"] == 1
    assert benchmark._env.steps == 0
    assert value.observe() is reset.observation
    assert value.observe() is reset.observation
    assert value.status().episode_steps_used == 0
    assert "diagnostic_only" not in reset.info["environment"]
    assert reset.info["environment"]["harness_revision"] is None
    assert reset.observation.backend_metadata["environment"]["image_orientation"] == "raw"
    assert len(reset.observation.artifact_refs) == 2


def test_actions_success_and_single_thread_ownership(backend):
    value, instances = backend
    value.reset(task(), context())
    first = value.execute(action())
    assert first.steps_used == 1 and first.success is None
    assert first.info["requested_action"][-1] == -0.2
    assert first.info["executed_action"][-1] == -1.0
    last = value.execute(action(0))
    assert last.steps_used == 2 and last.success is True and last.terminated
    assert instances[0]._env.actions[-1][-1] == 1.0
    with pytest.raises(RobotProtocolError, match="terminal"):
        value.execute(action())
    value.close()
    value.close()
    assert len(set(instances[0]._env.threads)) == 1
    assert instances[0]._env.closed


def test_native_horizon_is_failure_not_success(backend):
    value, instances = backend
    value.reset(task(), context())
    instances[0]._env.env.done = True
    result = value.execute(action())
    assert result.truncated and result.success is False
    assert result.termination_reason == "native_horizon"


@pytest.mark.parametrize("fault", ["failure", "mismatch"])
def test_uncertain_step_blocks_reads_and_retries(backend, fault):
    value, instances = backend
    value.reset(task(), context())
    if fault == "mismatch":
        value.execute(action())
    setattr(instances[0]._env.environment, fault, True)
    with pytest.raises(RuntimeError):
        value.execute(action())
    for operation in (value.observe, value.status, lambda: value.execute(action())):
        with pytest.raises(RobotEvidenceError, match="unknown"):
            operation()
    assert instances[0]._env.closed
    value.reset(task(), context(seed=11))
    assert value.steps_used == 0 and instances[1]._env.seeds == [11]


def test_reset_rejects_unsupported_order_before_factory_and_invalidates_old_episode(backend):
    value, instances = backend
    value.reset(task(), context())
    with pytest.raises(RobotProtocolError, match="task_order_index"):
        value.reset(task(task_order_index=1), context())
    assert len(instances) == 1 and instances[0]._env.closed
    with pytest.raises(RobotEvidenceError, match="unknown"):
        value.observe()


def test_identity_mismatch_closes_new_environment(backend):
    value, instances = backend
    with pytest.raises(ValueError, match="mismatch"):
        value.reset(task(task_name="different"), context())
    assert instances[0]._env.closed


def test_invalid_action_never_steps_or_invalidates(backend):
    value, instances = backend
    value.reset(task(), context())
    with pytest.raises(ValueError):
        value.execute(RobotAction("continuous", {"values": [0]}))
    assert value.steps_used == 0 and instances[0]._env.steps == 0


def test_real_upstream_adapter_with_constructed_simulator(tmp_path, monkeypatch):
    upstream = pytest.importorskip("vla_eval.benchmarks.libero.benchmark")
    import sys

    instances = []
    package = ModuleType("libero.libero")
    package.get_libero_path = lambda kind: str(tmp_path)
    envs = ModuleType("libero.libero.envs")
    envs.OffScreenRenderEnv = Simulator
    monkeypatch.setitem(sys.modules, "libero", ModuleType("libero"))
    monkeypatch.setitem(sys.modules, "libero.libero", package)
    monkeypatch.setitem(sys.modules, "libero.libero.envs", envs)

    def factory(**options):
        benchmark = upstream.LIBEROBenchmark(**options)
        descriptor = Benchmark(**options).get_tasks()[0]["task_obj"]
        benchmark._task_suite = SimpleNamespace(
            n_tasks=1,
            get_task=lambda index: descriptor,
            get_task_init_states=lambda index: [[10], [20]],
        )
        instances.append(benchmark)
        return benchmark

    value = HarnessBackend(artifact_store=ArtifactStore(tmp_path / "artifacts"), factory=factory)
    try:
        value.reset(task(), context())
        benchmark = instances[0]
        assert benchmark._env.initial == [20]
        assert benchmark._env.steps == 0
        assert benchmark._env.seeds == [7]
        value.execute(action())
        assert benchmark._env.actions[0][-1] == -1.0
        assert value.execute(action()).success is True
        first = benchmark._env

        # Each episode recreates the upstream adapter and environment: the
        # seed belongs to this episode, unlike native task-environment reuse.
        reset = value.reset(task(), EpisodeResetContext("episode-2", 0, 11))
        second = instances[1]._env
        assert first.closed and instances[0]._env is None
        assert second is not first
        assert second.initial == [10] and second.seeds == [11]
        assert second.steps == 0 and value.steps_used == 0
        assert reset.info["reset_context"]["episode_id"] == "episode-2"
        assert value.success is None
        transition = value.execute(action(0))
        assert transition.success is None and transition.steps_used == 1
        assert second.actions[0][-1] == 1.0
        assert transition.info["executed_action"][-1] == 1.0

        # A genuine upstream initial-state indexing failure must not expose
        # the last episode or prevent a later fresh reset.
        with pytest.raises(IndexError):
            value.reset(task(), EpisodeResetContext("episode-invalid", 2, 13))
        assert second.closed and instances[2]._env is None
        with pytest.raises(RobotEvidenceError, match="unknown"):
            value.observe()
        value.reset(task(), EpisodeResetContext("episode-3", 1, 17))
        last = instances[3]._env
        assert last.initial == [20] and last.seeds == [17]
        assert last.steps == 0 and value.steps_used == 0
        assert len(set(first.threads + second.threads + last.threads)) == 1
    finally:
        value.close()
    assert last.closed and instances[3]._env is None


def test_initial_success_cannot_be_scored(tmp_path):
    instances = []

    def factory(**options):
        benchmark = Benchmark(**options)
        benchmark._env.initial_success = True
        instances.append(benchmark)
        return benchmark

    value = HarnessBackend(artifact_store=ArtifactStore(tmp_path), factory=factory)
    try:
        with pytest.raises(RobotProtocolError, match="already successful"):
            value.reset(task(), context())
        assert instances[0]._env.closed
        with pytest.raises(RobotEvidenceError, match="unknown"):
            value.status()
    finally:
        value.close()


def test_conversion_failure_after_step_cannot_publish_stale_state(backend, monkeypatch):
    value, instances = backend
    value.reset(task(), context())

    def fail(image):
        raise RuntimeError("encoding failed")

    monkeypatch.setattr(value._view, "_image_encoder", fail)
    transition = value.execute(action())
    assert transition.steps_used == 1
    assert instances[0]._env.steps == 1
    assert not instances[0]._env.closed
    assert value.observe() is transition.observation
    assert not transition.observation.artifact_refs
    assert "observation_warning" in transition.observation.backend_metadata


def test_public_projection_keeps_raw_images_and_proprio_without_private_identity(backend):
    from alphaapollo.common.execution.robotics.schemas import to_public_robot_observation

    value, _ = backend
    private = value.reset(task(), context()).observation
    public = to_public_robot_observation(private)
    assert [view.name for view in public.rgb_views] == ["fixed_camera", "wrist_camera"]
    assert all(view.orientation.value == "raw" for view in public.rgb_views)
    assert public.proprioception.end_effector_quaternion_xyzw == (0, 0, 0, 1)
    assert not hasattr(public, "backend_metadata")


@pytest.mark.parametrize("mode", ["direct", "vla_act", "move_to", "rotate_wrist"])
def test_controller_owns_settling_and_public_tool_execution(backend, mode):
    import json

    from alphaapollo.common.execution.robotics.episode import BackendRobotEpisode
    from alphaapollo.common.execution.tools.base import ExecutionContext, ToolRequest
    from alphaapollo.common.execution.tools.robotics.primitives import PrimitiveTools
    from alphaapollo.common.execution.tools.robotics.vla import VLAActTool, VLAResult
    from alphaapollo.reasoning.robotics import EpisodeSpec, EpisodeValidity, run_robot_episode
    from alphaapollo.reasoning.robotics.methods.direct import DirectEvaluationMethod

    value, instances = backend

    class Policy:
        def infer(self, *, observation, prompt):
            assert observation.proprioception.end_effector_quaternion_xyzw == (0, 0, 0, 1)
            assert prompt == "pick"
            assert len(observation.rgb_views) == 2
            return VLAResult((action(),), provider="constructed-test")

        def predict(self, request):
            return self.infer(observation=request.observation, prompt=request.instruction)

    class Planner:
        def run_episode(self, interaction):
            episode = BackendRobotEpisode(
                backend=interaction.attach_backend(),
                task=interaction.task,
                reset_context=interaction.reset_context,
            )
            episode.reset()
            assert episode.status().episode_steps_used == 0
            assert episode.status().reset_settle_steps == 1
            if mode == "vla_act":
                tool = VLAActTool(provider=Policy(), episode=episode)
                arguments = {"instruction": "pick", "max_actions": 1}
            else:
                tool = PrimitiveTools(episode=episode)
                arguments = (
                    {"x": 0.1, "y": 0, "z": 0, "max_steps": 1}
                    if mode == "move_to"
                    else {"delta_yaw_rad": 0.3, "max_steps": 1}
                )
            response = tool.execute(
                ToolRequest(call_id="tool-1", tool_id=mode, arguments=arguments),
                ExecutionContext(session_id="episode-1"),
            )
            assert response.exit_code == 0, response.stdout
            assert json.loads(response.stdout)["simulator_steps_executed"] == 1
            episode.close()
            return SimpleNamespace(termination_reason="completed", usage={}, evidence={})

    spec = EpisodeSpec(
        episode_id="episode-1",
        profile_id="harness-diagnostic",
        profile_digest="a" * 64,
        suite="libero_spatial",
        task_uid="libero_spatial:0:pick",
        task_index=0,
        rollout_index=0,
        initial_state_index=1,
        reset_seed=7,
        simulator_seed_scope="episode",
        settling_action=action(),
        settling_steps=1,
        prediction_horizon=1,
        replan_steps=1,
        policy_horizon=2,
        requested_scope="diagnostic",
        formal_scope=False,
        run_manifest_digest="a" * 64,
        driver_identity=mode,
        task=task(),
    )
    method = DirectEvaluationMethod(Policy()) if mode == "direct" else Planner()
    result = run_robot_episode(spec, method, value)
    assert result.validity is EpisodeValidity.VALID, result.error
    assert result.correct is True
    assert result.policy_steps == 1
    assert sum(item.phase.value == "settling" for item in result.actions) == 1
    assert instances[0]._env.steps == 2
    assert instances[0].options["num_steps_wait"] == 0


@pytest.mark.parametrize("invalid", [False, True])
def test_upstream_torch_patch_is_scoped_on_success_and_failure(tmp_path, monkeypatch, invalid):
    import sys

    upstream = pytest.importorskip("vla_eval.benchmarks.libero.benchmark")
    torch = ModuleType("torch")

    def original(*args, **kwargs):
        return None

    torch.load = original
    package = ModuleType("libero.libero")
    package.get_libero_path = lambda kind: str(tmp_path)
    descriptor = Benchmark(env_seed=7).get_tasks()[0]["task_obj"]
    suite = SimpleNamespace(
        n_tasks=1,
        get_task=lambda index: descriptor,
        get_task_init_states=lambda index: [[10], [20]],
    )
    package.benchmark = SimpleNamespace(
        get_benchmark_dict=lambda: {"libero_spatial": lambda: suite}
    )
    envs = ModuleType("libero.libero.envs")
    envs.OffScreenRenderEnv = Simulator
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "libero", ModuleType("libero"))
    monkeypatch.setitem(sys.modules, "libero.libero", package)
    monkeypatch.setitem(sys.modules, "libero.libero.envs", envs)
    value = HarnessBackend(
        artifact_store=ArtifactStore(tmp_path / "artifacts"), factory=upstream.LIBEROBenchmark
    )
    try:
        for _ in range(2):
            if invalid:
                with pytest.raises(ValueError, match="mismatch"):
                    value.reset(task(task_name="different"), context())
            else:
                value.reset(task(), context())
            assert torch.load is original
    finally:
        value.close()


def test_native_terminal_initial_state_cannot_be_published(tmp_path):
    instances = []

    def factory(**options):
        benchmark = Benchmark(**options)
        benchmark._env.env.done = True
        instances.append(benchmark)
        return benchmark

    value = HarnessBackend(artifact_store=ArtifactStore(tmp_path), factory=factory)
    try:
        with pytest.raises(RobotProtocolError, match="already native-terminal"):
            value.reset(task(), context())
        assert instances[0]._env.closed
        assert instances[0]._env.steps == 0
        for operation in (value.observe, value.status, lambda: value.execute(action())):
            with pytest.raises(RobotEvidenceError, match="unknown"):
                operation()
    finally:
        value.close()


def test_task_validator_preserves_planning_and_reset_errors():
    from alphaapollo.common.execution.robotics.backends.harness import validate

    with pytest.raises(ValueError, match="task_order_index") as caught:
        validate(task(task_order_index=-1))
    assert isinstance(caught.value, RobotProtocolError)


def test_injected_benchmark_counts_completed_step_before_malformed_return(backend):
    value, instances = backend
    value.reset(task(), context())
    simulator = instances[0]._env.environment
    step = simulator.step

    def malformed(values):
        return step(values)[:3]

    simulator.step = malformed
    with pytest.raises(ValueError, match="env.step must return"):
        value.execute(action())
    assert simulator.steps == value.steps_used == 1
    assert simulator.closed
    with pytest.raises(RobotEvidenceError, match="unknown"):
        value.observe()
