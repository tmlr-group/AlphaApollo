"""Contracts for the harness-backed LIBERO/LIBERO-Pro backend."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from alphacore.environments.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphacore.environments.robotics.schemas import EpisodeResetContext, RobotAction, RobotTask

from alphaapollo.domains.robotics.runtime.backends.libero import (
    ACTION_DIM,
    LIBERO_DISTRIBUTIONS,
    LIBERO_SUITES,
    LiberoBackend,
    LiberoConformanceError,
    LiberoDistribution,
    runtime,
    validate_libero_task,
)
from alphaapollo.domains.robotics.runtime.backends.libero import observation as libero_observation
from alphaapollo.tool_execution.workspace import ArtifactStore

_INSTRUCTION = "open the drawer"
_TASK_NAME = "open_drawer"
_ACTION = (0.1, -0.2, 0.0, 0.0, 0.0, 0.0, -1.0)


def test_incompatible_factory_is_cleaned_before_episode_reset():
    calls = []

    async def start_episode(task):
        calls.append("reset")

    benchmark = SimpleNamespace(
        task_identity=lambda task_id: {},
        get_tasks=lambda: [],
        initial_states_available=lambda task_id: 50,
        current_task_id=lambda: None,
        start_episode=start_episode,
        result=lambda: None,
        execute_action=lambda action: None,
        horizon=lambda: 220,
        steps=lambda: 0,
        native_env=lambda required_argument: None,
        cleanup=lambda: calls.append("cleanup"),
    )
    backend = LiberoBackend(factory=lambda **options: benchmark)
    try:
        with pytest.raises(RobotProtocolError, match="incompatible native_env signature"):
            backend.reset(_task(), _context(0))
        assert calls == ["cleanup"]
    finally:
        backend.close()


class _SuiteTask:
    name = _TASK_NAME
    language = _INSTRUCTION
    problem_folder = "libero_spatial"
    bddl_file = f"{_TASK_NAME}.bddl"
    init_states_file = f"{_TASK_NAME}.pruned_init"


class _Suite:
    def __init__(self) -> None:
        self.requested = []
        self.task = _SuiteTask()

    def get_task(self, index):
        self.requested.append(index)
        return self.task

    def get_task_init_states(self, index):
        return [[float(index), float(state)] for state in range(50)]


class _Env:
    def __init__(self, *, succeeds_after=2, native_horizon=None) -> None:
        self.succeeds_after = succeeds_after
        self.native_horizon = native_horizon
        self.steps = 0
        self.closed = False
        self.actions = []
        self.seeds = []
        self.reset_calls = 0
        self.init_state = None

    def seed(self, seed):
        self.seeds.append(seed)

    def _obs(self):
        return {
            "agentview_image": [[[self.steps, 0, 0]]],
            "robot0_eye_in_hand_image": [[[self.steps, 0, 0]]],
            "robot0_joint_pos": [0.1] * 7,
            "robot0_gripper_qpos": [0.0, 0.0],
            "robot0_eef_pos": [0.0, 0.1, 0.2],
            "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
        }

    def reset(self):
        self.reset_calls += 1
        self.steps = 0
        return self._obs()

    def set_init_state(self, state):
        self.init_state = state
        return self._obs()

    def step(self, action):
        self.actions.append(list(action))
        self.steps += 1
        success = self.succeeds_after is not None and self.steps >= self.succeeds_after
        done = self.native_horizon is not None and self.steps >= self.native_horizon
        return self._obs(), float(success), done, {"native_step": self.steps}

    def check_success(self):
        return self.succeeds_after is not None and self.steps >= self.succeeds_after

    def close(self):
        self.closed = True


def _action(values=_ACTION):
    return RobotAction(kind="continuous", arguments={"values": list(values)})


def _task(**metadata_changes) -> RobotTask:
    metadata = {
        "source_revision": runtime.LIBERO_REVISION,
        "suite": "libero_spatial",
        "task_order_index": 0,
        "task_index": 3,
        "task_name": _TASK_NAME,
        "problem_folder": "libero_spatial",
        "bddl_file": "open_drawer.bddl",
        "init_states_file": "open_drawer.pruned_init",
        "initial_state_count": 50,
        "protocol": "openpi",
        "action_format": "libero_7d",
    }
    metadata.update(metadata_changes)
    return RobotTask(
        task_id="libero-spatial-0",
        benchmark="libero",
        instruction=_INSTRUCTION,
        environment_version=runtime.environment_version("libero"),
        backend_metadata=metadata,
    )


def _pro_task(**metadata_changes) -> RobotTask:
    metadata = {
        "source_revision": runtime.LIBEROPRO_REVISION,
        "suite": "libero_goal_object",
        "task_order_index": 0,
        "task_index": 0,
        "task_name": _TASK_NAME,
        "problem_folder": "libero_goal_object",
        "bddl_file": "open_drawer.bddl",
        "init_states_file": "open_drawer.pruned_init",
        "initial_state_count": 50,
        "protocol": "openpi",
        "action_format": "libero_7d",
        "asset_manifest_id": "a" * 64,
        "asset_bddl_path": "bddl_files/libero_goal_object/open_drawer.bddl",
        "asset_bddl_sha256": "b" * 64,
        "asset_init_states_path": ("init_files/libero_goal_object/open_drawer.pruned_init"),
        "asset_init_states_sha256": "c" * 64,
    }
    metadata.update(metadata_changes)
    return RobotTask(
        task_id="liberopro-goal-object-0",
        benchmark="liberopro",
        instruction=_INSTRUCTION,
        environment_version=runtime.environment_version("liberopro"),
        backend_metadata=metadata,
    )


def test_pro_runtime_rejects_asset_root_outside_the_verified_image(tmp_path, monkeypatch):
    image_assets = tmp_path / "image-assets"
    image_assets.mkdir()
    other_assets = tmp_path / "other-assets"
    other_assets.mkdir()
    monkeypatch.setenv("ALPHAAPOLLO_LIBEROPRO_ASSETS", str(image_assets))
    monkeypatch.setattr(
        runtime,
        "source",
        lambda name: pytest.fail("asset root must be checked before source loading"),
    )

    with pytest.raises(RobotEvidenceError, match="baked into its harness image"):
        runtime.verify(_pro_task(), asset_root=other_assets)


def _context(
    index: int = 0,
    *,
    episode_id: str | None = None,
    initial_state_index: int | None = None,
    simulator_seed: int = 7,
) -> EpisodeResetContext:
    selected = index if initial_state_index is None else initial_state_index
    return EpisodeResetContext(
        episode_id=episode_id or f"episode-{selected}",
        initial_state_index=selected,
        simulator_seed=simulator_seed,
    )


def _backend(env, artifact_dir, *, suite=None, **options) -> LiberoBackend:
    return LiberoBackend(
        artifact_store=None if artifact_dir is None else ArtifactStore(artifact_dir),
        suite_loader=lambda *args: suite or _Suite(),
        env_factory=lambda *args, **kwargs: env,
        image_encoder=lambda _: b"png",
        **options,
    )


def test_legacy_public_distribution_contract_remains_available():
    assert ACTION_DIM == 7
    assert LIBERO_DISTRIBUTIONS[0] == LiberoDistribution(
        "libero", "libero.libero", None, LIBERO_SUITES
    )
    assert LIBERO_DISTRIBUTIONS[1].benchmark == "liberopro"


@pytest.mark.parametrize("render_mode", [None, True, 0, [], "egl", "deterministic"])
def test_invalid_render_mode_rejected_before_native_acquisition(render_mode):
    with pytest.raises(ValueError, match="render_mode"):
        LiberoBackend(render_mode=render_mode)


def test_single_sample_failure_aborts_reset_and_closes_native_environment(tmp_path, monkeypatch):
    env = _Env()
    backend = _backend(env, tmp_path, render_mode="single_sample")

    def fail_render(environment, raw):
        raise RobotProtocolError("unsupported render context")

    monkeypatch.setattr(libero_observation, "single_sample_reset_observation", fail_render)
    try:
        with pytest.raises(RobotProtocolError, match="unsupported render context"):
            backend.reset(_task(), _context())
        assert env.closed
        assert env.reset_calls == 1
        assert env.actions == []
    finally:
        backend.close()


def test_validate_accepts_task_rows_and_rejects_legacy_scenario_fields():
    validate_libero_task(_task())
    for field in (
        "initial_state_index",
        "max_episode_steps",
        "policy_horizon",
        "settling_action",
        "settling_steps",
        "simulator_seed",
    ):
        with pytest.raises(RobotProtocolError, match="cannot carry"):
            validate_libero_task(_task(**{field: 0}))


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({"asset_manifest_id": "manifest"}, "asset_manifest_id"),
        ({"asset_bddl_path": "../escape.bddl"}, "path is unsafe"),
        ({"asset_init_states_sha256": "C" * 64}, "digest is invalid"),
    ],
)
def test_validate_rejects_noncanonical_liberopro_asset_identity(metadata, message):
    with pytest.raises(RobotProtocolError, match=message):
        validate_libero_task(_pro_task(**metadata))


def test_initial_state_loading_uses_the_shared_scoped_context(monkeypatch):
    events = []
    torch_module = object()
    suite = SimpleNamespace(
        get_task_init_states=lambda task_id: events.append(("load", task_id)) or [task_id]
    )

    @contextmanager
    def scoped(module):
        assert module is torch_module
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    monkeypatch.setattr(runtime.importlib, "import_module", lambda name: torch_module)
    monkeypatch.setattr(runtime, "libero_initial_state_load_context", scoped)

    assert runtime.load_initial_states(suite, 3) == [3]
    assert events == ["enter", ("load", 3), "exit"]


@pytest.mark.parametrize(
    ("relative", "allowed"),
    [
        ("libero/libero.egg-info/PKG-INFO", True),
        ("libero/libero/__pycache__/task.cpython-311.pyc", True),
        ("libero/datasets/examples.basic.replay.hdf5", True),
        ("libero/datasets/shadow.py", False),
        ("libero/libero/benchmark/shadow.py", False),
    ],
)
def test_runtime_source_tree_allows_only_non_source_generated_files(relative, allowed):
    assert runtime._allowed_generated_source_path(Path(relative)) is allowed


def test_reset_publishes_formal_evidence_and_reuses_task_environment(tmp_path):
    backend = _backend(_Env(), tmp_path / "artifacts")
    try:
        first = backend.reset(_task(), _context(0))
        second = backend.reset(_task(), _context(1))
    finally:
        backend.close()
    assert first.info["initial_states_available"] == 50
    assert first.info["initial_success"] is False
    assert first.info["runtime_provenance"] == {
        "benchmark": "libero",
        "revision": runtime.LIBERO_REVISION,
        "injected_runtime": True,
    }
    assert first.info["seed_lifecycle"]["simulator_seed_applied"] is True
    assert second.info["seed_lifecycle"]["environment_reused"] is True
    assert second.observation.state["instruction"] == "open the drawer"


def test_reset_matches_task_index_then_verifies_canonical_identity(tmp_path):
    backend = _backend(_Env(), tmp_path / "artifacts")
    try:
        with pytest.raises(RobotProtocolError, match="official registry"):
            backend.reset(_task(task_name="different"), _context(0))
    finally:
        backend.close()


def test_reset_rejects_an_already_successful_initial_state(tmp_path):
    environment = _Env(succeeds_after=0)
    backend = _backend(environment, tmp_path / "artifacts")
    try:
        with pytest.raises(RobotProtocolError, match="already successful"):
            backend.reset(_task(), _context(0))
        assert environment.closed is True
        assert backend.steps_used == 0
    finally:
        backend.close()


def test_new_stream_cannot_start_at_a_later_rollout(tmp_path):
    backend = _backend(_Env(), tmp_path / "artifacts")
    try:
        with pytest.raises(RobotProtocolError, match="rollout zero"):
            backend.reset(_task(), _context(1))
    finally:
        backend.close()


def test_execute_delegates_actions_and_first_success_to_harness(tmp_path):
    backend = _backend(_Env(), tmp_path / "artifacts")
    action = RobotAction(kind="continuous", arguments={"values": [0.0] * 7})
    try:
        backend.reset(_task(), _context(0))
        first = backend.execute(action)
        second = backend.execute(action)
        assert first.success is None and not first.done
        assert second.success is True and second.termination_reason == "task_success"
        with pytest.raises(RobotProtocolError, match="terminal"):
            backend.execute(action)
    finally:
        backend.close()


@pytest.mark.parametrize(
    "action",
    [
        RobotAction(kind="continuous", arguments={"values": [0.0] * 6}),
        RobotAction(kind="continuous", arguments={"values": [0.0] * 6 + [True]}),
        RobotAction(kind="opaque", arguments={"values": [0.0] * 7}),
    ],
)
def test_execute_rejects_noncanonical_actions_before_stepping(tmp_path, action):
    environment = _Env()
    backend = _backend(environment, tmp_path / "artifacts")
    try:
        backend.reset(_task(), _context(0))
        with pytest.raises(RobotProtocolError):
            backend.execute(action)
        assert environment.steps == 0
        assert backend.steps_used == 0
    finally:
        backend.close()


def test_native_safety_ceiling_truncates_without_claiming_success(tmp_path):
    backend = _backend(
        _Env(succeeds_after=None),
        tmp_path / "artifacts",
        native_horizon=2,
    )
    try:
        backend.reset(_task(), _context(0))
        first = backend.execute(_action())
        second = backend.execute(_action())
        assert first.success is None and not first.done
        assert second.truncated is True
        assert second.success is False
        assert second.termination_reason == "native_horizon"
    finally:
        backend.close()


def test_metric_depth_back_projection_uses_current_camera_geometry(monkeypatch, tmp_path):
    class _DepthEnv(_Env):
        include_depth = True

        def _obs(self):
            observation = super()._obs()
            observation["agentview_image"] = [
                [[0, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [0, 0, 0]],
            ]
            if self.include_depth:
                observation["agentview_depth"] = [[0.5, 0.5], [0.5, 0.5]]
            return observation

    monkeypatch.setattr(
        libero_observation.imaging,
        "camera_metadata",
        lambda _environment, _raw: {
            "agentview_image": {
                "name": "agentview",
                "height": 2,
                "width": 2,
                "intrinsics": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "extrinsics": [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            }
        },
    )
    environment = _DepthEnv()
    backend = _backend(
        environment,
        tmp_path / "artifacts",
        enable_depth=True,
        depth_converter=lambda _environment, _depth: [[2.0, 2.0], [2.0, 2.0]],
    )
    try:
        reset = backend.reset(_task(), _context(0))
        assert not reset.observation.backend_metadata.get("depth_warnings")
        point = backend.back_project(camera="fixed_camera", pixel_x=0, pixel_y=0)
        assert point.depth_m == 2.0
        assert point.world_xyz == (1.0, 3.0, 2.0)
        assert point.steps_used == 0
        assert (point.image_width, point.image_height) == (2, 2)
        environment.include_depth = False
        backend.reset(_task(), _context(1))
        with pytest.raises(RuntimeError, match="no depth"):
            backend.back_project(camera="fixed_camera", pixel_x=0, pixel_y=0)
    finally:
        backend.close()


def test_recorded_video_is_upright_and_close_flushes_from_the_caller_thread(tmp_path):
    class _FrameEnv(_Env):
        def _obs(self):
            observation = super()._obs()
            observation["agentview_image"] = [
                [[1, 0, 0], [2, 0, 0]],
                [[3, 0, 0], [4, 0, 0]],
            ]
            return observation

    class _Sink:
        def __init__(self):
            self.frames = []
            self.closed = False

        def append(self, frame):
            self.frames.append(frame)

        def close(self):
            self.closed = True

    environment = _FrameEnv()
    sink = _Sink()
    backend = _backend(
        environment,
        tmp_path / "artifacts",
        record_dir=tmp_path / "recordings",
        video_sink_factory=lambda _path, _fps: sink,
    )
    backend.reset(_task(), _context(0))
    backend.close()

    assert sink.frames[0].tolist() == [
        [[3, 0, 0], [4, 0, 0]],
        [[1, 0, 0], [2, 0, 0]],
    ]
    assert sink.closed is True
    assert environment.closed is True


def test_close_from_the_simulator_owner_thread_does_not_deadlock(tmp_path):
    environment = _Env()
    backend = _backend(environment, tmp_path / "artifacts")
    backend.reset(_task(), _context(0))

    with backend._lock:
        backend._executor.submit(backend.close).result(timeout=10)

    assert backend._closed is True
    assert backend._benchmark is None
    assert environment.closed is True


def test_owner_close_releases_environment_when_recorder_finish_raises(tmp_path):
    environment = _Env()
    backend = _backend(environment, tmp_path / "artifacts")
    backend.reset(_task(), _context(0))

    def fail(**kwargs):
        raise OSError("recorder finish failed")

    backend._recorder = SimpleNamespace(finish=fail)
    with backend._lock:
        with pytest.raises(OSError, match="recorder finish failed"):
            backend._executor.submit(backend.close).result(timeout=10)
    assert environment.closed
    assert backend._benchmark is None
    backend.close()


@pytest.mark.parametrize("owner_callback", [False, True])
def test_recorder_close_callback_can_reenter_close(tmp_path, owner_callback):
    environment = _Env()
    backend = _backend(environment, tmp_path / "artifacts")
    backend.reset(_task(), _context(0))
    calls = []

    def finish(**kwargs):
        calls.append(kwargs)
        backend.close()

    backend._recorder = SimpleNamespace(finish=finish)
    if owner_callback:
        with backend._lock:
            backend._executor.submit(backend.close).result(timeout=10)
    else:
        backend.close()
    assert len(calls) == 1
    assert environment.closed


def test_reset_recording_failure_closes_the_environment(tmp_path):
    class _BrokenSink:
        def append(self, _frame):
            raise RuntimeError("video append failed")

        def close(self):
            return None

    environment = _Env()
    backend = _backend(
        environment,
        tmp_path / "artifacts",
        record_dir=tmp_path / "recordings",
        video_sink_factory=lambda _path, _fps: _BrokenSink(),
    )
    try:
        with pytest.raises(RuntimeError, match="video append failed"):
            backend.reset(_task(), _context(0))
        assert environment.closed is True
    finally:
        backend.close()


def test_step_video_failure_preserves_transition_and_future_execution(tmp_path):
    class _FailsAfterResetSink:
        def __init__(self):
            self.frames = 0
            self.closed = False

        def append(self, _frame):
            self.frames += 1
            if self.frames > 1:
                raise RuntimeError("video append failed during policy step")

        def close(self):
            self.closed = True

    environment = _Env(succeeds_after=2)
    sink = _FailsAfterResetSink()
    backend = _backend(
        environment,
        tmp_path / "artifacts",
        record_dir=tmp_path / "recordings",
        video_sink_factory=lambda _path, _fps: sink,
    )
    try:
        backend.reset(_task(), _context(0))
        first = backend.execute(_action())
        assert first.steps_used == backend.steps_used == 1
        assert first.success is None and not first.done
        assert backend.observe() is first.observation
        assert environment.closed is False
        assert sink.closed is True
        second = backend.execute(_action())
        assert second.success is True and second.steps_used == 2
        assert second.termination_reason == "task_success"
    finally:
        backend.close()


def test_terminal_video_flush_failure_does_not_discard_success(tmp_path):
    class _BrokenSink:
        def append(self, _frame):
            return None

        def close(self):
            raise RuntimeError("video flush failed")

    backend = _backend(
        _Env(succeeds_after=1),
        tmp_path / "artifacts",
        record_dir=tmp_path / "recordings",
        video_sink_factory=lambda _path, _fps: _BrokenSink(),
    )
    try:
        backend.reset(_task(), _context(0))
        transition = backend.execute(_action())
        assert transition.success is True
        assert transition.termination_reason == "task_success"
    finally:
        backend.close()


def test_terminal_disagreement_preserves_the_consumed_step_evidence(tmp_path):
    class _DisagreeEnv(_Env):
        def __init__(self):
            super().__init__(succeeds_after=None)
            self.oracle_calls = 0

        def check_success(self):
            self.oracle_calls += 1
            # Reset, harness step, then AlphaApollo's independent oracle read.
            return self.oracle_calls >= 3

    backend = _backend(_DisagreeEnv(), tmp_path / "artifacts")
    try:
        backend.reset(_task(), _context(0))
        with pytest.raises(LiberoConformanceError) as caught:
            backend.execute(_action())
        assert caught.value.steps_used == 1
        assert caught.value.official_done is False
        assert caught.value.official_success is True
        assert caught.value.observation.backend_metadata["steps_used"] == 1
        assert backend.steps_used == 1
    finally:
        backend.close()


def test_profile_native_ceiling_is_forwarded_without_changing_task_metadata(tmp_path):
    backend = _backend(_Env(), tmp_path / "artifacts", native_horizon=531)
    try:
        reset = backend.reset(_task(), _context(0))
        assert reset.info["environment"]["horizon"] == 531
        assert "max_episode_steps" not in reset.info["environment"]["backend_metadata"]
    finally:
        backend.close()


def test_liberopro_manifest_binds_prepared_paths_and_digests(tmp_path):
    root = tmp_path / "assets"
    bddl = root / "bddl_files/libero_goal_object/open_drawer.bddl"
    states = root / "init_files/libero_goal_object/open_drawer.pruned_init"
    bddl.parent.mkdir(parents=True)
    states.parent.mkdir(parents=True)
    bddl.write_bytes(b"bddl")
    states.write_bytes(b"states")
    files = {
        str(bddl.relative_to(root)): hashlib.sha256(bddl.read_bytes()).hexdigest(),
        str(states.relative_to(root)): hashlib.sha256(states.read_bytes()).hexdigest(),
    }
    manifest_id = hashlib.sha256(
        "".join(f"{key}\t{files[key]}\n" for key in sorted(files)).encode()
    ).hexdigest()
    (root / "manifest.json").write_text(
        json.dumps({"hf_revision": runtime.LIBEROPRO_ASSET_REVISION, "files": files})
    )
    metadata = {
        "asset_manifest_id": manifest_id,
        "asset_bddl_path": str(bddl.relative_to(root)),
        "asset_bddl_sha256": files[str(bddl.relative_to(root))],
        "asset_init_states_path": str(states.relative_to(root)),
        "asset_init_states_sha256": files[str(states.relative_to(root))],
    }

    assert runtime._asset_manifest(root, metadata)[0] == manifest_id
    metadata["asset_bddl_sha256"] = "0" * 64
    with pytest.raises(RobotProtocolError, match="not bound"):
        runtime._asset_manifest(root, metadata)


def test_liberopro_manifest_rejects_a_forged_declared_identity(tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    files = {"bddl_files/task.bddl": "a" * 64}
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "hf_revision": runtime.LIBEROPRO_ASSET_REVISION,
                "manifest_id": "b" * 64,
                "files": files,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RobotEvidenceError, match="declared manifest_id"):
        runtime._asset_manifest(root, {"asset_manifest_id": "b" * 64})


def test_recorder_receives_retry_execution_identity_across_gl_thread(tmp_path):
    import json
    from types import SimpleNamespace

    from alphaapollo.domains.robotics.runtime.evidence import ExecutionJournal, execution_scope

    backend = _backend(
        _Env(succeeds_after=None),
        tmp_path / "artifacts",
        record_dir=tmp_path / "rollout",
        video_sink_factory=lambda *_: SimpleNamespace(append=lambda _: None, close=lambda: None),
    )
    try:
        for retry in (0, 1):
            identity = f"execution-{retry}"
            journal = ExecutionJournal(identity, metadata={"retry_ordinal": retry})
            with execution_scope(journal, identity):
                backend.reset(_task(), _context(episode_id="same-logical-episode"))
    finally:
        backend.close()
    for retry in (0, 1):
        payload = json.loads(
            (tmp_path / "rollout" / f"episode-{retry:03}" / "episode.json").read_text()
        )
        assert payload["execution"]["episode_execution_id"] == f"execution-{retry}"
        assert payload["execution"]["retry_ordinal"] == retry


def test_capabilities_read_live_controller_and_refuse_changed_mode(tmp_path):
    import numpy as np
    from alphacore.environments.robotics.protocol import match_action_capabilities

    from alphaapollo.domains.robotics.tools import PRIMITIVE_ACTION_REQUIREMENTS

    env = _Env()
    env.action_dim = 7
    # Match the official OffScreenRenderEnv boundary instead of requiring a
    # forwarding attribute that only the constructed environment supplied.
    env.env = SimpleNamespace(action_dim=env.action_dim)
    del env.action_dim
    controller = SimpleNamespace(
        name="OSC_POSE",
        use_delta=True,
        control_dim=6,
        impedance_mode="fixed",
        output_max=np.array([0.05] * 3 + [0.5] * 3),
        output_min=np.array([-0.05] * 3 + [-0.5] * 3),
        input_min=-1,
        input_max=1,
    )
    env.robots = [SimpleNamespace(controller=controller, gripper=SimpleNamespace(dof=1))]
    backend = _backend(env, tmp_path / "artifacts")
    try:
        backend.reset(_task(), _context())
        assert match_action_capabilities(
            PRIMITIVE_ACTION_REQUIREMENTS, backend.action_capabilities()
        ).compatible
        controller.use_delta = False
        with pytest.raises(ValueError, match="delta OSC_POSE"):
            backend.action_capabilities()
        assert env.steps == 0
    finally:
        backend.close()


@pytest.mark.parametrize("enable_depth", [False, True])
@pytest.mark.parametrize("convention", [1, -1])
def test_rgb_only_harness_depth_follows_live_state_and_image_convention(
    monkeypatch, tmp_path, enable_depth, convention
):
    import sys
    import threading

    import numpy as np

    monkeypatch.setitem(
        sys.modules, "robosuite", SimpleNamespace(macros=SimpleNamespace(IMAGE_CONVENTION="test"))
    )
    monkeypatch.setitem(
        sys.modules,
        "robosuite.utils.mjcf_utils",
        SimpleNamespace(IMAGE_CONVENTION_MAPPING={"test": convention}),
    )
    cameras = {
        source: {
            "name": name,
            "height": 2,
            "width": 2,
            "intrinsics": np.eye(3).tolist(),
            "extrinsics": np.eye(4).tolist(),
        }
        for source, name in (
            ("agentview_image", "agentview"),
            ("robot0_eye_in_hand_image", "robot0_eye_in_hand"),
        )
    }
    monkeypatch.setattr(
        libero_observation.imaging, "camera_metadata", lambda _environment, _raw: cameras
    )
    calls = []

    class RGBOnlyEnv(_Env):
        render_error = False

        def render(self, **options):
            calls.append((self.steps, threading.get_ident(), options))
            if self.render_error:
                raise RuntimeError("renderer unavailable")
            # Deliberately asymmetric rows detect an incorrectly flipped depth map.
            depth = np.array([[0.1, 0.2], [0.3, 0.4]]) + self.steps * 0.1
            return np.zeros((2, 2, 3), dtype=np.uint8), depth

    environment = RGBOnlyEnv(succeeds_after=None)
    environment.sim = SimpleNamespace(
        render=environment.render,
        _render_context_offscreen=SimpleNamespace(con=SimpleNamespace(offSamples=0)),
    )
    backend = _backend(
        environment,
        tmp_path / "artifacts",
        enable_depth=enable_depth,
        depth_converter=lambda _environment, depth: depth * 2,
    )
    try:
        backend.reset(_task(), _context(0))
        if not enable_depth:
            backend.execute(_action())
            assert calls == []
            with pytest.raises(RuntimeError, match="depth is disabled"):
                backend.back_project(camera="fixed_camera", pixel_x=0, pixel_y=0)
            return
        assert environment.steps == backend.steps_used == 0
        assert len(calls) == 2
        for role in ("fixed_camera", "wrist_camera"):
            point = backend.back_project(camera=role, pixel_x=0, pixel_y=0)
            assert point.depth_m == pytest.approx(0.2 if convention == 1 else 0.6)
            assert point.steps_used == 0
        transition = backend.execute(_action())
        assert transition.steps_used == environment.steps == 1
        point = backend.back_project(camera="fixed_camera", pixel_x=0, pixel_y=0)
        assert point.depth_m == pytest.approx(0.4 if convention == 1 else 0.8)
        assert point.steps_used == 1
        assert [step for step, _, _ in calls] == [0, 0, 1, 1]
        for _, thread, options in calls:
            assert thread != threading.get_ident()
            assert options == {
                "camera_name": options["camera_name"],
                "width": 2,
                "height": 2,
                "depth": True,
            }
        assert [entry[2]["camera_name"] for entry in calls[:2]] == [
            "agentview",
            "robot0_eye_in_hand",
        ]
        environment.render_error = True
        transition = backend.execute(_action())
        assert transition.steps_used == 2
        assert len(transition.observation.artifact_refs) == 2
        assert any(
            "renderer unavailable" in warning
            for warning in transition.observation.backend_metadata["depth_warnings"]
        )
        with pytest.raises(RuntimeError, match="no depth"):
            backend.back_project(camera="fixed_camera", pixel_x=0, pixel_y=0)
        environment.render_error = False
        backend.reset(_task(), _context(1))
        point = backend.back_project(camera="fixed_camera", pixel_x=0, pixel_y=0)
        assert point.depth_m == pytest.approx(0.2 if convention == 1 else 0.6)
        assert point.steps_used == environment.steps == 0
    finally:
        backend.close()


def test_explicit_stream_start_reaches_native_state_without_running_prefix(tmp_path):
    environment = _Env()
    backend = _backend(environment, tmp_path / "artifacts", initial_state_start=2)
    try:
        backend.reset(_task(), _context(2))
        assert environment.init_state == [3.0, 2.0]
        assert environment.seeds == [7]
        assert environment.reset_calls == 1
        assert environment.steps == 0
    finally:
        backend.close()


def test_explicit_stream_start_refuses_another_first_state(tmp_path):
    environment = _Env()
    backend = _backend(environment, tmp_path / "artifacts", initial_state_start=2)
    try:
        with pytest.raises(RobotProtocolError, match="declared"):
            backend.reset(_task(), _context(0))
        assert environment.reset_calls == 0
    finally:
        backend.close()
