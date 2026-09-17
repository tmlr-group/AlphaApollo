"""Real pinned CALVIN adapter over constructed physics; no simulator/GPU claim."""

from __future__ import annotations

import json
import sys
import threading
from types import ModuleType

import numpy as np
import pytest

from alphaapollo.common.execution.robotics.backends.calvin import CalvinBackend, validate
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotTask,
    to_public_robot_observation,
)
from alphaapollo.common.execution.workspace import ArtifactStore

CONDITION = dict(
    led=0,
    lightbulb=0,
    slider="left",
    drawer="closed",
    red_block="table",
    blue_block="slider_right",
    pink_block="table",
    grasped=0,
)
SUBTASKS = ("open_drawer", "close_drawer", "turn_on_led", "turn_off_led", "turn_on_lightbulb")
INSTRUCTIONS = (
    "pull the handle to open the drawer",
    "push the handle to close the drawer",
    "press the button to turn on the led light",
    "press the button to turn off the led light",
    "use the switch to turn on the light bulb",
)


def task(**changes):
    metadata = dict(
        suite="calvin_lh_mtlc",
        task_index=0,
        task_name="chain_0000",
        chain_index=0,
        initial_condition=dict(sorted(CONDITION.items())),
        subtasks=list(SUBTASKS),
        instructions=list(INSTRUCTIONS),
        eval_scene="D",
        ep_len=360,
        instruction_source="new_playtable_validation",
        source_revision="calvin-test",
        calvin_env_revision="environment-test",
    )
    metadata.update(changes)
    return RobotTask("chain-0", "calvin", INSTRUCTIONS[0], "constructed-calvin", metadata)


def action(**changes):
    arguments = {"values": [0.1, 0, 0, 0, 0, 0, 0]}
    arguments.update(changes)
    return RobotAction("continuous", arguments)


class Tensor:
    """Only the ndarray-backed tensor operations used by upstream reset/step/observe."""

    def __init__(self, value):
        self.value = np.asarray(value)

    def __getitem__(self, index):
        return Tensor(self.value[index])

    def cpu(self):
        return self

    def numpy(self):
        return self.value

    def permute(self, *axes):
        return Tensor(self.value.transpose(axes))

    def unsqueeze(self, axis):
        return Tensor(np.expand_dims(self.value, axis))

    def to(self, device):
        return self


class Simulator:
    def __init__(self):
        self.steps = 0
        self.actions = []
        self.threads = []
        self.closed = False
        self.failure = False

    def reset(self, **initial):
        self.threads.append(threading.get_ident())
        self.initial = initial

    def get_obs(self):
        return {
            "robot_obs_raw": Tensor(np.zeros(15)),
            "rgb_obs": {
                "rgb_static": Tensor(np.zeros((1, 1, 3, 2, 2))),
                "rgb_gripper": Tensor(np.ones((1, 1, 3, 2, 2))),
            },
        }

    def get_info(self):
        return {"step": self.steps}

    def step(self, values):
        self.threads.append(threading.get_ident())
        self.steps += 1
        self.actions.append(values.value.copy())
        if self.failure:
            raise RuntimeError("lost step response")
        return self.get_obs(), 0, False, {}

    def close(self):
        self.threads.append(threading.get_ident())
        self.closed = True


class Oracle:
    def __init__(self):
        self.successes = {1, 2, 3, 4, 5}

    def get_task_info_for_set(self, before, after, names):
        return names if after["step"] in self.successes else set()


@pytest.fixture
def backend(tmp_path, monkeypatch):
    upstream = pytest.importorskip("vla_eval.benchmarks.calvin.benchmark")
    torch = ModuleType("torch")
    torch.float32 = np.float32
    torch.tensor = lambda value, dtype: Tensor(np.asarray(value, dtype=dtype))
    monkeypatch.setitem(sys.modules, "torch", torch)
    conditions = []

    def initial(condition):
        conditions.append(condition)
        return np.zeros(15), np.zeros(24)

    monkeypatch.setattr(upstream, "_get_env_state_for_initial_condition", initial)
    instances = []

    def factory(**options):
        benchmark = upstream.CALVINBenchmark(**options)
        benchmark.options = options
        benchmark._env = Simulator()
        benchmark.simulator = benchmark._env
        benchmark._task_oracle = Oracle()
        benchmark._device = "cpu"
        benchmark._sequences = [(CONDITION, SUBTASKS)]
        benchmark._val_annotations = {
            name: [text] for name, text in zip(SUBTASKS, INSTRUCTIONS, strict=True)
        }
        instances.append(benchmark)
        return benchmark

    value = CalvinBackend(
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        dataset_path=str(tmp_path / "validation"),
        factory=factory,
    )
    yield value, instances, conditions
    value.close()


def test_reset_preserves_upstream_initial_condition_order_and_current_instruction(backend):
    value, instances, conditions = backend
    result = value.reset(task(), EpisodeResetContext("episode-0", 0, 7))
    benchmark = instances[0]
    assert benchmark.options["num_sequences"] == 1000
    assert benchmark.options["seed"] == 7
    assert benchmark.options["ep_len"] == 360
    assert conditions[0] is CONDITION
    assert tuple(conditions[0]) != tuple(task().backend_metadata["initial_condition"])
    assert value.observe() is result.observation
    assert value.observe() is result.observation
    assert result.observation.state["instruction"] == INSTRUCTIONS[0]
    assert result.observation.state["episode_restart"] is False
    assert len(result.observation.state["proprio"]["calvin_state"]) == 8
    assert value.status().episode_steps_used == 0
    assert result.info["environment"]["harness_revision"] is None
    assert result.info["environment"]["diagnostic_only"] is True
    public = to_public_robot_observation(result.observation)
    assert len(public.rgb_views) == 2
    assert public.proprioception is None  # No false mapping of Euler/8D state to LIBERO.
    assert "subtasks" not in json.dumps(result.observation.to_dict()["state"])
    assert INSTRUCTIONS[1] not in json.dumps(result.observation.to_dict()["state"])


def test_real_adapter_chain_success_and_restart_are_not_early_success(backend):
    value, instances, _ = backend
    value.reset(task(), EpisodeResetContext("episode-0", 0, 7))
    benchmark = instances[0]
    for index in range(5):
        result = value.execute(action())
        assert result.info["completed_subtasks"] == index + 1
        assert result.steps_used == index + 1
        assert result.observation.state["instruction"] == INSTRUCTIONS[min(index + 1, 4)]
        assert result.observation.state["episode_restart"] is (index < 4)
        assert value.observe() is result.observation
        assert result.success is (True if index == 4 else None)
        assert result.terminated is (index == 4)
        assert not result.truncated
    with pytest.raises(RobotProtocolError, match="terminal"):
        value.execute(action())
    value.close()
    value.close()
    assert benchmark.simulator.closed
    assert len(set(benchmark.simulator.threads)) == 1
    assert benchmark.simulator.threads[0] != threading.get_ident()


def test_partial_completion_timeout_stops_chain_and_preserves_score(backend):
    value, instances, _ = backend
    value.reset(task(), EpisodeResetContext("episode-0", 0, 0))
    instances[0]._task_oracle.successes = {1, 2}
    for _ in range(362):
        result = value.execute(action())
    assert result.steps_used == 362
    assert result.success is False and result.truncated and not result.terminated
    assert result.termination_reason == "subtask_timeout"
    assert result.info["completed_subtasks"] == 2
    assert result.observation.state["instruction"] == INSTRUCTIONS[2]


def test_success_on_deadline_wins_and_delta_targets_accumulate_upstream(backend):
    value, instances, _ = backend
    value.reset(task(), EpisodeResetContext("episode-0", 0, 0))
    benchmark = instances[0]
    benchmark._task_oracle.successes = {360}
    for _ in range(360):
        result = value.execute(action())
    assert result.info["completed_subtasks"] == 1
    assert result.success is None and not result.truncated
    assert result.observation.state["episode_restart"] is True
    assert benchmark.simulator.actions[0][0, 0, 0] == pytest.approx(0.1)
    assert benchmark.simulator.actions[1][0, 0, 0] == pytest.approx(0.2)
    assert benchmark.simulator.actions[1][0, 0, 6] == -1.0


@pytest.mark.parametrize(
    "changes",
    [
        {"chain_index": True},
        {"chain_index": 1000},
        {"task_index": 1},
        {"task_name": "seq_0000"},
        {"initial_state_index": 1},
        {"ep_len": 359},
        {"eval_scene": "A"},
        {"subtasks": list(SUBTASKS[:4])},
        {"instructions": ["future"] * 5},
    ],
)
def test_invalid_prepared_identity_is_rejected(changes):
    with pytest.raises(RobotProtocolError):
        validate(task(**changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"initial_condition": {**CONDITION, "led": 1}},
        {"subtasks": list(reversed(SUBTASKS))},
    ],
)
def test_changed_official_chain_is_rejected_and_closed(backend, changes):
    value, instances, _ = backend
    with pytest.raises(RobotProtocolError, match="official chain"):
        value.reset(task(**changes), EpisodeResetContext("episode-0", 0, 0))
    assert instances[0].simulator.closed
    with pytest.raises(RobotEvidenceError, match="unknown"):
        value.observe()


def test_reset_index_rejected_before_factory_and_old_episode_disposed(backend):
    value, instances, _ = backend
    value.reset(task(), EpisodeResetContext("episode-0", 0, 0))
    with pytest.raises(RobotProtocolError, match="initial_state_index"):
        value.reset(task(), EpisodeResetContext("episode-1", 1, 0))
    assert len(instances) == 1 and instances[0].simulator.closed


@pytest.mark.parametrize("values", [[0] * 6, [[0] * 7], [True] * 7, ["0"] * 7])
def test_invalid_actions_do_not_step_or_invalidate(backend, values):
    value, instances, _ = backend
    value.reset(task(), EpisodeResetContext("episode-0", 0, 0))
    with pytest.raises(RobotProtocolError, match="7-D"):
        value.execute(action(values=values))
    assert instances[0].simulator.steps == 0
    assert value.status().episode_steps_used == 0


def test_uncertain_step_closes_environment_blocks_reads_and_can_reset(backend):
    value, instances, _ = backend
    value.reset(task(), EpisodeResetContext("episode-0", 0, 0))
    instances[0].simulator.failure = True
    with pytest.raises(RuntimeError, match="lost step"):
        value.execute(action())
    assert instances[0].simulator.closed
    for operation in (value.observe, value.status, lambda: value.execute(action())):
        with pytest.raises(RobotEvidenceError, match="unknown"):
            operation()
    value.reset(task(), EpisodeResetContext("episode-1", 0, 11))
    assert value.steps_used == 0 and instances[1].options["seed"] == 11


def test_future_instruction_mismatch_is_rejected_before_reset(backend):
    value, instances, _ = backend
    with pytest.raises(RobotProtocolError, match="instructions"):
        value.reset(
            task(instructions=[INSTRUCTIONS[0], "different", *INSTRUCTIONS[2:]]),
            EpisodeResetContext("episode-0", 0, 0),
        )
    assert instances[0].simulator.closed
    assert not hasattr(instances[0].simulator, "initial")
    with pytest.raises(RobotEvidenceError, match="unknown"):
        value.observe()


def test_upstream_language_disagreement_blocks_stale_observation(backend, monkeypatch):
    upstream = pytest.importorskip("vla_eval.benchmarks.calvin.benchmark")
    value, instances, _ = backend
    value.reset(task(), EpisodeResetContext("episode-0", 0, 0))
    monkeypatch.setitem(upstream.LANG_ANNOTATIONS, SUBTASKS[1], "inconsistent upstream language")
    with pytest.raises(RobotEvidenceError, match="instruction"):
        value.execute(action())
    assert instances[0].simulator.closed
    with pytest.raises(RobotEvidenceError, match="unknown"):
        value.observe()


@pytest.mark.parametrize("fault", ["none", "revision", "dirty", "origin"])
def test_runtime_source_attestation_uses_actual_git_and_import_origin(tmp_path, monkeypatch, fault):
    import subprocess
    from types import SimpleNamespace

    from alphaapollo.common.execution.robotics.backends import calvin

    roots = {}
    origins = {}
    metadata = {}
    for name, package, relative, field in (
        ("calvin", "calvin_agent", "calvin_models/calvin_agent", "source_revision"),
        ("calvin_env", "calvin_env", "calvin_env", "calvin_env_revision"),
    ):
        root = tmp_path / name
        package_file = root / relative / "__init__.py"
        package_file.parent.mkdir(parents=True)
        package_file.write_text("# constructed source\n")
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "add", "."], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "-c",
                "user.name=Contract",
                "-c",
                "user.email=contract@example.invalid",
                "commit",
                "-qm",
                "fixture",
            ],
            check=True,
        )
        metadata[field] = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        roots[name] = root
        origins[package] = SimpleNamespace(origin=str(package_file))
    monkeypatch.setattr(calvin, "_source", roots.__getitem__)
    monkeypatch.setattr(calvin.importlib.util, "find_spec", origins.get)
    if fault == "revision":
        metadata["calvin_env_revision"] = "0" * 40
    elif fault == "dirty":
        (roots["calvin"] / "calvin_models/calvin_agent/other.py").write_text("changed")
    elif fault == "origin":
        origins["calvin_env"].origin = str(tmp_path / "vendored/calvin_env/__init__.py")
    if fault == "none":
        calvin._attest(metadata)
    else:
        with pytest.raises(RobotEvidenceError, match="CALVIN"):
            calvin._attest(metadata)


@pytest.mark.parametrize(
    "metrics",
    [
        {"success": True, "completed_subtasks": 1},
        {"success": False, "completed_subtasks": 5},
        {"success": False, "completed_subtasks": -1},
    ],
)
def test_invalid_upstream_metrics_cannot_publish_success_or_continue(backend, metrics):
    value, instances, _ = backend
    value.reset(task(), EpisodeResetContext("episode-0", 0, 0))
    instances[0].get_step_result = lambda result: metrics
    with pytest.raises(RobotEvidenceError, match="completion"):
        value.execute(action())
    assert instances[0].simulator.closed
    with pytest.raises(RobotEvidenceError, match="unknown"):
        value.status()


def test_loader_uses_shared_pinned_module_resolution(monkeypatch):
    from alphaapollo.common.execution.robotics.backends import calvin

    calls = []

    def capture(module, name, **options):
        calls.append((module, name, options))
        return object()

    monkeypatch.setattr(calvin, "_load", capture)
    calvin.load(seed=7)
    assert calls == [("vla_eval.benchmarks.calvin.benchmark", "CALVINBenchmark", {"seed": 7})]
