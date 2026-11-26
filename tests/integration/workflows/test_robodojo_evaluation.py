"""Constructed native peers exercise preparation -> shared evaluation -> export.

These tests don't certify Isaac Sim. The separate recorded live smoke exercises
the same entry point with the pinned native worker and checkpoint.
"""

import copy
import json
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from alphadiana.data_preprocess import OutputFormat, read_records
from alphadiana.data_preprocess.robotics import prepare_robodojo
from alphadiana.data_preprocess.robotics.protocols import robodojo_memory as memory_panel
from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import (
    GENERALIZATION_TASKS,
    ROBODOJO_REVISION,
    TASK_HORIZONS,
)

from alphaapollo.domains.robotics.planning.evaluator import FatalRoboticsEvaluationError
from alphaapollo.domains.robotics.policy.serving import robodojo as serving
from alphaapollo.domains.robotics.runtime import services
from alphaapollo.domains.robotics.runtime.backends.harness import REVISION
from alphaapollo.domains.robotics.runtime.backends.robodojo import session as robodojo
from alphaapollo.workflows.config import ConfigError, compose_config_mapping
from alphaapollo.workflows.data import load_prepared_inputs
from alphaapollo.workflows.robotics import build_robotics_episode_plan, run_robotics_evaluation
from alphaapollo.workflows.setup.robotics.config import (
    parse_robotics_run_config as parse_run_config,
)
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from tests.unit.common.execution.robotics.test_robodojo_backend import NativeRPC, Policy


@pytest.fixture
def prepared(tmp_path, monkeypatch, request):
    memory = getattr(request, "param", None) == "memory60"
    horizons = memory_panel.TASK_HORIZONS if memory else TASK_HORIZONS
    cases = []
    source = tmp_path / "native"
    tasks = source / "task/RoboDojo/tasks"
    tasks.mkdir(parents=True)
    for index, (task, horizon) in enumerate(horizons.items()):
        for rollout in range(15 if memory else 6):
            generalization = not memory and task in GENERALIZATION_TASKS
            random = generalization and rollout >= 3
            layout = rollout % 3 if generalization else rollout
            variant = "random" if random else "standard"
            native = task + ("_random" if random else "")
            (tasks / f"{native}.py").write_text(
                "class Task:\n    step_lim = 0\n    def init(self):\n"
                f"        self.step_lim = {horizon}\n"
            )
            cases.append(
                dict(
                    case_id=f"{task}__{variant}__g0__l{layout}",
                    task=task,
                    runtime_task=native,
                    variant=variant,
                    replica_id=index,
                    rollout_index=rollout,
                    eval_seed=0,
                    layout_id=layout,
                    reset_seed=layout,
                    simulator_initial_seed=0,
                    policy_rng_seed=0,
                    layout={"path": f"Assets/{native}_{layout}.json", "sha256": "b" * 64},
                    native_support_trajectories=[],
                )
            )
    panel = dict(
        panel_id="constructed",
        panel_sha256="a" * 64,
        eval_seed=0,
        native_source_commit=ROBODOJO_REVISION,
        cases=cases,
    )
    monkeypatch.setattr(prepare_robodojo, "native_panel", lambda **kw: copy.deepcopy(panel))
    monkeypatch.setattr(robodojo, "native_panel", lambda **kw: copy.deepcopy(panel))
    dataset = prepare_robodojo.prepare(
        native_checkout=source,
        output_root=tmp_path / "data",
        output_format=OutputFormat.JSONL,
        memory=memory,
    )
    env = {
        "APOLLO_ROBODOJO_CHECKOUT": str(source),
        "ALPHAAPOLLO_ROBODOJO_DATASET": str(dataset.root),
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT": str(tmp_path / "artifacts"),
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR": str(tmp_path / "run"),
        "APOLLO_ROBODOJO_WORKER_LAUNCHER": "/prepared/worker",
        "APOLLO_ROBODOJO_POLICY_LAUNCHER": "/prepared/policy",
        "APOLLO_ROBODOJO_CHECKPOINT": "/prepared/checkpoint",
        "APOLLO_ROBODOJO_CHECKPOINT_SHA256": "a" * 64,
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    recipe = "robodojo_memory_harness.yaml" if memory else "robodojo_pi05_direct.yaml"
    raw = compose_config_mapping(Path("examples/robotics/configs/runs") / recipe)
    raw["dataset"].update(
        path=str(dataset.public_splits["test"]),
        format="jsonl",
        task_payload_path=str(dataset.private_splits["test"]),
    )
    # These CPU peers must coexist with real services on the validation host.
    with socket.socket() as worker_socket, socket.socket() as policy_socket:
        worker_socket.bind(("127.0.0.1", 0))
        policy_socket.bind(("127.0.0.1", 0))
        raw["environment"]["options"]["backend"]["options"]["port"] = worker_socket.getsockname()[1]
        raw["deployment"]["options"]["port"] = policy_socket.getsockname()[1]
    raw["execution"]["coverage"].update(
        tasks=["robodojo:0:cover_blocks" if memory else "robodojo:6:build_tower"], rollouts=[0, 1]
    )
    return SimpleNamespace(dataset=dataset, panel=panel, raw=raw)


def test_standard_preparation_and_profile_plan(prepared):
    public = read_records(prepared.dataset.public_splits["test"])
    assert len(public) == 60
    assert all("env_payload" not in row and "case" not in row for row in public)
    raw = copy.deepcopy(prepared.raw)
    raw["execution"]["coverage"].update(tasks="all", rollouts="all")
    config = parse_run_config(raw)
    validate_composition_config(config)
    plan = build_robotics_episode_plan(config, load_prepared_inputs(config), driver_identity="test")
    assert len(plan) == 60
    assert [s.initial_state_index for s in plan[18:24]] == [0, 1, 2, 0, 1, 2]
    assert plan[21].task.backend_metadata["native_task"] == "arrange_largest_number_random"
    assert plan[36].policy_horizon == 1050
    assert all(s.settling_steps == 0 and s.reset_seed == 0 and not s.formal_scope for s in plan)


@pytest.mark.parametrize("failure_stage", ["backend", "method"])
def test_managed_composition_failure_releases_acquired_resources(
    prepared, monkeypatch, failure_stage
):
    from alphaapollo.workflows.setup.robotics import methods
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    events = []
    failure = RuntimeError("managed RoboDojo composition failed")

    class Policy:
        def __init__(self, **kwargs):
            pass

        def infer(self, **kwargs):
            raise AssertionError("composition must not infer")

        def close_transport(self):
            raise AssertionError("no inference transport should have been opened")

        def close(self):
            events.append("policy")

    class Backend:
        def __init__(self, **kwargs):
            if failure_stage == "backend":
                raise failure
            self.panel = prepared.panel

        def close(self):
            events.append("backend")
            raise RuntimeError("backend cleanup also failed")

    def fail_method(*args, **kwargs):
        raise failure

    monkeypatch.setattr(serving, "RoboDojoPolicy", Policy)
    monkeypatch.setattr(robodojo, "ManagedRoboDojoBackend", Backend)
    monkeypatch.setattr(methods, "_build_evaluation_method", fail_method)

    with pytest.raises(RuntimeError) as caught:
        compose_robotics_evaluation_resources(parse_run_config(prepared.raw))

    assert caught.value is failure
    assert events == (["backend"] if failure_stage == "method" else []) + ["policy"]


@pytest.mark.parametrize("kind", ["concurrency", "resume", "formal", "bad_port", "worker_override"])
def test_invalid_configuration_precedes_native_start(prepared, kind):
    raw = copy.deepcopy(prepared.raw)
    if kind == "concurrency":
        raw["execution"][kind] = 2
    elif kind == "resume":
        raw["execution"][kind] = True
    elif kind == "formal":
        raw["execution"]["scope"] = "formal"
    elif kind == "bad_port":
        raw["deployment"]["options"]["port"] = raw["environment"]["options"]["backend"]["options"][
            "port"
        ]
    else:
        raw["environment"]["options"]["backend"]["options"]["worker_command"] = [
            "worker",
            "--task",
            "other",
        ]
    with pytest.raises(ConfigError):
        validate_composition_config(parse_run_config(raw))


EXTERNAL_POLICY = {
    "lifecycle": "external",
    "checkpoint_sha256": "a" * 64,
    "port": 18830,
    "startup_timeout_s": 180,
    "infer_timeout_s": 300,
}


@pytest.mark.parametrize(
    "extra, message",
    [
        ({}, None),
        ({"command": ["/prepared/policy"]}, "managed-only"),
        ({"checkpoint": "/prepared/checkpoint"}, "managed-only"),
        ({"shutdown_timeout_s": 20}, "managed-only"),
        ({"reuse_for_task": True}, "managed-only"),
        ({"lifecycle": "shared"}, "lifecycle"),
    ],
)
def test_external_policy_recipe_admits_only_session_fields(prepared, extra, message):
    raw = copy.deepcopy(prepared.raw)
    raw["deployment"]["options"] = {**EXTERNAL_POLICY, **extra}
    config = parse_run_config(raw)
    if message is None:
        validate_composition_config(config)
        return
    with pytest.raises(ConfigError, match=message):
        validate_composition_config(config)


def test_external_policy_episodes_attach_to_the_shared_service(prepared, peers, monkeypatch):
    from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import (
        ROBODOJO_SHARED_IMPLEMENTATION,
    )

    class SharedPeer(Policy):
        def __init__(self, session):
            super().__init__()
            self.session = session
            self.closed = False
            self._ws = self

        def infer(self, inputs):
            result = super().infer(inputs)
            result["service_id"] = "shared-service"
            result["policy_identity"]["session_id"] = self.session
            return result

        def close(self):
            self.closed = True

        def get_server_metadata(self):
            return {
                **super().get_server_metadata(),
                "policy_rng_seed": 0,
                "implementation": ROBODOJO_SHARED_IMPLEMENTATION,
                "max_batch": 2,
                "service_id": "shared-service",
                "session_id": self.session,
            }

    sessions = []

    def connect(**kwargs):
        assert kwargs == {"host": "127.0.0.1", "port": 18830, "startup_timeout_s": 180}
        sessions.append(SharedPeer(f"session-{len(sessions)}"))
        return sessions[-1]

    monkeypatch.setattr(serving, "connect_robodojo_policy", connect)
    prepared.raw["deployment"]["options"] = dict(EXTERNAL_POLICY)
    config = parse_run_config(prepared.raw)
    report = run_robotics_evaluation(config)
    rows = result_rows(config)
    assert report["coverage"]["valid_success"] == 2
    assert all(row["result"]["validity"] == "VALID" for row in rows)
    # No policy process is launched or stopped; each episode is one session on the service.
    assert peers.policies == [] and len(peers.workers) == 1
    assert len(sessions) == 2 and all(peer.closed and peer.index == 1 for peer in sessions)
    ordered = sorted(rows, key=lambda r: r["episode"]["rollout_index"])
    for row, peer in zip(ordered, sessions, strict=True):
        evidence = row["execution"]["boundaries"]["robodojo"]
        assert evidence["policy_metadata"]["session_id"] == peer.session
        identity = json.loads(Path(evidence["files"]["policy-identity.json"]["path"]).read_text())
        assert identity["service_id"] == "shared-service"
        assert identity["session_id"] == peer.session
    manifest = json.loads((Path(config.output.directory) / "run_manifest.json").read_text())
    assert manifest["deployment"]["type"] == "task_worker_shared_policy"


@pytest.fixture
def peers(monkeypatch):
    state = SimpleNamespace(
        workers=[],
        policies=[],
        launched=[],
        killed=[],
        native_failure=None,
        startup_failure=False,
        policy_failure=False,
        fail_finish=False,
        native_success=True,
        runtime_unstable=False,
        crash_after_finish=False,
    )

    class Worker(NativeRPC):
        def __init__(self, output, case):
            super().__init__()
            self.output, self.case = output, case
            output.mkdir(parents=True)
            self.episode_outputs = [output]

        def request(self, op, **kwargs):
            if op == "next_episode":
                self.calls.append((op, kwargs))
                assert not self.closed
                assert (self.output / "evaluation_outcome.json").exists()
                self.output = Path(kwargs["output"])
                self.case = json.loads(Path(kwargs["case_file"]).read_text())
                self.output.mkdir()
                self.episode_outputs.append(self.output)
                self.tick = 0
                return {"ready": True}
            if op == "metadata":
                return {
                    **super().request(op, **kwargs),
                    "max_episode_steps": TASK_HORIZONS[self.case["case"]["task"]]
                    + self.case.get("extra_episode_steps", 0),
                    "task": self.case["case"]["runtime_task"],
                    "harness_revision": REVISION,
                    "episode_lifecycle": "task",
                    "capture_lifecycle": "soft_reset_reuse_v1",
                }
            if op == "reset":
                assert kwargs["seed"] == self.case["case"]["layout_id"]
                if state.native_failure:
                    raise RuntimeError("RoboDojo: exhausted all layouts")
                return dict(
                    episode_id="native",
                    step_id=0,
                    instruction="build the tower",
                    metadata=dict(
                        eval_seed=0,
                        layout_id=kwargs["seed"] + getattr(state, "layout_offset", 0),
                        evaluation_case=self.case["identity"],
                        layout_selection="native_harness",
                        rollout_index=self.case["case"]["rollout_index"],
                    ),
                )
            if op == "finish_pilot":
                if state.fail_finish:
                    raise RuntimeError("finish ACK missing")
                complete = self.tick == 3
                self.write_outcome("native_completed" if complete else "budget_censored", complete)
                if state.crash_after_finish:
                    state.startup_failure = True
            if op == "chunk_step":
                reply = super().request(op, **kwargs)
                reply["steps"][0]["success"] = self.tick == 3 and state.native_success
                return reply
            return super().request(op, **kwargs)

        def write_outcome(self, status, complete):
            eligible = complete
            (self.output / "evaluation_outcome.json").write_text(
                json.dumps(
                    dict(
                        status=status,
                        complete=complete,
                        valid_for_success_rate=eligible,
                        native_success=state.native_success if eligible else None,
                        native_control_steps=self.tick,
                        native_step_limit=TASK_HORIZONS[self.case["case"]["task"]]
                        + self.case.get("extra_episode_steps", 0),
                        support_arm_unstable=state.runtime_unstable,
                    )
                )
            )

    class PolicyPeer(Policy):
        def __init__(self):
            super().__init__()
            self.closed = False
            self._ws = self

        def close(self):
            self.closed = True

        def get_server_metadata(self):
            return {**super().get_server_metadata(), "policy_rng_seed": 0}

        def infer(self, inputs):
            if state.policy_failure:
                raise RuntimeError("policy inference failed")
            return super().infer(inputs)

    class Process:
        def __init__(self, shutdown_timeout_s):
            self.pid = 10000 + len(state.launched)
            self.returncode = None

        def start(self, argv, **kwargs):
            state.launched.append(self)
            if argv[0] == "/prepared/worker":
                output = Path(argv[argv.index("--output") + 1])
                case = json.loads(Path(argv[argv.index("--case-file") + 1]).read_text())
                state.workers.append(Worker(output, case))
            else:
                state.policies.append(PolicyPeer())

        def poll(self):
            if state.startup_failure:
                self.returncode = 1
            return self.returncode

        def is_running(self):
            return self.poll() is None

        def close(self):
            self.returncode = -15
            state.killed.append(self.pid)

    monkeypatch.setattr(services, "_OwnedService", Process)
    monkeypatch.setattr(robodojo, "connect_robodojo", lambda **kw: state.workers[-1])
    monkeypatch.setattr(serving, "connect_robodojo_policy", lambda **kw: state.policies[-1])
    return state


def result_rows(config):
    return [
        json.loads(p.read_text())
        for p in sorted(Path(config.output.directory).glob("episodes/*/episode.json"))
    ]


@pytest.mark.parametrize("rollouts", [[1], [0, 2]])
def test_task_stream_rejects_skipped_layouts_before_start(prepared, peers, rollouts):
    prepared.raw["execution"]["coverage"]["rollouts"] = rollouts
    with pytest.raises(ValueError, match="contiguous layouts from zero"):
        run_robotics_evaluation(parse_run_config(prepared.raw))
    assert not peers.launched


def test_diagnostic_resume_plan_keeps_nonzero_slots(prepared):
    prepared.raw["execution"]["scope"] = "diagnostic"
    prepared.raw["execution"]["coverage"]["rollouts"] = [1, 2]
    command = prepared.raw["environment"]["options"]["backend"]["options"]["worker_command"]
    command.extend(["--resume-layout-cursor", "1"])
    config = parse_run_config(prepared.raw)
    plan = build_robotics_episode_plan(config, load_prepared_inputs(config), driver_identity="test")
    assert [episode.rollout_index for episode in plan] == [1, 2]
    prepared.raw["execution"]["coverage"]["rollouts"] = [1, 3]
    config = parse_run_config(prepared.raw)
    with pytest.raises(ValueError, match="contiguous layouts"):
        build_robotics_episode_plan(config, load_prepared_inputs(config), driver_identity="test")


def test_dead_task_worker_is_not_silently_recreated(prepared, peers):
    peers.crash_after_finish = True
    config = parse_run_config(prepared.raw)
    with pytest.raises(FatalRoboticsEvaluationError) as caught:
        run_robotics_evaluation(config)
    assert "task worker exited" in str(caught.value.__cause__)
    rows = sorted(result_rows(config), key=lambda row: row["episode"]["rollout_index"])
    assert [row["result"]["validity"] for row in rows] == [
        "VALID",
        "SYSTEM_INVALID",
    ]
    assert len(peers.workers) == len(peers.policies) == 1
    assert peers.workers[0].closed and peers.policies[0].closed
    assert len(peers.killed) == 2


def test_two_episodes_reuse_worker_and_export_distinct_native_evidence(prepared, peers):
    config = parse_run_config(prepared.raw)
    report = run_robotics_evaluation(config)
    rows = result_rows(config)
    assert len(rows) == 2
    assert len(peers.workers) == 1
    assert len(peers.policies) == 2
    assert all(p.closed and p.index == 1 for p in peers.policies)
    assert all(w.closed and w.tick == 3 for w in peers.workers)
    assert len(peers.killed) == 3
    worker = peers.workers[0]
    assert len(worker.episode_outputs) == len(set(worker.episode_outputs)) == 2
    assert sum(op == "next_episode" for op, _ in worker.calls) == 1
    assert all(
        json.loads((output / "evaluation_outcome.json").read_text())["native_control_steps"] == 3
        for output in worker.episode_outputs
    )
    assert report["coverage"]["valid_success"] == 2
    assert report["coverage"]["rejected"] == 0
    assert all(row["result"]["validity"] == "VALID" for row in rows)
    assert all(row["result"]["outcome"] == "SUCCESS" for row in rows)
    assert all(
        row["execution"]["boundaries"]["robodojo"]["native_outcome"]["status"] == "native_completed"
        for row in rows
    )


def test_extended_preparation_reaches_plan_worker_sidecar_and_verified_result(
    prepared, peers, tmp_path
):
    dataset = prepare_robodojo.prepare(
        native_checkout=Path(os.environ["APOLLO_ROBODOJO_CHECKOUT"]),
        output_root=tmp_path / "extended-data",
        output_format=OutputFormat.JSONL,
        extra_episode_steps=1000,
    )
    raw = copy.deepcopy(prepared.raw)
    raw["dataset"].update(
        path=str(dataset.public_splits["test"]),
        task_payload_path=str(dataset.private_splits["test"]),
    )
    raw["evaluation_profile"]["suites"][0]["policy_horizon"] = 3000
    config = parse_run_config(raw)
    plan = build_robotics_episode_plan(config, load_prepared_inputs(config), driver_identity="test")
    assert len(plan) == 2 and all(s.policy_horizon == 2050 for s in plan)
    report = run_robotics_evaluation(config)
    assert report["coverage"]["valid_success"] == 2
    assert report["coverage"]["invalid"] == report["coverage"]["rejected"] == 0
    for worker in peers.workers:
        for output in worker.episode_outputs:
            case = json.loads((output.parent / "case.json").read_text())
            assert case["extra_episode_steps"] == 1000
            result = json.loads((output / "evaluation_outcome.json").read_text())
            assert result["native_step_limit"] == 2050
    assert all(r["episode"]["policy_horizon"] == 2050 for r in result_rows(config))
    assert all(r["result"]["validity"] == "VALID" for r in result_rows(config))
    assert all(w.closed for w in peers.workers) and all(p.closed for p in peers.policies)


def test_extended_budget_cannot_be_silently_clipped_by_profile(prepared, tmp_path):
    dataset = prepare_robodojo.prepare(
        native_checkout=Path(os.environ["APOLLO_ROBODOJO_CHECKOUT"]),
        output_root=tmp_path / "extended-data",
        output_format=OutputFormat.JSONL,
        extra_episode_steps=1000,
    )
    raw = copy.deepcopy(prepared.raw)
    raw["dataset"].update(
        path=str(dataset.public_splits["test"]),
        task_payload_path=str(dataset.private_splits["test"]),
    )
    config = parse_run_config(raw)
    with pytest.raises(ValueError, match="extended horizon exceeds"):
        build_robotics_episode_plan(config, load_prepared_inputs(config), driver_identity="test")


@pytest.mark.parametrize(
    ("tasks", "rollouts", "episode_count"),
    [
        (["robodojo:6:build_tower", "robodojo:7:make_kong"], [0, 1], 4),
        (["robodojo:3:arrange_largest_number"], "all", 6),
    ],
)
def test_task_or_variant_change_releases_previous_worker(
    prepared, peers, tasks, rollouts, episode_count
):
    prepared.raw["execution"]["coverage"].update(tasks=tasks, rollouts=rollouts)
    report = run_robotics_evaluation(parse_run_config(prepared.raw))
    assert report["coverage"]["valid_success"] == episode_count
    assert len(peers.workers) == 2
    assert all(worker.closed for worker in peers.workers)
    assert len(peers.policies) == episode_count
    assert len(peers.killed) == episode_count + 2
    assert all(len(worker.episode_outputs) == episode_count // 2 for worker in peers.workers)


def test_short_budget_is_censored_not_native_completion(prepared, peers):
    raw = prepared.raw
    raw["evaluation_profile"]["profile_id"] = "robodojo_smoke"
    raw["evaluation_profile"]["suites"][0]["policy_horizon"] = 1
    config = parse_run_config(raw)
    report = run_robotics_evaluation(config)
    rows = result_rows(config)
    assert len(rows) == 2
    assert all("budget_censored" in json.dumps(row) for row in rows)
    assert all(row["result"]["validity"] == "EVIDENCE_INVALID" for row in rows)
    assert all(row["result"]["outcome"] is None for row in rows)
    assert all(w.tick == 1 and w.closed for w in peers.workers)
    assert "native_completed" not in json.dumps(report)
    assert report["coverage"]["invalid"] == 2
    assert report["coverage"]["rejected"] == 0


def test_native_terminal_failure_remains_a_measured_failure(prepared, peers):
    peers.native_success = False
    report = run_robotics_evaluation(parse_run_config(prepared.raw))
    assert report["coverage"]["valid_failure"] == 2
    assert report["coverage"]["rejected"] == 0


def test_native_completed_support_arm_failure_keeps_harness_denominator(prepared, peers):
    peers.runtime_unstable = True
    peers.native_success = False
    config = parse_run_config(prepared.raw)
    report = run_robotics_evaluation(config)
    rows = result_rows(config)
    assert report["coverage"]["valid_failure"] == 2
    assert report["coverage"]["invalid"] == 0
    for row in rows:
        assert row["result"]["policy_steps"] == 3
        assert row["result"]["validity"] == "VALID"
        assert row["result"]["outcome"] == "FAILURE"
        assert (
            row["execution"]["boundaries"]["robodojo"]["native_outcome"]["status"]
            == "native_completed"
        )


@pytest.mark.parametrize("failure", ["native_failure", "startup_failure", "fail_finish"])
def test_failed_episode_releases_services_and_preserves_invalid_record(prepared, peers, failure):
    setattr(peers, failure, True)
    config = parse_run_config(prepared.raw)
    with pytest.raises(FatalRoboticsEvaluationError) as caught:
        run_robotics_evaluation(config)
    assert len(result_rows(config)) == 1
    if failure == "fail_finish":
        assert "finish ACK missing" in str(caught.value.__cause__)
        row = result_rows(config)[0]
        assert row["result"]["failure_stage"] == "finalization"
        assert row["result"]["policy_steps"] == 3
    assert len(peers.killed) == len(peers.launched)
    assert all(w.closed for w in peers.workers) if failure != "startup_failure" else True
    assert all("INVALID" in json.dumps(row) for row in result_rows(config))


def test_worker_exit_during_connection_closes_peer_before_use(prepared, peers, monkeypatch):
    def connect(**kwargs):
        peers.startup_failure = True
        return peers.workers[-1]

    monkeypatch.setattr(robodojo, "connect_robodojo", connect)
    with pytest.raises(FatalRoboticsEvaluationError) as caught:
        run_robotics_evaluation(parse_run_config(prepared.raw))
    assert "worker exited during startup: 1" in str(caught.value.__cause__)
    (worker,) = peers.workers
    assert worker.closed
    assert not worker.calls
    assert len(peers.killed) == len(peers.launched)


@pytest.mark.parametrize("fail_finish", [False, True])
def test_finalization_cleanup_failure_stops_rollouts_and_preserves_first_error(
    prepared, peers, monkeypatch, fail_finish
):
    peers.fail_finish = fail_finish
    prepared.raw["deployment"]["options"]["reuse_for_task"] = False
    close = serving.RoboDojoPolicy.close
    failure = OSError("policy cleanup failed")
    failed = False

    def fail_close_once(policy):
        nonlocal failed
        close(policy)
        if peers.policies and not failed:
            failed = True
            raise failure

    monkeypatch.setattr(serving.RoboDojoPolicy, "close", fail_close_once)
    config = parse_run_config(prepared.raw)
    with pytest.raises(FatalRoboticsEvaluationError) as caught:
        run_robotics_evaluation(config)

    expected = "finish ACK missing" if fail_finish else "policy cleanup failed"
    assert expected in str(caught.value.__cause__)
    rows = result_rows(config)
    assert len(rows) == 1
    assert rows[0]["result"]["failure_stage"] == "finalization"
    assert rows[0]["result"]["policy_steps"] == 3
    evidence = rows[0]["execution"]["boundaries"]["robodojo"]
    assert any("policy cleanup failed" in error for error in evidence["cleanup_errors"])
    assert evidence["files"]["case.json"]
    assert len(peers.workers) == len(peers.policies) == 1
    assert peers.workers[0].closed and peers.policies[0].closed
    assert len(peers.killed) == len(peers.launched)


@pytest.mark.parametrize("failure", ["port", "case_sidecar"])
def test_reset_acquisition_failure_is_fatal_before_native_start(
    prepared, peers, monkeypatch, failure
):
    if failure == "port":

        def fail_port(*_args, **_kwargs):
            raise OSError("port unavailable")

        monkeypatch.setattr(robodojo, "_wait_for_available_port", fail_port)
    else:
        write_text = Path.write_text
        failed = False

        def fail_case_sidecar(path, contents, *args, **kwargs):
            nonlocal failed
            if path.name == "case.json" and not failed:
                failed = True
                raise OSError("case sidecar unavailable")
            return write_text(path, contents, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", fail_case_sidecar)

    config = parse_run_config(prepared.raw)
    with pytest.raises(FatalRoboticsEvaluationError) as caught:
        run_robotics_evaluation(config)

    rows = sorted(result_rows(config), key=lambda row: row["episode"]["rollout_index"])
    assert isinstance(caught.value.__cause__, OSError)
    assert len(rows) == 1
    assert rows[0]["episode"]["rollout_index"] == 0
    assert rows[0]["result"]["validity"] == "SYSTEM_INVALID"
    assert rows[0]["result"]["failure_stage"] == "reset"
    assert rows[0]["result"]["policy_steps"] == 0
    assert peers.launched == peers.killed == []


def test_reused_worker_is_released_when_next_episode_sidecar_fails(prepared, peers, monkeypatch):
    prepared.raw["execution"]["coverage"]["rollouts"] = [0, 1, 2]
    write_text = Path.write_text
    case_sidecars = 0

    def fail_second_case_sidecar(path, contents, *args, **kwargs):
        nonlocal case_sidecars
        if path.name == "case.json":
            case_sidecars += 1
            if case_sidecars == 2:
                raise OSError("case sidecar unavailable")
        return write_text(path, contents, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_second_case_sidecar)
    config = parse_run_config(prepared.raw)

    with pytest.raises(FatalRoboticsEvaluationError) as caught:
        run_robotics_evaluation(config)

    rows = sorted(result_rows(config), key=lambda row: row["episode"]["rollout_index"])
    assert isinstance(caught.value.__cause__, OSError)
    assert [(row["episode"]["rollout_index"], row["result"]["validity"]) for row in rows] == [
        (0, "VALID"),
        (1, "SYSTEM_INVALID"),
    ]
    assert len(peers.workers) == len(peers.policies) == 1
    assert peers.workers[0].closed and peers.policies[0].closed
    assert len(peers.launched) == len(peers.killed) == 2


def test_policy_failure_stops_after_persisting_and_releasing_the_first_episode(prepared, peers):
    peers.policy_failure = True
    config = parse_run_config(prepared.raw)
    with pytest.raises(FatalRoboticsEvaluationError, match="quarantined"):
        run_robotics_evaluation(config)
    rows = result_rows(config)
    assert len(rows) == 1
    assert rows[0]["result"]["validity"] == "SYSTEM_INVALID"
    assert len(peers.launched) == len(peers.killed) == 2
    assert all(p.closed for p in peers.policies)
    assert peers.workers[0].closed


def test_agent_recipe_publishes_dual_arm_tools_and_rejects_single_arm_review(prepared, monkeypatch):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_BASE_URL", "http://localhost:18838/v1")
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "local-vision-model")
    raw = compose_config_mapping(Path("examples/robotics/configs/runs/robodojo_pi05_agentic.yaml"))
    validate_composition_config(parse_run_config(raw))
    runtime = raw["runtimes"]["robot_agent"]["options"]
    runtime["model"] = "gpt-6-astra"
    validate_composition_config(parse_run_config(raw))
    runtime["tools"] = ["control_arm", "vla_act"]
    raw["driver"]["options"]["vla_review"] = True
    with pytest.raises(ConfigError, match="single-arm reviewed"):
        validate_composition_config(parse_run_config(raw))


def test_claude_code_recipe_grants_the_robodojo_default_tool_set(prepared):
    raw = compose_config_mapping(
        Path("examples/robotics/configs/runs/robodojo_claude_code_agentic.yaml")
    )
    validate_composition_config(parse_run_config(raw))
    runtime = raw["runtimes"]["robot_agent"]["options"]
    assert runtime["agent"] == "claude_code"
    assert runtime["session"]["effort"] == "xhigh"
    assert len(runtime["tools"]) == 9 and "finish" not in runtime["tools"]
    assert raw["driver"]["options"]["max_vla_actions"] == 50


def test_monocular_depth_grants_depth_tools_only_in_the_rgb_calibration_setting(
    prepared, monkeypatch
):
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_BASE_URL", "http://localhost:18838/v1")
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "fixture-model")
    raw = compose_config_mapping(Path("examples/robotics/configs/runs/robodojo_pi05_agentic.yaml"))
    raw["runtimes"]["robot_agent"]["options"]["tools"].append("locate_objects")
    backend = raw["environment"]["options"]["backend"]["options"]
    backend.pop("enable_depth", None)
    with pytest.raises(ConfigError, match="monocular_depth"):
        validate_composition_config(parse_run_config(raw))
    backend["monocular_depth"] = {"code": "/models/da2", "weights": "/models/da2.pth"}
    with pytest.raises(ConfigError, match="enable_calibration"):
        validate_composition_config(parse_run_config(raw))
    backend["enable_calibration"] = True
    validate_composition_config(parse_run_config(raw))
    backend["enable_depth"] = True
    with pytest.raises(ConfigError, match="without enable_depth"):
        validate_composition_config(parse_run_config(raw))


def test_general_served_recipe_grants_only_the_generic_interface(prepared, monkeypatch):
    raw = compose_config_mapping(
        Path("examples/robotics/configs/runs/robodojo_general_served.yaml")
    )
    validate_composition_config(parse_run_config(raw))
    runtime = raw["runtimes"]["robot_agent"]["options"]
    assert runtime["agent"] == "served"
    assert set(runtime["tools"]) == {
        "view_env_state",
        "view_camera_meta",
        "inspect_image",
        "review_history",
        "control_arm",
        "finish",
    }
    backend = raw["environment"]["options"]["backend"]["options"]
    assert backend["enable_calibration"] is True and not backend.get("enable_depth", False)
    profile = raw["evaluation_profile"]
    assert profile["profile_id"] == "robodojo_fast10_v1"
    assert (profile["prediction_horizon"], profile["replan_steps"]) == (50, 10)
    assert profile["episode_timeout_s"] == 6000
    # Episodes attach to the shared VLA service instead of each starting one.
    assert raw["deployment"]["options"]["lifecycle"] == "external"
    assert "command" not in raw["deployment"]["options"]


def test_next_episode_can_reuse_a_retired_worker_port(prepared, peers):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        listener.listen()
        with socket.create_connection(("127.0.0.1", port)) as client:
            accepted, _ = listener.accept()
            accepted.close()
            assert client.recv(1) == b""
    prepared.raw["environment"]["options"]["backend"]["options"]["port"] = port
    report = run_robotics_evaluation(parse_run_config(prepared.raw))
    assert report["coverage"]["valid_success"] == 2


@pytest.mark.parametrize("exits_before_close", [False, True])
def test_cleanup_kills_descendant_when_launcher_exits_first(tmp_path, exits_before_close):
    ready = tmp_path / "descendant-ready"
    marker = tmp_path / "descendant-finished"
    child_code = (
        "import signal,time,pathlib;signal.signal(signal.SIGTERM,signal.SIG_IGN);"
        f"pathlib.Path({str(ready)!r}).touch();time.sleep(2);"
        f"pathlib.Path({str(marker)!r}).touch()"
    )
    parent_code = (
        "import pathlib, subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}])\n"
        f"while not pathlib.Path({str(ready)!r}).exists(): time.sleep(0.01)\n"
        + ("sys.exit(17)\n" if exits_before_close else "time.sleep(5)\n")
    )
    runtime = services.ManagedProcesses(shutdown_timeout_s=1.0 if exits_before_close else 0.1)
    try:
        process = runtime.spawn(tmp_path, "worker", [sys.executable, "-c", parent_code])
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists()
        if exits_before_close:
            while services.service_is_running(process) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not services.service_is_running(process)
            assert process.poll() is None, "the group is still being settled"
        else:
            assert process.poll() is None
        runtime.close()
        # A leaked child writes this marker even if its launcher exited correctly.
        time.sleep(2.1)
        assert not marker.exists()
        if exits_before_close:
            assert process.returncode == 17
        else:
            assert process.returncode is not None
    finally:
        runtime.close()


def test_slow_worker_startup_preserves_the_rpc_budget(prepared, peers, monkeypatch):
    prepared.raw["execution"]["coverage"]["rollouts"] = [0]
    worker = prepared.raw["environment"]["options"]["backend"]["options"]
    worker.update(startup_timeout_s=300, timeout_s=300)
    clock = iter((0.0, 299.0))
    monkeypatch.setattr(
        robodojo,
        "time",
        SimpleNamespace(monotonic=lambda: next(clock, 299.0), sleep=lambda _: None),
    )
    connections = []

    def connect(**kwargs):
        connections.append(kwargs)
        return peers.workers[-1]

    monkeypatch.setattr(robodojo, "connect_robodojo", connect)
    report = run_robotics_evaluation(parse_run_config(prepared.raw))
    assert report["coverage"]["valid_success"] == 1
    assert connections[0]["connect_timeout_s"] == 1
    assert connections[0]["timeout_s"] == 300


@pytest.mark.parametrize("primitives", [(), ("set_gripper", "retreat", "move_to", "rotate_wrist")])
def test_agent_composition_reuses_resolved_runtime_and_publishes_both_arms(
    prepared, monkeypatch, primitives
):
    import alphaapollo.workflows.setup.runtime as runtime_resources
    from alphaapollo.workflows.setup.robotics import methods
    from alphaapollo.workflows.setup.robotics.resources import compose_robotics_evaluation_resources

    raw = copy.deepcopy(prepared.raw)
    raw["driver"] = {
        "type": "agent",
        "options": {"runtime": "robot_agent", "system_prompt": "Control both arms."},
    }
    raw["runtimes"] = {
        "robot_agent": {
            "type": "alphaapollo",
            "options": {
                "backend": {"type": "fake", "options": {}},
                "model": "fixture-model",
                "tools": ["control_arm", "vla_act", "finish", *primitives],
            },
        }
    }
    resolved = []
    constructed = []
    validate = methods._validate_agent_method_options
    build = runtime_resources._build_runtime

    def capture_validation(config):
        spec = validate(config)
        resolved.append(spec)
        return spec

    def capture_construction(spec, **kwargs):
        constructed.append((spec, kwargs["tools"]))
        return build(spec, **kwargs)

    monkeypatch.setattr(methods, "_validate_agent_method_options", capture_validation)
    monkeypatch.setattr(runtime_resources, "_build_runtime", capture_construction)
    with compose_robotics_evaluation_resources(parse_run_config(raw)):
        assert len(resolved) == len(constructed) == 1
        spec, tools = constructed[0]
        assert spec is resolved[0].runtime_spec
        control = next(
            tool["function"] for tool in tools if tool["function"]["name"] == "control_arm"
        )
        targets = control["parameters"]["properties"]["targets"]
        assert set(targets["properties"]) == {"left", "right"}
        assert set(targets["required"]) == {"left", "right"}
        for tool_id in primitives:
            parameters = next(
                tool["function"]["parameters"]
                for tool in tools
                if tool["function"]["name"] == tool_id
            )
            assert "arm" in parameters["required"]
            assert parameters["properties"]["arm"]["enum"] == ["left", "right"]
            assert set(parameters["properties"]["other_grippers_closed"]["properties"]) == {
                "left",
                "right",
            }


def test_operator_hybrid_recipe_uses_independent_config_and_shared_episode(prepared, monkeypatch):
    import alphaapollo.workflows.setup.runtime as runtime
    from alphaapollo.domains.robotics.policy.adapters.robodojo_openpi import ACTION_LAYOUT
    from alphaapollo.workflows.robotics import compose_robotics_evaluation_resources
    from alphaapollo.workflows.setup.robotics import providers
    from alphaapollo.workflows.setup.robotics.config import RoboticsRunConfig

    monkeypatch.setenv("APOLLO_ROBODOJO_PUBLIC_TASK", str(prepared.dataset.public_splits["test"]))
    monkeypatch.setenv("APOLLO_ROBODOJO_PRIVATE_TASK", str(prepared.dataset.private_splits["test"]))
    monkeypatch.setenv("APOLLO_ROBODOJO_TASK_ID", "robodojo:6:build_tower")
    raw = compose_config_mapping(Path("examples/robotics/configs/runs/robodojo_gpt_hybrid.yaml"))
    config = parse_run_config(raw)
    assert isinstance(config, RoboticsRunConfig)
    validate_composition_config(config)
    plan = build_robotics_episode_plan(
        config, load_prepared_inputs(config), driver_identity="hybrid-fixture"
    )
    assert len(plan) == 1
    closed = []
    monkeypatch.setattr(
        providers,
        "_RoboDojoPolicyConnection",
        lambda *a, **k: SimpleNamespace(
            action_layout=ACTION_LAYOUT,
            infer=lambda **kwargs: None,
            close=lambda: closed.append(True),
        ),
    )
    monkeypatch.setattr(
        runtime, "_build_runtime", lambda *a, **k: (SimpleNamespace(close=lambda: None), None)
    )
    with compose_robotics_evaluation_resources(config) as owned:
        assert set(owned.method["tools"]) == {"control_arm", "vla_act"}
        assert owned.checkpoint_identity_verified is False
        assert owned.backend_identity["type"] == "robodojo"
    assert closed == [True]


def test_operator_policy_rejects_a_non_native_horizon_before_connecting(prepared, monkeypatch):
    monkeypatch.setenv("APOLLO_ROBODOJO_PUBLIC_TASK", str(prepared.dataset.public_splits["test"]))
    monkeypatch.setenv("APOLLO_ROBODOJO_PRIVATE_TASK", str(prepared.dataset.private_splits["test"]))
    monkeypatch.setenv("APOLLO_ROBODOJO_TASK_ID", "robodojo:6:build_tower")
    raw = compose_config_mapping(Path("examples/robotics/configs/runs/robodojo_gpt_hybrid.yaml"))
    raw["evaluation_profile"]["prediction_horizon"] = 15
    with pytest.raises(ConfigError, match="50-action chunks"):
        validate_composition_config(parse_run_config(raw))


@pytest.mark.parametrize("missing", ["harness_revision", "episode_lifecycle", "capture_lifecycle"])
def test_legacy_worker_is_rejected_before_native_reset(prepared, peers, monkeypatch, missing):
    original_connect = robodojo.connect_robodojo

    def connect(**kwargs):
        worker = original_connect(**kwargs)
        request = worker.request

        def legacy(op, **args):
            reply = request(op, **args)
            if op == "metadata":
                reply.pop(missing, None)
            return reply

        worker.request = legacy
        return worker

    monkeypatch.setattr(robodojo, "connect_robodojo", connect)
    config = parse_run_config(prepared.raw)
    with pytest.raises(FatalRoboticsEvaluationError):
        run_robotics_evaluation(config)
    assert len(result_rows(config)) == 1
    assert all(not any(op == "reset" for op, _ in worker.calls) for worker in peers.workers)
    assert not peers.policies
    assert any("Apollo harness worker" in json.dumps(row) for row in result_rows(config))
    # Once a stream fails, later episodes must not silently restart it.
    assert len(peers.workers) == 1


@pytest.mark.parametrize("strict", [False, True])
def test_exact_layout_configuration_reaches_managed_worker_before_any_policy_action(
    prepared, peers, strict
):
    peers.layout_offset = 1
    prepared.raw["environment"]["options"]["backend"]["options"]["require_exact_layout"] = strict
    config = parse_run_config(prepared.raw)
    if strict:
        with pytest.raises(FatalRoboticsEvaluationError) as caught:
            run_robotics_evaluation(config)
        assert "replacement layout" in str(caught.value.__cause__)
        rows = result_rows(config)
        assert len(rows) == 1
        assert rows[0]["result"]["failure_stage"] == "reset"
        assert rows[0]["result"]["outcome"] is None
        assert all(w.tick == 0 and w.closed for w in peers.workers)
        assert all(p.index == 0 and p.closed for p in peers.policies)
    else:
        report = run_robotics_evaluation(config)
        assert report["coverage"]["valid_success"] == 2
    assert all(w.closed for w in peers.workers)
    assert all(p.closed for p in peers.policies)


@pytest.mark.parametrize("value", [None, 1, "true"])
def test_exact_layout_configuration_rejects_non_boolean_before_launch(prepared, peers, value):
    prepared.raw["environment"]["options"]["backend"]["options"]["require_exact_layout"] = value
    with pytest.raises(ValueError, match="require_exact_layout must be a boolean"):
        run_robotics_evaluation(parse_run_config(prepared.raw))
    assert not peers.launched


def test_memory60_external_policy_is_rejected_before_resource_acquisition(prepared):
    raw = compose_config_mapping(Path("examples/robotics/configs/runs/robodojo_memory_direct.yaml"))
    raw["deployment"]["options"] = dict(EXTERNAL_POLICY)
    with pytest.raises(ConfigError, match="Memory60 task-scoped RNG"):
        validate_composition_config(parse_run_config(raw))


def test_memory60_managed_task_session_remains_supported(prepared):
    raw = compose_config_mapping(Path("examples/robotics/configs/runs/robodojo_memory_direct.yaml"))
    config = parse_run_config(raw)
    validate_composition_config(config)
    assert config.deployment.options["reuse_for_task"] is True
