"""RoboDojo service ownership and port assignment on the shared task scheduler."""

import copy
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.records import read_episode, read_robotics_episode_plan
from alphaapollo.workflows.setup.robotics.resources import (
    compose_robotics_evaluation_resources,
    validate_composition_config,
)
from alphaapollo.workflows.setup.robotics.robodojo import RoboDojoWorkerAssignment
from tests.integration.workflows import test_robodojo_evaluation

prepared = test_robodojo_evaluation.prepared
requires_parallel_workers = pytest.mark.skipif(
    os.name != "posix" or not hasattr(os, "WNOWAIT") or not callable(getattr(os, "waitid", None)),
    reason="parallel workers require POSIX process groups and waitid/WNOWAIT",
)


RUNS = Path(__file__).resolve().parents[3] / "examples/robotics/configs/runs"


def _records(root):
    manifest, plan = read_robotics_episode_plan(root)
    readbacks = [
        read_episode(
            root,
            entry,
            manifest_digest=plan["run_manifest_digest"],
            evaluator_identity=manifest["evaluator"]["identity"],
        )
        for entry in plan["entries"]
    ]
    assert all(item.rejection is None for item in readbacks)
    return plan, [item.record for item in readbacks]


def parallel_config(prepared):
    raw = copy.deepcopy(prepared.raw)
    raw["execution"].update(concurrency=2, task_timeout_s=30)
    # Configuration tests need disjoint numerical ranges. Tests that bind real
    # sockets reserve a new contiguous worker range and service port.
    raw["environment"]["options"]["backend"]["options"]["port"] = 18830
    raw["deployment"]["options"].update(port=18840, shared=True, max_batch=4, window_ms=10)
    return raw


def test_episode_mode_rejects_native_layout_skip_stream(prepared):
    raw = parallel_config(prepared)
    raw["execution"].update(parallel_unit="episode", task_timeout_s=None, worker_timeout_s=30)
    with pytest.raises(ConfigError, match="verified layout-skip state"):
        validate_composition_config(parse_robotics_run_config(raw))


@pytest.mark.parametrize(
    "case",
    [
        "overlap",
        "overflow",
        "batch_zero",
        "window_nan",
        "queue_small",
        "reuse",
        "serial",
        "no_shared",
        "batch_override",
        "agent",
    ],
)
def test_shared_configuration_rejects_conflicts_before_start(prepared, case):
    raw = parallel_config(prepared)
    worker = raw["environment"]["options"]["backend"]["options"]
    policy = raw["deployment"]["options"]
    if case == "overlap":
        policy["port"] = worker["port"] + 1
    elif case == "overflow":
        worker["port"] = 65535
    elif case == "batch_zero":
        policy["max_batch"] = 0
    elif case == "window_nan":
        policy["window_ms"] = float("nan")
    elif case == "queue_small":
        policy["max_pending"] = 1
    elif case == "reuse":
        policy["reuse_for_task"] = True
    elif case == "serial":
        raw["execution"].update(concurrency=1, task_timeout_s=None)
    elif case == "no_shared":
        policy["shared"] = False
    elif case == "batch_override":
        policy["command"].append("--max-batch=0")
    else:
        raw["driver"]["type"] = "agent"
    with pytest.raises((ConfigError, ValueError)):
        validate_composition_config(parse_robotics_run_config(raw))


@requires_parallel_workers
def test_worker_ports_do_not_change_manifest_identity_or_own_the_policy(prepared, tmp_path):
    config = parse_robotics_run_config(parallel_config(prepared))
    validate_composition_config(config)
    first_port = config.environment.options["backend"]["options"]["port"]
    with compose_robotics_evaluation_resources(config, root=tmp_path / "run") as parent:
        assert parent.deployment_identity["type"] == "task_worker_shared_batch_policy"
        with pytest.raises(RuntimeError, match="scheduler worker assignment"):
            parent.activate_backend()
        with compose_robotics_evaluation_resources(
            config,
            root=tmp_path / "run",
            robodojo_worker=RoboDojoWorkerAssignment(first_port + 1, "test-owned-service"),
        ) as child:
            assert child.deployment_identity == parent.deployment_identity
            assert child.backend_identity == parent.backend_identity
            backend = child.activate_backend()
            assert backend.worker["port"] == first_port + 1
            assert not backend._processes.isolate_processes
            assert backend.policy.server_id == "test-owned-service"
            assert not backend.policy._processes.active


def test_shared_session_close_cannot_stop_owned_server(tmp_path, monkeypatch):
    from alphaapollo.domains.robotics.policy.serving import robodojo

    metadata = {"policy_rng_seed": 0, "session_id": "worker-connection"}
    peer = Mock(get_server_metadata=lambda: metadata)
    adapter = Mock()
    adapter.infer.return_value.metadata = {
        "inference_session_id": "worker-connection",
        "inference_index": 0,
    }
    monkeypatch.setattr(robodojo, "connect_robodojo_policy", lambda **kw: peer)
    monkeypatch.setattr(robodojo, "RoboDojoOpenPIAdapter", lambda **kw: adapter)
    policy = robodojo.RoboDojoPolicy(
        options={
            "port": 18000,
            "startup_timeout_s": 1,
            "shutdown_timeout_s": 1,
            "checkpoint_sha256": "a" * 64,
            "infer_timeout_s": 1,
        },
        load_artifact=Mock(),
        server_id="owned-by-parent",
    )
    policy._processes.spawn = Mock(side_effect=AssertionError("must not launch"))
    policy.start(tmp_path)
    policy.infer(observation=Mock(), prompt="test")
    adapter.infer.assert_called_once()
    policy.close()
    assert not policy.active and policy.metadata is None
    peer._ws.close.assert_called_once()


@requires_parallel_workers
@pytest.mark.parametrize("failure", ["", "worker", "model"])
def test_real_task_processes_share_one_policy_and_persist_every_episode(
    prepared, monkeypatch, failure
):
    pytest.importorskip("openpi_client")
    from alphaapollo.workflows.robotics import run_robotics_evaluation
    from alphaapollo.workflows.setup.robotics import parallel

    raw = parallel_config(prepared)
    raw["execution"]["coverage"]["tasks"] = ["robodojo:0:organize_table", "robodojo:6:build_tower"]
    command = [sys.executable, "-m", "tests.integration.workflows.robodojo_parallel_fixture"]
    worker = raw["environment"]["options"]["backend"]["options"]
    policy = raw["deployment"]["options"]
    worker["worker_command"] = command + ["worker"]
    policy["command"] = command + ["policy"]
    # Hold all three ports while choosing a contiguous free worker range.
    for _ in range(100):
        with socket.socket() as first, socket.socket() as second, socket.socket() as service:
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            try:
                second.bind(("127.0.0.1", port + 1))
                service.bind(("127.0.0.1", 0))
            except OSError:
                continue
            worker["port"], policy["port"] = port, service.getsockname()[1]
            break
    else:
        pytest.fail("Could not reserve worker ports")
    policy.update(startup_timeout_s=10, infer_timeout_s=5, shutdown_timeout_s=1, window_ms=100)
    worker.update(startup_timeout_s=10, timeout_s=5)
    original = subprocess.Popen

    def launch(argv, **kwargs):
        if argv[1:3] == ["-m", parallel.__name__]:
            argv = command + ["task", argv[3]]
        return original(argv, **kwargs)

    monkeypatch.setattr(parallel.subprocess, "Popen", launch)
    monkeypatch.setenv("ROBODOJO_TEST_FAILURE", failure)
    config = parse_robotics_run_config(raw)
    root = config.output.directory
    if failure:
        with pytest.raises(RuntimeError):
            run_robotics_evaluation(config)
        assert not (root / "report.json").exists()
    else:
        report = run_robotics_evaluation(config)
        _, records = _records(root)
        assert len(records) == 4 and all(record.correct for record in records)
        assert report["accounting"]["resumed_episode_ids"] == []
    ledger = json.loads((root / "parallel_execution.json").read_text())
    assert ledger["status"] == ("FAILED" if failure else "COMPLETE")
    assert {task["worker_port"] for task in ledger["tasks"]} == {port, port + 1}
    for path in root.glob("native/*/worker/process_group"):
        assert int(path.read_text()) in {task["pid"] for task in ledger["tasks"]}
    for path in root.glob("native/*/worker/pid"):
        with pytest.raises(ProcessLookupError):
            os.kill(int(path.read_text()), 0)
    for endpoint in (port, port + 1, policy["port"]):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", endpoint))
    if failure:
        assert any(
            f"Constructed {failure} failure" in path.read_text() for path in root.rglob("*.log")
        )
        return
    identities = [
        json.loads(path.read_text()) for path in root.glob("native/*/policy-identity.json")
    ]
    assert len(identities) == 4
    assert len({value["session_id"] for value in identities}) == 4
    assert all(value["session_id"] == value["inference_session_id"] for value in identities)
    assert all(value["first_inference_index"] == 0 for value in identities)
    assert {value["server_id"] for value in identities} == {ledger["shared_policy"]["server_id"]}
    stats = json.loads((root / "shared_policy/stats.json").read_text())
    assert stats["requests"] == 4


@requires_parallel_workers
@pytest.mark.skipif(
    not (RUNS / "robodojo_pi05_parallel.yaml").is_file(),
    reason="Recipe is not part of every distribution",
)
def test_parallel_recipe_composes(prepared):
    from alphaapollo.workflows.config import compose_config_mapping

    path = Path("examples/robotics/configs/runs/robodojo_pi05_parallel.yaml")
    config = parse_robotics_run_config(compose_config_mapping(path))
    validate_composition_config(config)
    assert config.deployment.options["shared"] is True
    assert config.execution.concurrency == config.deployment.options["max_batch"] == 2


def native_config(prepared, harness_port=18841):
    raw = parallel_config(prepared)
    raw["deployment"]["options"]["harness_port"] = harness_port
    raw["execution"].update(engine="harness", harness_endpoint=f"ws://127.0.0.1:{harness_port}")
    return raw


@pytest.mark.parametrize(
    "case",
    [
        "not_shared",
        "no_port",
        "endpoint",
        "episode_unit",
        pytest.param("port_clash", marks=requires_parallel_workers),
        pytest.param("legacy_port", marks=requires_parallel_workers),
    ],
)
def test_native_engine_requires_the_run_owned_harness_service(prepared, case):
    raw = native_config(prepared)
    policy = raw["deployment"]["options"]
    if case == "not_shared":
        policy.pop("shared")
        policy.pop("max_batch")
        policy.pop("window_ms")
        raw["execution"]["concurrency"] = 1
        raw["execution"].pop("task_timeout_s")
        match = "requires deployment.options.shared=true|Batch options require"
    elif case == "no_port":
        policy.pop("harness_port")
        match = "requires deployment.options.harness_port"
    elif case == "endpoint":
        raw["execution"]["harness_endpoint"] = "ws://127.0.0.1:18842"
        match = "harness_endpoint="
    elif case == "episode_unit":
        raw["execution"].update(parallel_unit="episode", task_timeout_s=None, worker_timeout_s=30)
        match = "parallel_unit='task'|layout-skip"
    elif case == "port_clash":
        policy["harness_port"] = policy["port"]
        raw["execution"]["harness_endpoint"] = f"ws://127.0.0.1:{policy['port']}"
        match = "harness_port must be a distinct"
    else:
        raw["execution"].update(engine="alphaapollo")
        raw["execution"].pop("harness_endpoint")
        match = "harness_port requires execution.engine"
    with pytest.raises(ConfigError, match=match):
        validate_composition_config(parse_robotics_run_config(raw))


@requires_parallel_workers
def test_native_engine_accepts_the_shared_recipe_and_binds_its_endpoint(prepared):
    from alphaapollo.workflows.setup.robotics.jobs import (
        parallel_identity,
        validate_parallel_config,
    )

    config = parse_robotics_run_config(native_config(prepared))
    validate_parallel_config(config)
    validate_composition_config(config)
    identity = parallel_identity(config)
    assert identity["engine"] == "vla_eval.Orchestrator" and identity["unit"] == "task"


@requires_parallel_workers
@pytest.mark.parametrize("prepared", ["memory60"], indirect=True)
def test_memory60_shared_service_requires_task_stream(prepared):
    raw = native_config(prepared)
    validate_composition_config(parse_robotics_run_config(raw))
    raw["deployment"]["options"]["reuse_for_task"] = False
    with pytest.raises(ConfigError, match="Memory60.*reuse_for_task"):
        validate_composition_config(parse_robotics_run_config(raw))


@requires_parallel_workers
@pytest.mark.parametrize(
    ("prepared", "failure"),
    [("panel60", ""), ("panel60", "model"), ("memory60", "")],
    indirect=["prepared"],
)
def test_native_task_processes_run_robodojo_through_the_harness(prepared, monkeypatch, failure):
    """Upstream Orchestrator per task process, one run-owned service on both protocols."""
    pytest.importorskip("openpi_client")
    pytest.importorskip("vla_eval")
    from alphaapollo.workflows.robotics import run_robotics_evaluation
    from alphaapollo.workflows.setup.robotics import parallel

    raw = native_config(prepared)
    memory = raw["evaluation_profile"]["profile_id"] == "robodojo_harness_memory60_v1"
    raw["execution"]["coverage"]["tasks"] = (
        ["robodojo:0:cover_blocks", "robodojo:2:swap_T"]
        if memory
        else ["robodojo:0:organize_table", "robodojo:6:build_tower"]
    )
    command = [sys.executable, "-m", "tests.integration.workflows.robodojo_parallel_fixture"]
    worker = raw["environment"]["options"]["backend"]["options"]
    policy = raw["deployment"]["options"]
    worker["worker_command"] = command + ["worker"]
    policy["command"] = command + ["policy"]
    for _ in range(100):
        with (
            socket.socket() as first,
            socket.socket() as second,
            socket.socket() as service,
            socket.socket() as native,
        ):
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            try:
                second.bind(("127.0.0.1", port + 1))
                service.bind(("127.0.0.1", 0))
                native.bind(("127.0.0.1", 0))
            except OSError:
                continue
            worker["port"], policy["port"] = port, service.getsockname()[1]
            policy["harness_port"] = native.getsockname()[1]
            break
    else:
        pytest.fail("Could not reserve worker ports")
    raw["execution"]["harness_endpoint"] = f"ws://127.0.0.1:{policy['harness_port']}"
    policy.update(startup_timeout_s=10, infer_timeout_s=5, shutdown_timeout_s=1, window_ms=100)
    worker.update(startup_timeout_s=10, timeout_s=5)
    original = subprocess.Popen

    def launch(argv, **kwargs):
        if argv[1:3] == ["-m", parallel.__name__]:
            argv = command + ["task", argv[3]]
        return original(argv, **kwargs)

    monkeypatch.setattr(parallel.subprocess, "Popen", launch)
    monkeypatch.setenv("ROBODOJO_TEST_FAILURE", failure)
    config = parse_robotics_run_config(raw)
    root = config.output.directory
    if failure:
        with pytest.raises(RuntimeError):
            run_robotics_evaluation(config)
        assert not (root / "report.json").exists()
    else:
        report = run_robotics_evaluation(config)
        _, records = _records(root)
        assert len(records) == 4 and all(record.correct for record in records)
        assert report["accounting"]["resumed_episode_ids"] == []
        # One upstream result store per task job, under the run directory.
        assert len(list((root / "harness").rglob("*.sqlite"))) == 2
    ledger = json.loads((root / "parallel_execution.json").read_text())
    assert ledger["engine"] == "vla_eval.Orchestrator"
    assert ledger["status"] == ("FAILED" if failure else "COMPLETE")
    assert {task["worker_port"] for task in ledger["tasks"]} == {port, port + 1}
    for path in root.glob("native/*/worker/pid"):
        with pytest.raises(ProcessLookupError):
            os.kill(int(path.read_text()), 0)
    for endpoint in (port, port + 1, policy["port"], policy["harness_port"]):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", endpoint))
    startup = json.loads((root / "shared_policy/startup.json").read_text())
    assert startup["harness_port"] == policy["harness_port"]
    assert isinstance(startup["harness_service_id"], str) and startup["harness_service_id"]
    if failure:
        return
    by_task = {}
    for path in root.glob("native/*/policy-identity.json"):
        case = json.loads(path.with_name("case.json").read_text())["case"]
        rollouts = by_task.setdefault(case["task"], {})
        assert case["rollout_index"] not in rollouts
        rollouts[case["rollout_index"]] = json.loads(path.read_text())
    assert set(by_task) == (
        {"cover_blocks", "swap_T"} if memory else {"organize_table", "build_tower"}
    )
    producers = set()
    recorded = []
    for rollouts in by_task.values():
        assert set(rollouts) == {0, 1}
        task_producers = {value["inference_session_id"] for value in rollouts.values()}
        assert len(task_producers) == (1 if memory else 2)
        assert producers.isdisjoint(task_producers)
        producers.update(task_producers)
        for index, value in rollouts.items():
            assert value["first_inference_index"] == (index if memory else 0)
            assert value["session_id"] != value["inference_session_id"]
            assert value["alphaapollo"]["harness_service_id"] == startup["harness_service_id"]
            recorded.append([value["inference_session_id"], value["first_inference_index"]])
    produced = [
        json.loads(line)
        for line in (root / "shared_policy/producing-sessions.jsonl").read_text().splitlines()
    ]
    assert sorted(recorded) == sorted(produced)
    stats = json.loads((root / "shared_policy/stats.json").read_text())
    assert stats["requests"] == 4
