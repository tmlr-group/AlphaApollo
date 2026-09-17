"""Real CPU worker processes and preflight/cleanup contracts."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from http.server import HTTPServer
from io import BytesIO
from pathlib import Path
from queue import Queue

import pytest

from alphaapollo.workflows._robotics import parallel as robotics_parallel
from alphaapollo.workflows.config import ResourceConfig, load_run_config
from tests.common.generation.vla.test_shared_openpi import service as _service

service = _service

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")


@pytest.fixture
def recipe(tmp_path: Path) -> Path:
    public, private = tmp_path / "public.jsonl", tmp_path / "private.jsonl"
    public.write_text(
        "\n".join(json.dumps({"id": f"row-{i}", "problem": "perform task"}) for i in range(2))
    )
    private.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"row-{i}",
                    "env_payload": {
                        "instruction": "perform task",
                        "benchmark": "libero",
                        "environment_version": "libero-v1",
                        "backend_metadata": {
                            "suite": "suite_a",
                            "task_index": i,
                            "task_name": f"task_{i}",
                            "initial_state_index": 0,
                            "source_revision": "benchmark-1",
                        },
                    },
                }
            )
            for i in range(2)
        )
    )
    config = {
        "version": 1,
        "workflow": None,
        "dataset": {"path": str(public), "task_payload_path": str(private)},
        "runtimes": {},
        "verifiers": {},
        "environment": {
            "type": "robotics",
            "options": {
                "backend": {
                    "type": "fake",
                    "options": {
                        "initial_observation": {"state": {"step": 0}},
                        "transitions": [
                            {
                                "observation": {"state": {"step": 1}},
                                "steps_used": 1,
                                "terminated": False,
                                "truncated": False,
                                "success": None,
                            },
                            {
                                "observation": {"state": {"step": 2}},
                                "steps_used": 2,
                                "terminated": True,
                                "truncated": False,
                                "success": True,
                                "termination_reason": "task_success",
                            },
                        ],
                    },
                }
            },
        },
        "deployment": None,
        "driver": {
            "type": "fake",
            "options": {
                "identity": "fake-method-v1",
                "actions": [{"kind": "move"}],
            },
        },
        "output": {"directory": str(tmp_path / "unused")},
        "execution": {
            "mode": "robotics_evaluation",
            "run_id": "parallel-test",
            "scope": "diagnostic",
            "concurrency": 1,
            "resume": False,
            "coverage": {"suites": ["suite_a"], "tasks": "all", "rollouts": "all"},
        },
        "scoring": {"type": "robotics_episode"},
        "evaluation_profile": {
            "profile_id": "parallel_test_profile",
            "authority_revision": "authority-1",
            "benchmark": "libero",
            "benchmark_revision": "benchmark-1",
            "rollouts_per_task": 1,
            "numpy_seed": 7,
            "simulator_seed": 11,
            "simulator_seed_scope": "task_environment",
            "camera_height": 256,
            "camera_width": 256,
            "settling_action": [0.0] * 7,
            "settling_steps": 1,
            "prediction_horizon": 1,
            "replan_steps": 1,
            "invalid_episode_retries": 0,
            "initial_state_selection": "rollout_index_mod_available",
            "success_metric": "backend_task_success",
            "suites": [
                {"name": "suite_a", "task_count": 2, "policy_horizon": 1, "formal_score": True}
            ],
        },
    }
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(config))
    return path


def test_cli_runs_two_real_workers_and_merges_full_parent_plan(
    recipe: Path, tmp_path: Path
) -> None:
    output = tmp_path / "parallel"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphaapollo.workflows._robotics.parallel",
            "--config",
            str(recipe),
            "--config",
            str(recipe),
            "--output-dir",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    logs = "\n".join(path.read_text() for path in output.glob("worker-*/worker.log"))
    assert process.returncode == 0, process.stderr + logs
    index = json.loads((output / "index.json").read_text())
    assert index["scope"] == "diagnostic"
    assert index["complete"] is True
    assert len(index["episodes"]) == 2
    assert all(item["projection"]["correct"] is True for item in index["episodes"])
    pids = json.loads((output / "processes.json").read_text())["pids"]
    assert len(set(pids)) == 2
    assert all(pid != os.getpid() for pid in pids)
    plans = [json.loads((output / f"worker-{i}" / "plan.json").read_text()) for i in range(2)]
    assert plans[0] == plans[1]
    assert all(len(plan["episodes"]) == 2 for plan in plans)
    records = [
        json.loads(next((output / f"worker-{i}" / "episodes").glob("*/result.json")).read_text())
        for i in range(2)
    ]
    assert [record["problem_index"] for record in records] == [0, 1]
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("field,value", [("resume", True), ("scope", "formal")])
def test_rejects_unsupported_execution_before_spawning(
    recipe, tmp_path, monkeypatch, field, value
) -> None:
    raw = json.loads(recipe.read_text())
    raw["execution"][field] = value
    recipe.write_text(json.dumps(raw))

    def spawn(*args, **kwargs):
        pytest.fail("preflight started a worker")

    monkeypatch.setattr(robotics_parallel.subprocess, "Popen", spawn)
    with pytest.raises(ValueError, match="diagnostic"):
        robotics_parallel.run(configs=[recipe], output=tmp_path / "parallel")
    assert not (tmp_path / "parallel").exists()


def test_rejects_different_conditions_before_creating_output(recipe, tmp_path) -> None:
    raw = json.loads(recipe.read_text())
    raw["driver"]["options"]["identity"] = "other-method"
    other = tmp_path / "other.json"
    other.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="must match"):
        robotics_parallel.run(configs=[recipe, other], output=tmp_path / "parallel")
    assert not (tmp_path / "parallel").exists()


def test_rejects_managed_model_service(recipe) -> None:
    config = load_run_config(recipe)
    config = replace(
        config,
        driver=ResourceConfig(type="direct", options={}),
        deployment=ResourceConfig(type="openpi", options={"lifecycle": "managed"}),
    )
    with pytest.raises(ValueError, match="external OpenPI"):
        robotics_parallel._validate(config)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::ffff:127.0.0.1"])
def test_rejects_shared_external_model_service_before_spawning(
    recipe, tmp_path, monkeypatch, host
) -> None:
    raw = json.loads(recipe.read_text())
    raw["driver"] = {"type": "direct", "options": {}}
    raw["deployment"] = {
        "type": "openpi",
        "options": {
            "lifecycle": "external",
            "host": "127.0.0.1",
            "port": 9000,
        },
    }
    recipe.write_text(json.dumps(raw))
    raw["deployment"]["options"]["host"] = host
    other = tmp_path / "other.json"
    other.write_text(json.dumps(raw))
    monkeypatch.setattr(robotics_parallel, "validate_composition_config", lambda config: None)
    with pytest.raises(ValueError, match="independent OpenPI"):
        robotics_parallel.run(configs=[recipe, other], output=tmp_path / "parallel")
    assert not (tmp_path / "parallel").exists()


def test_worker_crash_stops_other_owned_processes_and_leaves_no_index(
    recipe, tmp_path, monkeypatch
) -> None:
    original = subprocess.Popen
    children = []

    def spawn(command, **kwargs):
        code = "raise SystemExit(9)" if not children else "import time; time.sleep(60)"
        process = original([sys.executable, "-c", code], **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(robotics_parallel.subprocess, "Popen", spawn)
    stop = robotics_parallel._stop

    def cleanup(processes):
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
        os.kill(os.getpid(), signal.SIGTERM)
        os.kill(os.getpid(), signal.SIGTERM)
        os.kill(os.getpid(), signal.SIGINT)
        stop(processes)

    handlers = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)}
    monkeypatch.setattr(robotics_parallel, "_stop", cleanup)
    started = time.monotonic()
    output = tmp_path / "parallel"
    with pytest.raises(RuntimeError, match="exited 9"):
        robotics_parallel.run(configs=[recipe, recipe], output=output)
    assert all(signal.getsignal(number) == handler for number, handler in handlers.items())
    assert time.monotonic() - started < 10
    assert len(children) == 2
    assert all(child.poll() is not None for child in children)
    assert not (output / "index.json").exists()


def test_cancellation_stops_owned_processes(recipe, tmp_path, monkeypatch) -> None:
    original = subprocess.Popen
    sleep = time.sleep
    children = []
    interrupted = False

    def spawn(command, **kwargs):
        process = original([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
        children.append(process)
        return process

    def cancel(seconds):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        sleep(seconds)

    monkeypatch.setattr(robotics_parallel.subprocess, "Popen", spawn)
    monkeypatch.setattr(robotics_parallel.time, "sleep", cancel)
    output = tmp_path / "parallel"
    with pytest.raises(KeyboardInterrupt):
        robotics_parallel.run(configs=[recipe, recipe], output=output)
    assert len(children) == 2
    assert all(child.poll() is not None for child in children)
    assert not (output / "index.json").exists()


@pytest.mark.parametrize("change", ["missing", "duplicate", "plan"])
def test_collection_refuses_missing_duplicate_or_changed_worker_outputs(
    recipe, tmp_path, change
) -> None:
    output = tmp_path / "parallel"
    robotics_parallel.run(configs=[recipe, recipe], output=output)
    (output / "index.json").unlink()
    worker = output / "worker-0"
    evidence = next((worker / "episodes").glob("*/episode.json"))
    if change == "missing":
        evidence.unlink()
    elif change == "duplicate":
        duplicate = worker / "episodes" / "duplicate"
        duplicate.mkdir()
        (duplicate / "episode.json").write_bytes(evidence.read_bytes())
    else:
        path = worker / "plan.json"
        plan = json.loads(path.read_text())
        plan["evaluator_identity"] = "another-evaluator"
        path.write_text(json.dumps(plan))
    config = load_run_config(recipe)
    expected = robotics_parallel._plan(config, robotics_parallel.load_prepared_inputs(config))
    assignments = [[spec.episode_id] for spec in expected.episodes]
    with pytest.raises(ValueError):
        robotics_parallel._collect(output, expected, assignments)
    assert not (output / "index.json").exists()


def remote(recipe, endpoint, *, port=9000, version=2):
    raw = json.loads(recipe.read_text())
    raw["driver"] = {"type": "direct", "options": {}}
    raw["deployment"] = {
        "type": "openpi",
        "options": {"lifecycle": "external", "host": "127.0.0.1", "port": port},
    }
    raw["environment"]["options"]["backend"] = {
        "type": "remote",
        "options": {"endpoint": endpoint, "version": version},
    }
    return raw


@pytest.mark.parametrize(
    "alias",
    [
        "http://localhost:8800",
        "http://127.0.0.1:8800/another-path",
        "http://[::ffff:127.0.0.1]:8800",
    ],
)
def test_remote_aliases_rejected_before_workers(recipe, tmp_path, monkeypatch, alias):
    original = load_run_config(recipe)
    plan = robotics_parallel._plan(original, robotics_parallel.load_prepared_inputs(original))
    monkeypatch.setattr(robotics_parallel, "_plan", lambda config, inputs: plan)
    raw = remote(recipe, "http://127.0.0.1:8800")
    recipe.write_text(json.dumps(raw))
    raw["deployment"]["options"]["port"] = 9001
    raw["environment"]["options"]["backend"]["options"]["endpoint"] = alias
    other = tmp_path / "other.json"
    other.write_text(json.dumps(raw))
    monkeypatch.setattr(robotics_parallel, "validate_composition_config", lambda config: None)
    with pytest.raises(ValueError, match="independent remote simulator"):
        robotics_parallel.run(configs=[recipe, other], output=tmp_path / "parallel")
    assert not (tmp_path / "parallel").exists()


@pytest.mark.parametrize("version", [None, 1])
def test_remote_requires_explicit_v2(recipe, tmp_path, version):
    recipe.write_text(json.dumps(remote(recipe, "127.0.0.1:8800", version=version)))
    with pytest.raises(ValueError, match="protocol version=2"):
        robotics_parallel.run(configs=[recipe], output=tmp_path / "parallel")
    assert not (tmp_path / "parallel").exists()


def test_remote_identity_ignores_only_deployment_locations(recipe):
    from alphaapollo.workflows.config import parse_run_config

    raw = remote(recipe, "127.0.0.1:8800")
    raw["environment"]["options"]["artifact_root"] = "/worker-a"
    before = robotics_parallel._identity(parse_run_config(raw))
    raw["deployment"]["options"]["port"] = 9001
    raw["environment"]["options"]["artifact_root"] = "/worker-b"
    raw["environment"]["options"]["backend"]["options"]["endpoint"] = "localhost:8801"
    assert robotics_parallel._identity(parse_run_config(raw)) == before
    for key, value in (("version", 1), ("timeout_s", 55)):
        changed = json.loads(json.dumps(raw))
        changed["environment"]["options"]["backend"]["options"][key] = value
        assert robotics_parallel._identity(parse_run_config(changed)) != before
    raw["evaluation_profile"]["benchmark_revision"] = "changed"
    assert robotics_parallel._identity(parse_run_config(raw)) != before


def policy():
    """Constructed policy only; the test exercises real HTTP and subprocesses."""
    import numpy as np

    from tests.workflows.test_robotics_resources import _healthy_policy_type

    class Policy(_healthy_policy_type([])):
        def infer(self, inputs):
            assert inputs["observation/state"].shape == (8,)
            return {"actions": np.zeros((10, 7), dtype=np.float32)}

    return Policy


@pytest.fixture
def services(tmp_path, monkeypatch):
    """Real HTTP workers with constructed physics; no simulator or GPU required."""
    from PIL import Image

    from alphaapollo.common.execution.robotics import worker
    from alphaapollo.common.execution.robotics.schemas import RobotObservation
    from alphaapollo.common.execution.workspace import ArtifactStore
    from tests.common.execution.robotics.test_robot_worker import Scene

    ready = Queue()
    threads = []
    servers = []
    scenes = []

    class Server(HTTPServer):
        def __init__(self, *args):
            super().__init__(*args)
            ready.put(self)

    class Physics(Scene):
        def __init__(self, store):
            super().__init__(store)
            self.tasks = []

        def reset(self, requested, selection):
            self.tasks.append(requested.backend_metadata["task_index"])
            return super().reset(requested, selection)

        def frame(self, index):
            refs = []
            for color in ((index, 0, 0), (0, index, 0)):
                image = BytesIO()
                Image.new("RGB", (256, 256), color).save(image, format="PNG")
                refs.append(
                    self.store.ref(
                        self.store.put(
                            image.getvalue(), type_="image/png", created_by="constructed-test"
                        )
                    )
                )
            return RobotObservation(
                state={
                    "proprio": {
                        "robot0_eef_pos": [0, 0, 0],
                        "robot0_eef_quat": [0, 0, 0, 1],
                        "robot0_gripper_qpos": [0, 0],
                        "robot0_joint_pos": [0] * 7,
                    }
                },
                artifact_refs=tuple(refs),
                timestamp=f"{self.reset_context.episode_id}:{index}",
                backend_metadata={
                    "artifact_roles": {"fixed_camera": refs[0].id, "wrist_camera": refs[1].id},
                    "environment": {"image_orientation": "raw"},
                },
            )

    class HarnessWorker(worker.Worker):
        def probe(self):
            # Constructed protocol fixture only; physics remains the Scene above.
            # The test verifies HTTP leases, worker processes and model sharing,
            # not the upstream simulator implementation.
            return {
                **super().probe(),
                "backend": "harness",
                "benchmark": "libero",
                "step_unit": "native_simulator_step",
                "seed_scope": "task_environment",
                "gripper_rule": "continuous",
            }

    monkeypatch.setattr(worker, "Worker", HarnessWorker)
    monkeypatch.setattr(worker, "HTTPServer", Server)
    try:
        for index in range(2):
            scene = Physics(ArtifactStore(tmp_path / f"server-{index}"))
            thread = threading.Thread(
                target=worker.serve,
                kwargs={"backend": scene, "artifact_store": scene.store, "port": 0},
                daemon=True,
            )
            scenes.append(scene)
            threads.append(thread)
            thread.start()
            servers.append(ready.get(timeout=5))
        yield servers, scenes
    finally:
        for server in servers:
            server.shutdown()
        for thread in threads:
            thread.join(5)
            assert not thread.is_alive()


@pytest.mark.parametrize("sharing", [False, True])
def test_remote_http_workers_partition_and_merge(
    recipe, tmp_path, monkeypatch, services, service, sharing
):
    from tests.workflows.test_robotics_evaluation import _real_libero_config, _real_libero_input

    servers, scenes = services
    service.metadata["alphaapollo"]["checkpoint_identity"] = "public-checkpoint-id"
    service.pair = True
    raw = _real_libero_config(tmp_path)
    raw["dataset"] = json.loads(recipe.read_text())["dataset"]
    raw["output"]["directory"] = str(tmp_path / "unused")
    raw["deployment"]["options"]["lifecycle"] = "external"
    raw["deployment"]["options"].pop("checkpoint")
    raw["deployment"]["options"].pop("shutdown_timeout_s")
    from alphaapollo.data_preprocess import (
        BuildRequest,
        OutputFormat,
        PreparedExample,
        prepare_dataset,
        raw_digest,
        task_uid,
    )

    def normalize(row, context):
        return PreparedExample(
            task_uid=task_uid(context.source_id, row["id"]),
            source_id=context.source_id,
            source_record_id=row["id"],
            source_order=context.source_order,
            split=context.split,
            statement="perform task",
            answer="environment oracle",
            grader_id="robotics_episode",
            domain="robotics",
            env_payload=row["payload"],
            source_uri="fixture://parallel-http",
            source_revision="constructed",
            dataset_license="test",
            raw_digest=raw_digest(row),
            builder_version=context.builder_version,
        )

    raw["evaluation_profile"]["suites"][0]["task_count"] = 4
    rows = [_real_libero_input(index) for index in range(4)]
    prepared = prepare_dataset(
        BuildRequest(
            dataset_name="constructed-parallel",
            dataset_version="v1",
            data_source="fixture://parallel-http",
            revision="constructed",
            splits=("test",),
            output_root=tmp_path / "prepared",
            output_format=OutputFormat.JSONL,
        ),
        normalize,
        builder_name="constructed-test",
        builder_version="1",
        source_rows={"test": [{"id": row.input_id, "payload": row.task_payload} for row in rows]},
    )
    raw["dataset"] = {
        "path": str(prepared.public_splits["test"]),
        "task_payload_path": str(prepared.private_splits["test"]),
        "id_key": "task_uid",
        "input_key": "statement",
    }
    paths = []
    for index, server in enumerate(servers):
        raw["deployment"]["options"]["port"] = service.port if sharing else 9000 + index
        if sharing:
            raw["deployment"]["options"]["shared"] = True
        raw["environment"]["options"].update(
            artifact_root=str(tmp_path / f"client-{index}"),
            backend={
                "type": "remote",
                "options": {
                    "endpoint": f"http://127.0.0.1:{server.server_port}",
                    "version": 2,
                },
            },
        )
        path = tmp_path / f"remote-{index}.json"
        path.write_text(json.dumps(raw))
        paths.append(path)

    original = subprocess.Popen
    bootstrap = (
        "import sys; "
        "import alphaapollo.common.generation.vla as vla; "
        "from tests.workflows.test_robotics_parallel import policy; "
        "from alphaapollo.workflows._robotics.parallel import main; "
        "vla.OpenPIClientPolicy=policy(); "
        "raise SystemExit(main(sys.argv[1:]))"
    )

    def spawn(command, **kwargs):
        assert command[1:3] == ["-m", "alphaapollo.workflows._robotics.parallel"]
        return original([command[0], "-c", bootstrap, *command[3:]], **kwargs)

    if not sharing:
        monkeypatch.setattr(robotics_parallel.subprocess, "Popen", spawn)
    output = tmp_path / "parallel"
    try:
        robotics_parallel.run(configs=paths, output=output)
    except Exception as exc:
        logs = "\n".join(path.read_text() for path in output.glob("worker-*/worker.log"))
        raise AssertionError(logs) from exc
    index = json.loads((output / "index.json").read_text())
    assert index["scope"] == "diagnostic" and index["complete"] is True
    assert len(index["episodes"]) == 4
    assert all(item["projection"]["correct"] is True for item in index["episodes"])
    assert [scene.tasks for scene in scenes] == [[0, 2], [1, 3]]
    assert [len(scene.actions) for scene in scenes] == [2, 2]
    assert len({scene.reset_context.episode_id for scene in scenes}) == 2
    # Client close releases the lease/backend; the operator-owned HTTP services survive.
    assert all(server.fileno() >= 0 for server in servers)
    assert all(scene.closes == 1 for scene in scenes)
    plans = [json.loads((output / f"worker-{i}" / "plan.json").read_text()) for i in range(2)]
    assert plans[0] == plans[1] and len(plans[0]["episodes"]) == 4
    if sharing:
        # One real handshake probe plus one connection per worker. Both worker
        # requests were in flight together at one constructed model endpoint.
        assert service.connections == 3
        assert len({identity for identity, _ in service.calls}) == 2
        assert len(service.calls) == 4 and service.peak == 2
        manifests = [
            json.loads((output / f"worker-{i}" / "run_manifest.json").read_text()) for i in range(2)
        ]
        assert manifests[0] == manifests[1]


@pytest.mark.parametrize("alias", ["127.0.0.1", "localhost", "::ffff:127.0.0.1"])
def test_shared_aliases_probe_once_before_spawning(recipe, tmp_path, monkeypatch, service, alias):
    from tests.workflows.test_robotics_resources import _raw_config

    original = load_run_config(recipe)
    plan = robotics_parallel._plan(original, robotics_parallel.load_prepared_inputs(original))
    monkeypatch.setattr(robotics_parallel, "load_prepared_inputs", lambda config: [])
    monkeypatch.setattr(robotics_parallel, "_plan", lambda config, inputs: plan)
    service.metadata["alphaapollo"]["checkpoint_identity"] = "public-checkpoint-id"
    paths = []
    for index, host in enumerate(("127.0.0.1", alias)):
        raw = _raw_config(tmp_path)
        raw["deployment"]["options"].update(host=host, port=service.port, shared=True)
        path = tmp_path / f"shared-{index}.json"
        path.write_text(json.dumps(raw))
        paths.append(path)

    class Reached(Exception):
        pass

    def spawn(*args, **kwargs):
        raise Reached

    monkeypatch.setattr(robotics_parallel.subprocess, "Popen", spawn)
    with pytest.raises(Reached):
        robotics_parallel.run(configs=paths, output=tmp_path / "parallel")
    assert service.connections == 1 and not service.calls


def test_legacy_shared_endpoint_fails_real_handshake_before_workers(
    recipe, tmp_path, monkeypatch, service
):
    from tests.workflows.test_robotics_resources import _raw_config

    original = load_run_config(recipe)
    plan = robotics_parallel._plan(original, robotics_parallel.load_prepared_inputs(original))
    monkeypatch.setattr(robotics_parallel, "load_prepared_inputs", lambda config: [])
    monkeypatch.setattr(robotics_parallel, "_plan", lambda config, inputs: plan)
    service.metadata["alphaapollo"].update(checkpoint_identity="public-checkpoint-id")
    service.metadata["alphaapollo"].pop("serving")
    raw = _raw_config(tmp_path)
    raw["deployment"]["options"].update(host="127.0.0.1", port=service.port, shared=True)
    recipe.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="shared OpenPI"):
        robotics_parallel.run(configs=[recipe, recipe], output=tmp_path / "parallel")
    assert not (tmp_path / "parallel").exists()
    assert service.connections == 1 and not service.calls


@pytest.mark.parametrize("flags", [(True, False), (False, True)])
def test_mixed_sharing_flags_reject_endpoint_before_probe(recipe, tmp_path, monkeypatch, flags):
    from tests.workflows.test_robotics_resources import _raw_config

    original = load_run_config(recipe)
    plan = robotics_parallel._plan(original, robotics_parallel.load_prepared_inputs(original))
    monkeypatch.setattr(robotics_parallel, "load_prepared_inputs", lambda config: [])
    monkeypatch.setattr(robotics_parallel, "_plan", lambda config, inputs: plan)

    def forbidden(*args, **kwargs):
        pytest.fail("mixed sharing flags connected to a model")

    monkeypatch.setattr(robotics_parallel, "probe", forbidden)
    paths = []
    for index, shared in enumerate(flags):
        raw = _raw_config(tmp_path)
        raw["deployment"]["options"].update(host="127.0.0.1", shared=shared)
        path = tmp_path / f"sharing-{index}.json"
        path.write_text(json.dumps(raw))
        paths.append(path)
    with pytest.raises(ValueError, match="all request shared=true"):
        robotics_parallel.run(configs=paths, output=tmp_path / "parallel")
    assert not (tmp_path / "parallel").exists()
