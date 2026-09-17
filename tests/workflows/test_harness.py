"""Coverage and failure contracts for the optional upstream Direct launcher."""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from alphaapollo.workflows._robotics.harness import Launch, main, managed, plan, run, verify


@pytest.fixture
def launch(tmp_path):
    return Launch(
        checkout=tmp_path / "upstream",
        revision="a" * 40,
        config=tmp_path / "config.json",
        expected=(("demo", "task_0", 0), ("demo", "task_1", 0)),
        output=tmp_path / "result",
        python=Path(sys.executable),
        shards=2,
        eval_id="run",
    )


def record(launch, *, identities=None, status="success", reason=None):
    """Construct the narrow native SQLite/JSON boundary, not a simulator result."""
    identities = launch.expected if identities is None else identities
    launch.output.mkdir()
    eval_id = f"{launch.eval_id}-demo"
    with sqlite3.connect(launch.output / f"recording-{launch.eval_id}.sqlite") as connection:
        connection.executescript(
            "CREATE TABLE eval_metadata (eval_id TEXT, safe_name TEXT, metadata TEXT);"
            "CREATE TABLE episode_results "
            "(eval_id TEXT, task_name TEXT, episode_id INTEGER, status TEXT, "
            "failure_reason TEXT, metrics TEXT);"
        )
        connection.execute(
            "INSERT INTO eval_metadata VALUES (?, ?, ?)",
            (
                eval_id,
                "demo",
                json.dumps({"benchmark": "demo", "metric_keys": {"success": "mean"}}),
            ),
        )
        connection.executemany(
            "INSERT INTO episode_results VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    eval_id,
                    task,
                    episode,
                    status,
                    reason,
                    json.dumps({"success": status == "success"}),
                )
                for _, task, episode in identities
            ],
        )
    aggregate = {
        "benchmark": "demo",
        "eval_id": eval_id,
        "num_episodes_total": len(identities),
        "num_errors": 0,
        "mean_success": float(status == "success"),
        "tasks": [
            {
                "task": task,
                "mean_success": float(status == "success"),
                "episodes": [{"episode_id": episode, "metrics": {"success": status == "success"}}],
            }
            for _, task, episode in identities
        ],
    }
    path = launch.output / "demo_aggregate.json"
    path.write_text(json.dumps(aggregate))
    return path


def test_verify_accepts_measured_policy_failure(launch):
    record(launch, status="fail")
    assert verify(launch)["episodes"] == 2


@pytest.mark.parametrize(
    "identities",
    [
        (("demo", "task_0", 0),),
        (("demo", "task_0", 0), ("demo", "task_0", 0)),
        (("demo", "task_0", 0), ("demo", "task_1", 1)),
    ],
)
def test_verify_rejects_missing_duplicate_and_wrong_episode(launch, identities):
    record(launch, identities=identities)
    with pytest.raises(ValueError, match="coverage mismatch"):
        verify(launch)


@pytest.mark.parametrize("status,reason", [("error", None), ("success", "exception")])
def test_verify_rejects_infrastructure_error(launch, status, reason):
    record(launch, status=status, reason=reason)
    with pytest.raises(ValueError, match="execution errors"):
        verify(launch)


def test_verify_rejects_swallowed_merge_failure(launch):
    path = record(launch)
    path.unlink()
    with pytest.raises(ValueError, match="upstream merge failed"):
        verify(launch)


def test_verify_rejects_merged_identity_corruption(launch):
    path = record(launch)
    body = json.loads(path.read_text())
    body["tasks"][0]["episodes"][0]["episode_id"] = 9
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="identities disagree"):
        verify(launch)


@pytest.fixture
def checkout(tmp_path):
    repo = tmp_path / "upstream checkout"
    repo.mkdir()
    (repo / "scripts").mkdir()
    (repo / "scripts/run_sharded.sh").write_text("#!/bin/bash\nexit 0\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    config = tmp_path / "config.json"
    config.write_text("{}")
    expected = tmp_path / "expected.json"
    expected.write_text(json.dumps([{"benchmark": "demo", "task": "task_0", "episode": 0}]))
    return dict(
        checkout=repo,
        revision=revision,
        config=config,
        expected=expected,
        output=tmp_path / "output",
    )


def test_plan_preserves_argv_and_dry_run_has_no_output(checkout, capsys):
    launch = plan(**checkout, shards=2)
    assert launch.command[1] == str(checkout["checkout"] / "scripts/run_sharded.sh")
    args = ["--dry-run"]
    for name, value in checkout.items():
        args.extend(["--output-dir" if name == "output" else f"--{name}", str(value)])
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["kind"] == "upstream_direct"
    assert not launch.output.exists()


def test_plan_rejects_wrong_or_dirty_source(checkout):
    with pytest.raises(ValueError, match="revision mismatch"):
        plan(**{**checkout, "revision": "b" * 40})
    (checkout["checkout"] / "scripts/run_sharded.sh").write_text("modified")
    with pytest.raises(ValueError, match="local changes"):
        plan(**checkout)


@pytest.mark.parametrize("shards", [0, -1, True])
def test_plan_rejects_invalid_parallelism(checkout, shards):
    with pytest.raises(ValueError, match="positive integer"):
        plan(**checkout, shards=shards)


def test_plan_refuses_output_reuse(checkout):
    checkout["output"].mkdir()
    with pytest.raises(ValueError, match="must be new"):
        plan(**checkout)


@pytest.mark.parametrize("rows", [[], [{"benchmark": "demo", "task": "task", "episode": True}]])
def test_plan_rejects_invalid_expectations(checkout, rows):
    checkout["expected"].write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        plan(**checkout)


@pytest.mark.parametrize("interrupt", [False, True])
@pytest.mark.parametrize("no_docker", [False, True])
def test_native_parallel_launch(tmp_path, monkeypatch, interrupt, no_docker):
    """Optional real upstream launcher/WS/recording smoke; no robotics simulator or GPU."""
    raw = os.environ.get("VLA_HARNESS_CHECKOUT")
    if not raw:
        pytest.skip("Set VLA_HARNESS_CHECKOUT to a clean pinned optional harness checkout")
    checkout = Path(raw).resolve()
    pytest.importorskip("vla_eval")
    from vla_eval.api import serve_background

    spec = importlib.util.spec_from_file_location(
        "harness_contract", checkout / "tests/conftest.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Native benchmark resolution can import the upstream's own simulator-free fixture.
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(
            (
                str(checkout / "tests"),
                os.environ.get("PYTHONPATH", ""),
            )
        ),
    )
    config = tmp_path / "direct.json"
    expected = tmp_path / "expected.json"
    expected.write_text(
        json.dumps(
            [
                {"benchmark": "demo", "task": f"task_{task}", "episode": episode}
                for task in range(2)
                for episode in range(2)
            ]
        )
    )
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    with serve_background(module.EchoModelServer()) as server:
        config.write_text(
            json.dumps(
                {
                    "server": {"url": server.url},
                    "docker": {"image": "invalid.invalid/must-never-run"} if no_docker else {},
                    "benchmarks": [
                        {
                            "benchmark": "conftest:StubBenchmark",
                            "name": "demo",
                            "episodes_per_task": 2,
                            "max_steps": 1000000000 if interrupt else 50,
                            "params": {"done_at_step": 1000000000 if interrupt else 3},
                            "recording": {"record_step": False},
                        }
                    ],
                }
            )
        )
        output = tmp_path / "result"
        command = [
            sys.executable,
            "-m",
            "alphaapollo.workflows._robotics.harness",
            "--checkout",
            str(checkout),
            "--revision",
            revision,
            "--config",
            str(config),
            "--expected",
            str(expected),
            "--output-dir",
            str(output),
            "--shards",
            "2",
        ]
        if no_docker:
            command.append("--no-docker")
        if interrupt:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            shards = set()
            try:
                deadline = time.monotonic() + 10
                while len(shards) < 2 and time.monotonic() < deadline:
                    for pid in descendants(process.pid):
                        try:
                            words = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00")
                        except FileNotFoundError:
                            continue
                        if b"vla_eval.cli.main" in words and b"run" in words:
                            shards.add(pid)
                    time.sleep(0.02)
                assert len(shards) == 2, "Native shard processes never became ready"
                process.send_signal(signal.SIGTERM)
                stdout, stderr = process.communicate(timeout=10)
                assert process.returncode == 130, (stdout, stderr)
                manifest = json.loads((output / "alphaapollo-launch.json").read_text())
                assert manifest["status"] == "failed"
                deadline = time.monotonic() + 3
                while any(alive(pid) for pid in shards) and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert not any(alive(pid) for pid in shards), "Cancellation orphaned native shards"
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
                for pid in shards:
                    if alive(pid):
                        os.killpg(pid, signal.SIGKILL)
            return
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        manifest = json.loads((output / "alphaapollo-launch.json").read_text())
        assert manifest["status"] == "complete"
        assert manifest["episodes"] == 4
    with sqlite3.connect(output / f"recording-{manifest['eval_id']}.sqlite") as connection:
        assert (
            connection.execute("SELECT COUNT(DISTINCT sid) FROM episode_results").fetchone()[0] == 2
        )


@pytest.mark.parametrize("body", [[], {"num_episodes_total": True}, {"tasks": None}])
def test_verify_rejects_malformed_aggregate(launch, body):
    path = record(launch)
    if isinstance(body, dict):
        original = json.loads(path.read_text())
        original.update(body)
        body = original
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError):
        verify(launch)


def test_run_cleans_up_on_interrupt_even_if_shell_does_not_exit(launch, monkeypatch):
    from alphaapollo.workflows._robotics import harness

    launch.config.write_text("{}")
    calls = []

    class Process:
        pid = 123456

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def wait(self, timeout=None):
            calls.append(("wait", timeout))
            if timeout is None:
                raise KeyboardInterrupt
            return -9

    monkeypatch.setattr(harness, "_groups", lambda pid: {pid})
    ticks = iter((0, 3))
    monkeypatch.setattr(harness.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(harness.os, "killpg", lambda pid, sig: calls.append(("signal", sig)))
    monkeypatch.setattr(harness.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(harness.subprocess, "Popen", lambda *a, **k: Process())
    with pytest.raises(KeyboardInterrupt):
        run(launch)
    assert calls == [
        ("wait", None),
        ("signal", signal.SIGTERM),
        ("signal", signal.SIGKILL),
        ("wait", 5),
    ]
    manifest = json.loads((launch.output / "alphaapollo-launch.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["error"] == "KeyboardInterrupt"


def test_groups_excludes_foreign_sessions_and_zombies(tmp_path, monkeypatch):
    from alphaapollo.workflows._robotics import harness

    for pid, group, owner, state in (
        (100, 100, 100, "Z"),
        (101, 101, 100, "S"),
        (102, 102, 100, "S"),
        (103, 103, 200, "S"),
        (104, 104, 100, "Z"),
    ):
        directory = tmp_path / str(pid)
        directory.mkdir()
        (directory / "stat").write_text(f"{pid} (python (worker)) {state} 1 {group} {owner} 0")
    # A process may disappear between enumeration and reading its stat file.
    (tmp_path / "105").mkdir()
    (tmp_path / "105/stat").symlink_to(tmp_path / "vanished")
    monkeypatch.setattr(harness, "Path", lambda root: tmp_path)
    assert harness._groups(100) == {101, 102}


def test_launcher_cleanup_ignores_repeated_signals_and_restores_handlers(monkeypatch):
    from types import SimpleNamespace

    from alphaapollo.workflows._robotics import harness

    previous = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)}
    groups = iter(({12345}, set()))
    monkeypatch.setattr(harness, "_groups", lambda pid: next(groups))
    monkeypatch.setattr(harness.os, "killpg", lambda *args: None)

    def sleep(_seconds):
        for number in previous:
            assert signal.getsignal(number) == signal.SIG_IGN
            os.kill(os.getpid(), number)

    monkeypatch.setattr(harness.time, "sleep", sleep)
    harness._stop(SimpleNamespace(pid=12345, wait=lambda timeout: 0))
    assert {number: signal.getsignal(number) for number in previous} == previous


def test_cleanup_from_worker_thread_does_not_set_signal_handlers(monkeypatch):
    import threading
    from types import SimpleNamespace

    from alphaapollo.workflows._robotics import harness

    monkeypatch.setattr(harness, "_groups", lambda pid: set())
    errors = []
    waited = []

    def cleanup():
        try:
            harness._stop(SimpleNamespace(pid=12345, wait=lambda timeout: waited.append(timeout)))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=cleanup)
    thread.start()
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert not errors
    assert waited == [5]


@pytest.mark.skipif(sys.platform != "linux", reason="native harness process groups require Linux")
@pytest.mark.parametrize("leader_ignores_term", [False, True])
def test_native_cancel_kills_stubborn_shard_after_launcher_exits(tmp_path, leader_ignores_term):
    """Run the real pinned shell with a constructed CPU workload; no simulator or GPU."""
    checkout = Path(
        os.environ.get(
            "VLA_HARNESS_CHECKOUT",
            str(Path(__file__).resolve().parents[2] / "third_party/vla-evaluation-harness"),
        )
    )
    if not (checkout / "scripts/run_sharded.sh").is_file():
        pytest.skip("pinned upstream launcher checkout is unavailable")
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    marker = tmp_path / "shard.json"
    child_code = (
        "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(60)"
    )
    shim = tmp_path / "python-shim"
    shim.write_text(
        f"#!{sys.executable}\n"
        "import json,os,pathlib,signal,subprocess,sys,time\n"
        "if sys.argv[1] == '-c': raise SystemExit(0)\n"
        + ("signal.signal(signal.SIGTERM,signal.SIG_IGN)\n" if leader_ignores_term else "")
        + f"child=subprocess.Popen([sys.executable, '-c', {child_code!r}])\n"
        + "time.sleep(.2)\n"
        + f"pathlib.Path({str(marker)!r}).write_text(json.dumps([os.getpid(),child.pid]))\n"
        + "while True: time.sleep(1)\n"
    )
    shim.chmod(0o700)
    config = tmp_path / "config.yaml"
    config.write_text("benchmarks: []\n")
    expected = tmp_path / "expected.json"
    expected.write_text(json.dumps([{"benchmark": "dummy", "task": "task", "episode": 0}]))
    output = tmp_path / "output"
    foreign = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "alphaapollo.workflows._robotics.harness",
            "--checkout",
            str(checkout),
            "--revision",
            revision,
            "--config",
            str(config),
            "--expected",
            str(expected),
            "--output-dir",
            str(output),
            "--python",
            str(shim),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    owned = []
    try:
        deadline = time.monotonic() + 8
        while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.exists(), "Native shard did not become ready"
        owned = json.loads(marker.read_text())
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=10)
        assert process.returncode == 130, (stdout, stderr)
        deadline = time.monotonic() + 2
        while any(alive(pid) for pid in owned) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not any(alive(pid) for pid in owned), "Cancellation orphaned a native shard group"
        assert foreign.poll() is None, "Cleanup affected a different session"
        manifest = json.loads((output / "alphaapollo-launch.json").read_text())
        assert manifest["status"] == "failed"
        assert manifest["error"] == "Signal 15"
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        for pid in owned:
            if alive(pid):
                os.kill(pid, signal.SIGKILL)
        foreign.kill()
        foreign.wait(timeout=5)


def test_cli_failed_verification_is_nonzero(checkout, monkeypatch, capsys):
    from alphaapollo.workflows._robotics import harness

    def fail(_launch):
        raise ValueError("Episode coverage mismatch")

    monkeypatch.setattr(harness, "run", fail)
    args = []
    for name, value in checkout.items():
        args.extend(["--output-dir" if name == "output" else f"--{name}", str(value)])
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 1
    assert "coverage mismatch" in capsys.readouterr().err


@pytest.mark.parametrize("location", ["episode", "task", "benchmark"])
def test_verify_rejects_changed_success_scores(launch, location):
    path = record(launch, status="fail")
    body = json.loads(path.read_text())
    if location == "episode":
        body["tasks"][0]["episodes"][0]["metrics"]["success"] = True
    elif location == "task":
        body["tasks"][0]["mean_success"] = 1.0
    else:
        body["mean_success"] = 1.0
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="success.*disagrees"):
        verify(launch)


def test_verify_rejects_database_status_metric_disagreement(launch):
    record(launch)
    with sqlite3.connect(launch.output / f"recording-{launch.eval_id}.sqlite") as connection:
        connection.execute("UPDATE episode_results SET status = 'fail'")
    with pytest.raises(ValueError, match="success metric disagrees"):
        verify(launch)


def descendants(pid):
    try:
        children = [
            int(value) for value in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        ]
    except FileNotFoundError:
        return []
    return children + [child for pid in children for child in descendants(pid)]


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.fixture
def deployment(launch, tmp_path, monkeypatch):
    from dataclasses import replace

    from alphaapollo.common.execution.robotics import containers as container

    monkeypatch.setattr(container, "root", lambda value: Path(value))
    identity = "sha256:" + "d" * 64
    monkeypatch.setattr(container, "inspect", lambda *args: identity)
    inputs = tmp_path / "data" / "inputs with spaces"
    inputs.mkdir(parents=True)
    config = inputs / "direct.yaml"
    config.write_text("extends: base.yaml")
    (inputs / "base.yaml").write_text("docker: {image: ignored}")
    expected = inputs / "expected.json"
    expected.write_text(json.dumps([{"benchmark": "demo", "task": "task_0", "episode": 0}]))
    recipe, _ = container.render(
        container.project() / "third_party/vla-evaluation-harness", "libero"
    )
    (tmp_path / "libero.json").write_text(
        json.dumps(
            {
                "status": "BUILT",
                "environment": "libero",
                "engine": "podman",
                "image_id": identity,
                "harness_revision": container.REVISION,
                "recipe_sha256": container.digest(recipe),
                "source_pins": container.CATALOG["libero"]["pins"],
            }
        )
    )
    launch = replace(
        launch,
        config=config,
        revision=container.REVISION,
        output=tmp_path / "outputs" / "result with spaces",
    )
    return launch, dict(expected=expected, env="libero", root=tmp_path)


def test_managed_plan_uses_receipt_image_and_mounted_paths(deployment):
    launch, options = deployment
    result = managed(launch, **options, dry_run=True)
    command = result["command"]
    assert command[0] == "podman"
    assert "sha256:" + "d" * 64 in command
    assert command[-1] == "--no-docker"
    assert command[command.index("--checkout") + 1] == "/workspace"
    assert command[command.index("--config") + 1] == str(launch.config)
    assert command[command.index("--output-dir") + 1] == str(launch.output)
    assert "python" in command
    assert any(f"src={options['root'] / 'data'}," in part for part in command)
    assert not any("/builds" in part or "/third_party" in part for part in command)
    assert not launch.output.exists()


@pytest.mark.parametrize("field", ["config", "expected", "output"])
def test_managed_rejects_unmounted_paths(deployment, field):
    from dataclasses import replace

    launch, options = deployment
    outside = options["root"] / "unmounted" / "value"
    if field == "expected":
        options[field] = outside
    else:
        launch = replace(launch, **{field: outside})
    with pytest.raises(ValueError, match="under --root"):
        managed(launch, **options, dry_run=True)
    assert not launch.output.exists()


def test_managed_rejects_stale_receipt_without_starting(deployment, monkeypatch):
    from alphaapollo.common.execution.robotics import containers as container

    launch, options = deployment
    monkeypatch.setattr(container, "check", lambda path: None)
    path = options["root"] / "libero.json"
    body = json.loads(path.read_text())
    body["recipe_sha256"] = "invalid"
    path.write_text(json.dumps(body))
    monkeypatch.setattr(container.subprocess, "Popen", lambda *a, **k: pytest.fail("started"))
    with pytest.raises(ValueError, match="receipt"):
        managed(launch, **options)
    assert not launch.output.exists()


@pytest.mark.parametrize("code", [1, 130])
def test_managed_failure_uses_owner_cleanup(deployment, monkeypatch, code):
    from alphaapollo.common.execution.robotics import containers as container

    launch, options = deployment
    calls = []
    monkeypatch.setattr(container, "check", lambda path: None)

    class Process:
        def wait(self, timeout=None):
            if code == 130:
                raise KeyboardInterrupt
            return code

        def poll(self):
            return code

    monkeypatch.setattr(
        container.subprocess, "Popen", lambda command, **kwargs: calls.append(command) or Process()
    )
    monkeypatch.setattr(
        container.subprocess, "run", lambda command, **kwargs: calls.append(command)
    )
    with pytest.raises(subprocess.CalledProcessError) as caught:
        managed(launch, **options)
    assert caught.value.returncode == code
    assert calls[0][0] == calls[1][0] == "podman"
    assert calls[1][-3:-1] == ["rm", "-f"]
    assert calls[1][-1] == calls[0][calls[0].index("--name") + 1]
    assert not launch.output.exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--root", "/data/example"],
        ["--env", "libero"],
        ["--engine", "podman"],
        ["--env", "libero", "--root", "/data/example", "--python", sys.executable],
    ],
)
def test_managed_cli_requires_complete_selection(checkout, extra):
    args = []
    for name, value in checkout.items():
        args.extend(["--output-dir" if name == "output" else f"--{name}", str(value)])
    with pytest.raises(SystemExit) as caught:
        main([*args, *extra])
    assert caught.value.code == 2


def test_openpi_yaml_rejects_episode_shards_before_launch(checkout):
    checkout["config"].write_text(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "benchmark": (
                            "alphaapollo.common.execution.robotics.backends.robocasa."
                            "benchmark:Benchmark"
                        ),
                        "params": {"protocol": "openpi", "seed": 7},
                    }
                ]
            }
        )
    )
    value = plan(**checkout)
    assert value.ordered
    assert "run_sharded.sh" not in str(value.command)
    with pytest.raises(ValueError, match="task-level"):
        plan(**checkout, shards=2)
    assert not checkout["output"].exists()


@pytest.mark.parametrize("override", [{"mode": "live"}, {"max_steps": 10}])
def test_openpi_yaml_refuses_nonofficial_runner_semantics(checkout, override):
    checkout["config"].write_text(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "benchmark": (
                            "alphaapollo.common.execution.robotics.backends.robocasa."
                            "benchmark:Benchmark"
                        ),
                        **override,
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="official registry horizon"):
        plan(**checkout)


def test_ordered_native_launcher_uses_run_and_merge_without_shuffle(tmp_path, monkeypatch):
    """Real upstream CLI and websocket server, constructed nonrobotic fixture."""
    from dataclasses import replace

    raw = os.environ.get("VLA_HARNESS_CHECKOUT")
    if not raw:
        pytest.skip("VLA_HARNESS_CHECKOUT is required for the optional native CLI smoke")
    checkout = Path(raw).resolve()
    pytest.importorskip("vla_eval")
    from vla_eval.api import serve_background

    spec = importlib.util.spec_from_file_location(
        "harness_contract", checkout / "tests/conftest.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv(
        "PYTHONPATH", str(checkout / "tests") + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    config = tmp_path / "ordered.json"
    expected = tmp_path / "expected.json"
    expected.write_text(
        json.dumps(
            [
                {"benchmark": "demo", "task": f"task_{task}", "episode": episode}
                for task in range(2)
                for episode in range(3)
            ]
        )
    )
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    with serve_background(module.EchoModelServer()) as server:
        config.write_text(
            json.dumps(
                {
                    "server": {"url": server.url},
                    "benchmarks": [
                        {
                            "benchmark": "conftest:StubBenchmark",
                            "name": "demo",
                            "episodes_per_task": 3,
                            "params": {"done_at_step": 2},
                            "recording": {"record_step": False},
                        }
                    ],
                }
            )
        )
        value = replace(
            plan(
                checkout=checkout,
                revision=revision,
                config=config,
                expected=expected,
                output=tmp_path / "output",
                no_docker=True,
            ),
            ordered=True,
        )
        result = run(value)
    assert result["episodes"] == 6
    assert result["status"] == "complete"
    assert result["scheduling"] == "task_stream"
    script = (value.output / ".launcher/ordered.sh").read_text()
    assert "--shard-id" not in script and "--num-shards" not in script
