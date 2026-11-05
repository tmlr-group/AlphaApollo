"""Task-only Pi CLI adapter: selected bytes enter Core Podman, never host Pi."""

from __future__ import annotations

import json
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from alphacore.execution.sandbox.base import CancellationToken, SandboxProfile
from alphacore.execution.sandbox.podman import (
    PodmanBackend,
    default_runner,
    exec_in_streaming,
    kill_container,
    remove_container,
)

from alphaapollo.reasoning.agents.external.cli import CliRun

NETWORK_MODE = "slirp4netns:allow_host_loopback=true"
SOURCE = "def add(a, b):\n    return a - b\n"
ASSETS = Path(__file__).with_name("software_image")
PI = "/opt/pi/node_modules/.bin/pi"


def inspect_owned(config, container_name):
    assert container_name == "apollo_pod_" + config["instance_id"]
    cp = subprocess.run(
        ["podman", "inspect", container_name], capture_output=True, text=True, timeout=5, check=True
    )
    row = json.loads(cp.stdout)[0]
    identity = row["Id"]
    assert re.fullmatch(r"[0-9a-f]{64}", identity)
    assert row["Name"].lstrip("/") == container_name
    image = row["Image"].removeprefix("sha256:")
    assert image == config["image"][7:]
    receipt = {"id": identity, "name": container_name, "image": config["image"]}
    (Path(config["output"]) / "owned-container.json").write_text(json.dumps(receipt))
    return receipt


def remove_owned(config):
    """Bound the fallback cleanup to the exact immutable ID this worker acquired."""
    receipt = Path(config["output"]) / "owned-container.json"
    if not receipt.exists():
        lease = Path(config["output"]) / "ownership-started.json"
        if not lease.exists():
            return {"status": "not-acquired"}
        assert json.loads(lease.read_text()) == {
            "instance_id": config["instance_id"],
            "image": config["image"],
        }
        name = "apollo_pod_" + config["instance_id"]
        cp = subprocess.run(["podman", "container", "exists", name], timeout=5)
        if cp.returncode == 1:
            return {"status": "removed-before-identity"}
        assert cp.returncode == 0
        inspect_owned(config, name)
    row = json.loads(receipt.read_text())
    assert re.fullmatch(r"[0-9a-f]{64}", row["id"])
    assert row["name"] == "apollo_pod_" + config["instance_id"]
    assert row["image"] == config["image"]

    def bounded(argv):
        return default_runner(argv, timeout_seconds=5)

    kill_container(row["id"], runner=bounded)
    remove_container(row["id"], runner=bounded)
    cp = subprocess.run(["podman", "container", "exists", row["id"]], timeout=5)
    assert cp.returncode == 1, "owned container removal was not confirmed"
    return {"status": "removed", **row}


class IsolatedPiRunner:
    """The PiSession runner contract, implemented using only Core execution APIs."""

    def __init__(
        self,
        config,
        *,
        backend_factory=PodmanBackend,
        profile_factory=SandboxProfile,
        ownership_probe=inspect_owned,
    ):
        self.config = config
        self.backend_factory = backend_factory
        self.profile_factory = profile_factory
        self.ownership_probe = ownership_probe

    def __call__(self, argv, *, prompt, workspace, timeout_s, env=None, cancel=None):
        cfg = self.config
        output = Path(cfg["output"])
        workspace = Path(workspace).resolve()
        assert workspace.parent == Path(cfg["workspace_root"]).resolve()
        assert sorted(p.name for p in workspace.iterdir()) == ["arithmetic.py"]
        selected = workspace / "arithmetic.py"
        assert not selected.is_symlink() and selected.read_text() == SOURCE
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", cfg["image"])
        # The configured public PiSession must produce exactly this one-shot argv.
        expected = [
            str(cfg["wrapper"]),
            "-p",
            "--mode",
            "json",
            "--no-session",
            "--no-approve",
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
            "--system-prompt",
            cfg["system"],
            "--provider",
            "acceptance",
            "--model",
            cfg["alias"],
            "--thinking",
            "off",
            "--tools",
            "bash,read,edit,write",
            "--no-extensions",
        ]
        assert list(argv) == expected, "unexpected Pi CLI authority or options"
        assert json.loads((output / "ownership-started.json").read_text()) == {
            "instance_id": cfg["instance_id"],
            "image": cfg["image"],
        }
        remaining = min(timeout_s, cfg["deadline"] - time.monotonic())
        assert remaining > 0

        def remaining_call():
            left = cfg["deadline"] - time.monotonic()
            if left <= 0:
                raise TimeoutError("software task deadline expired before dispatch")
            return min(5, left)

        token = CancellationToken()
        done = threading.Event()

        def watch():
            while not done.wait(0.02):
                if (cancel is not None and cancel.is_set()) or time.monotonic() >= cfg["deadline"]:
                    token.cancel()
                    return

        watcher = threading.Thread(target=watch)
        backend = None
        watcher.start()
        try:
            profile = self.profile_factory(
                name="apollo-software-655",
                kind="podman",
                image=cfg["image"],
                network=True,
                podman_network_mode=NETWORK_MODE,
                read_only_root=True,
                drop_all_capabilities=True,
                no_new_privileges=True,
                run_as_user="1000:1000",
                workspace_tmpfs_bytes=64 * 1024 * 1024,
                tmp_tmpfs_bytes=512 * 1024 * 1024,
                timeout_seconds=min(remaining, 20),
                cpu_seconds=600,
                cpus=2,
                memory_bytes=2 * 1024**3,
                max_processes=128,
                max_open_files=256,
            )

            def owned_runner(argv, *, timeout_seconds=None):
                argv = list(argv)
                if argv[:4] == ["podman", "exec", "--workdir", "/workspace"] and argv[5:7] == [
                    "bash",
                    "-c",
                ]:
                    # Keep Core's canonical container-side spool/drain implementation.
                    return exec_in_streaming(
                        argv[4],
                        argv[7],
                        timeout_seconds=max(0.001, cfg["deadline"] - time.monotonic()),
                        cancellation=token,
                    )
                cleanup = argv[1] in ("kill", "rm")
                if cleanup and (output / "owned-container.json").exists():
                    owned = json.loads((output / "owned-container.json").read_text())
                    assert argv[-1] == owned["name"]
                    argv[-1] = owned["id"]
                budget = 5 if cleanup else max(0.001, min(20, cfg["deadline"] - time.monotonic()))
                if timeout_seconds is not None:
                    budget = min(budget, timeout_seconds)
                return default_runner(argv, timeout_seconds=budget)

            backend = self.backend_factory(
                profile=profile,
                instance_id=cfg["instance_id"],
                runner=owned_runner,
            )
            self.ownership_probe(cfg, backend.container_name)
            identity = backend.exec_argv_with_timeout(
                ["python3", "/opt/pi/acceptance/identity.py"], timeout_seconds=remaining_call()
            )
            assert identity.exit_code == 0, identity.stderr
            image_identity = json.loads(identity.stdout)
            assert image_identity["pi_version"] == "0.85.1"
            assert image_identity["assets"] == cfg["assets"], "image recipe assets differ"
            assert image_identity["sibling_sha256"] == cfg["assets"]["sibling-sentinel.txt"]
            (output / "image-identity.json").write_text(json.dumps(image_identity, indent=2))
            payload = output / "sandbox-input.json"
            payload.write_text(
                json.dumps(
                    {
                        "source": SOURCE,
                        "prompt": prompt,
                        "base_url": cfg["container_base_url"],
                        "alias": cfg["alias"],
                    }
                )
            )
            backend.exec_file_argv(
                ["python3", "/opt/pi/acceptance/bootstrap.py"],
                stdin_path=str(payload),
                timeout_seconds=remaining_call(),
            )
            command = shlex.join(
                [
                    "env",
                    "-i",
                    "HOME=/tmp/home",
                    "PATH=/usr/local/bin:/usr/bin:/bin",
                    "PI_CODING_AGENT_DIR=/tmp/pi-agent",
                    PI,
                    *argv[1:],
                    "-e",
                    "/opt/pi/acceptance/budget.mjs",
                ]
            )
            result = backend.exec_stream_with_timeout(
                command + " < /tmp/prompt.txt",
                timeout_seconds=max(0.001, cfg["deadline"] - time.monotonic()),
                cancellation=token,
            )
            (output / "pi.stdout.jsonl").write_text(result.stdout)
            (output / "pi.stderr.log").write_text(result.stderr)
            assert not result.sandbox or not result.sandbox.get("output_truncation"), (
                "Pi evidence truncated"
            )
            if result.exit_code == 0 and not token.cancelled:
                oracle = backend.exec_argv_with_timeout(
                    ["python3", "-I", "/opt/pi/acceptance/checks.py", "/workspace/arithmetic.py"],
                    timeout_seconds=remaining_call(),
                )
                (output / "independent-oracle.json").write_text(
                    json.dumps(
                        {
                            "exit_code": oracle.exit_code,
                            "stdout": oracle.stdout,
                            "stderr": oracle.stderr,
                        }
                    )
                )
                assert (
                    oracle.exit_code == 0 and oracle.stdout.strip() == "5 immutable checks passed"
                )
                after = backend.exec_argv_with_timeout(
                    ["python3", "/opt/pi/acceptance/identity.py"],
                    timeout_seconds=remaining_call(),
                )
                assert after.exit_code == 0 and json.loads(after.stdout) == image_identity
                export = output / "sandbox-result.json"
                source = (
                    "import json,pathlib,stat; p=pathlib.Path('/workspace/arithmetic.py'); "
                    "assert stat.S_ISREG(p.lstat().st_mode) and p.stat().st_size<=65536; "
                    "print(json.dumps({'source':p.read_text()}))"
                )
                backend.exec_file_argv(
                    ["python3", "-c", source],
                    stdout_path=str(export),
                    timeout_seconds=remaining_call(),
                )
                selected.write_text(json.loads(export.read_text())["source"])
            return CliRun(
                result.stdout,
                result.stderr,
                result.exit_code,
                timed_out=token.cancelled and time.monotonic() >= cfg["deadline"],
                cancelled=token.cancelled and time.monotonic() < cfg["deadline"],
            )
        finally:
            done.set()
            watcher.join(1)
            assert not watcher.is_alive()
            if backend is not None:
                backend.release()


def worker(config_path, argv):
    cfg = json.loads(Path(config_path).read_text())
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    result = IsolatedPiRunner(cfg)(
        [cfg["wrapper"], *argv],
        prompt=sys.stdin.read(128 * 1024),
        workspace=Path.cwd(),
        timeout_s=600,
        cancel=stop,
    )
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(worker(sys.argv[1], sys.argv[2:]))
