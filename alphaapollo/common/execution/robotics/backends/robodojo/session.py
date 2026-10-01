"""Episode-scoped worker lifecycle; simulator details stay behind RobotBackend."""

import hashlib
import json
import socket
import time
from dataclasses import replace
from pathlib import Path

from alphaapollo.common.execution.robotics.services import ManagedProcesses
from alphaapollo.common.execution.workspace import ArtifactStore

from ..harness import REVISION as HARNESS_REVISION
from .adapter import RoboDojoBackend
from .contracts import ACTION_LAYOUT, validate_robodojo_task
from .rpc import connect_robodojo
from .runtime import native_panel


class ManagedRoboDojoBackend:
    action_layout = ACTION_LAYOUT

    def __init__(self, *, worker, policy, root, artifact_root, eval_seed):
        self.worker, self.policy = worker, policy
        self.root = Path(root) / "native"
        self.store = ArtifactStore(Path(artifact_root))
        self.eval_seed = eval_seed
        panel = json.loads(Path(worker["evaluation_panel"]).read_text())
        self.panel = native_panel(
            source_checkout=worker["source_checkout"],
            native_checkout=worker["native_checkout"],
            eval_seed=eval_seed,
            panel=panel,
        )
        if self.panel["eval_seed"] != eval_seed:
            raise ValueError("RoboDojo panel group differs from evaluation Profile")
        self._backend = None
        self._processes = ManagedProcesses(shutdown_timeout_s=policy.options["shutdown_timeout_s"])
        self._episode_root = None
        self._closed = False

    def _spawn(self, name, command):
        return self._processes.spawn(self._episode_root, name, command)

    def reset(self, task, context):
        if self._closed or self._processes.active:
            raise RuntimeError("Previous RoboDojo episode must be finalized before reset")
        validate_robodojo_task(task)
        # Frozen DTOs contain nested mapping proxies; thaw through the public DTO.
        case = task.to_dict()["backend_metadata"]["case"]
        if (
            case not in self.panel["cases"]
            or task.backend_metadata["panel_sha256"] != self.panel["panel_sha256"]
            or context.initial_state_index != case["layout_id"]
            or context.simulator_seed != case["eval_seed"]
        ):
            raise ValueError("RoboDojo episode does not match the verified panel")
        for port in (self.worker["port"], self.policy.options["port"]):
            # Never connect a readiness probe to a single-accept worker owned by someone else.
            with socket.socket() as probe:
                # Closed native connections may leave TIME_WAIT on this port.
                # REUSEADDR still refuses an active listener, without mistaking
                # the previous episode's retired socket for another service.
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", port))
        self._episode_root = self.root / hashlib.sha256(context.episode_id.encode()).hexdigest()
        self._episode_root.mkdir(parents=True, exist_ok=False)
        identity = {
            key: case[key]
            for key in (
                "case_id",
                "task",
                "runtime_task",
                "variant",
                "eval_seed",
                "layout_id",
                "reset_seed",
                "simulator_initial_seed",
                "policy_rng_seed",
            )
        }
        identity.update(
            panel_id=self.panel["panel_id"],
            panel_sha256=self.panel["panel_sha256"],
            layout_sha256=case["layout"]["sha256"],
        )
        for name, value in (
            ("panel.json", self.panel),
            ("case.json", {"case": case, "identity": identity}),
        ):
            (self._episode_root / name).write_text(json.dumps(value, indent=2))
        native = self._episode_root / "worker"
        process = self._spawn(
            "worker",
            self.worker["worker_command"]
            + [
                "--task",
                case["runtime_task"],
                "--eval-seed",
                str(case["eval_seed"]),
                "--port",
                str(self.worker["port"]),
                "--output",
                str(native),
                "--eval-manifest",
                str(self._episode_root / "panel.json"),
                "--case-file",
                str(self._episode_root / "case.json"),
            ],
        )
        deadline = time.monotonic() + self.worker["startup_timeout_s"]
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"RoboDojo worker exited during startup: {process.returncode}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("RoboDojo worker startup timeout")
            try:
                client = connect_robodojo(
                    source_checkout=self.worker["source_checkout"],
                    host="127.0.0.1",
                    port=self.worker["port"],
                    timeout_s=self.worker["timeout_s"],
                    connect_timeout_s=min(remaining, self.worker["timeout_s"]),
                )
                break
            except ConnectionRefusedError:
                time.sleep(min(0.1, remaining))
        self._backend = RoboDojoBackend(
            client=client, artifact_store=self.store, expected_harness_revision=HARNESS_REVISION
        )
        reset = self._backend.reset(task, context)
        self.policy.start(self._episode_root)
        return replace(
            reset,
            info={
                **reset.to_dict()["info"],
                "native_output": str(native),
                "panel_sha256": self.panel["panel_sha256"],
            },
        )

    def observe(self):
        return self._backend.observe()

    def execute(self, action):
        return self._backend.execute(action)

    def action_capabilities(self):
        return self._backend.action_capabilities()

    def status(self):
        return self._backend.status()

    @property
    def steps_used(self):
        return self._backend.steps_used

    @property
    def terminated(self):
        return self._backend.terminated

    @property
    def truncated(self):
        return self._backend.truncated

    @property
    def success(self):
        return self._backend.success

    @property
    def termination_reason(self):
        return self._backend.termination_reason

    def finish_episode(self):
        evidence = {"policy_metadata": self.policy.metadata, "files": {}}
        errors = []
        try:
            if self._backend is not None:
                self._backend.finish(
                    reason="terminal"
                    if self._backend.terminated or self._backend.truncated
                    else "decision_budget"
                )
        except Exception as exc:
            errors.append(f"native finish: {type(exc).__name__}: {exc}")
        try:
            self._release()
        except Exception as exc:
            errors.append(f"cleanup: {type(exc).__name__}: {exc}")
        native_outcome = None
        if self._episode_root is not None:
            for relative in (
                "worker/evaluation_outcome.json",
                "worker/summary.json",
                "worker/reset.json",
                "worker/native_evaluation.json",
                "worker/initial_observation_fingerprint.json",
                "worker/resolved_config.json",
                "policy-identity.json",
                "panel.json",
                "case.json",
            ):
                path = self._episode_root / relative
                if path.exists():
                    try:
                        content = path.read_bytes()
                        evidence["files"][relative] = {
                            "path": str(path),
                            "sha256": hashlib.sha256(content).hexdigest(),
                        }
                        if relative == "worker/evaluation_outcome.json":
                            native_outcome = json.loads(content)
                            if not isinstance(native_outcome, dict):
                                raise ValueError("Native outcome must be an object")
                    except (ValueError, OSError) as exc:
                        errors.append(f"native evidence {relative}: {exc}")
                        native_outcome = None
        evidence["native_outcome"] = native_outcome
        evidence["cleanup_errors"] = errors
        self._episode_root = None
        return evidence

    def _release(self):
        errors = []
        for close in (
            self.policy.close,
            self._backend.close if self._backend else lambda: None,
            self._processes.close,
        ):
            try:
                close()
            except Exception as exc:
                errors.append(str(exc))
        self._backend = None
        if errors:
            raise RuntimeError(f"RoboDojo cleanup failed: {errors}")

    def close(self):
        if not self._closed:
            self._closed = True
            self._release()
