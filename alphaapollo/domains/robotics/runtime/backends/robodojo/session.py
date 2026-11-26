"""Task-scoped worker lifecycle with independent per-episode evidence."""

import errno
import hashlib
import json
import socket
import time
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import (
    ACTION_LAYOUT,
    validate_robodojo_task,
)
from alphadiana.data_preprocess.robotics.protocols.robodojo_panel import case_identity, native_panel

from alphaapollo.domains.robotics.runtime.backends.harness import REVISION as HARNESS_REVISION
from alphaapollo.domains.robotics.runtime.backends.robodojo.adapter import RoboDojoBackend
from alphaapollo.domains.robotics.runtime.backends.robodojo.rdsim_hostenv import (
    check_gpu,
    check_launch_root,
    check_native_checkout,
    preflight,
    uses_launcher,
    worker_shutdown_timeout,
)
from alphaapollo.domains.robotics.runtime.backends.robodojo.rpc import connect_robodojo
from alphaapollo.domains.robotics.runtime.episode import (
    ActionDispatchExpired,
    execute_with_dispatch_guard,
)
from alphaapollo.domains.robotics.runtime.services import ManagedProcesses, service_is_running
from alphaapollo.tool_execution.workspace import ArtifactStore


def _wait_for_available_port(port, timeout_s):
    """Allow a retired native socket to leave TIME_WAIT without connecting to it."""
    deadline = time.monotonic() + timeout_s if timeout_s else None
    while True:
        try:
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", port))
            return
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE or deadline is None or time.monotonic() >= deadline:
                raise RuntimeError(
                    f"RoboDojo port {port} is unavailable after prior worker cleanup"
                ) from exc
            time.sleep(0.25)


class ManagedRoboDojoBackend:
    action_layout = ACTION_LAYOUT

    def _ports_to_free(self, reuse_worker):
        """Ports this episode is about to bind: a new worker's, and an owned policy's.

        An external policy is a running operator-owned service on its port, so that port
        is never expected to be free.
        """
        ports = [] if reuse_worker else [self.worker["port"]]
        if (
            not self.policy.active
            and not getattr(self.policy, "external", False)
            and getattr(self.policy, "server_id", None) is None
        ):
            ports.append(self.policy.options["port"])
        return ports

    def __init__(self, *, worker, policy, root, artifact_root, eval_seed, isolate_processes=True):
        if type(worker.get("require_exact_layout", False)) is not bool:
            raise TypeError("require_exact_layout must be a boolean")
        preflight(worker["worker_command"])  # rd-sim launch mode only; raises before any start
        # An external shared policy declares no shutdown budget; the worker then gets a default
        # that also covers the rd-sim launcher's teardown bound.
        shutdown_timeout_s = worker_shutdown_timeout(
            worker["worker_command"], policy.options.get("shutdown_timeout_s")
        )
        check_gpu(worker["worker_command"])
        self.worker, self.policy = worker, policy
        # Absolute: worker arguments and RPC paths must also resolve inside an rd-sim container.
        self.root = Path(root).absolute() / "native"
        check_launch_root(worker["worker_command"], self.root)
        self.store = ArtifactStore(Path(artifact_root))
        self.eval_seed = eval_seed
        panel = json.loads(Path(worker["evaluation_panel"]).read_text())
        check_native_checkout(worker["worker_command"], worker["native_checkout"], panel)
        self.panel = native_panel(
            native_checkout=worker["native_checkout"],
            eval_seed=eval_seed,
            panel=panel,
        )
        if self.panel["eval_seed"] != eval_seed:
            raise ValueError("RoboDojo panel group differs from evaluation Profile")
        self._backend = None
        self._processes = ManagedProcesses(
            shutdown_timeout_s=shutdown_timeout_s,
            isolate_processes=isolate_processes,
        )
        self._episode_root = None
        self._closed = False
        self._policy_task = None
        self._has_run_worker = False
        self._worker_task = None
        self._worker_process = None
        self._rdsim_output = None  # worker --output in rd-sim launch mode (its records' prefix)
        self._broken = False
        self._fatal_error = None

    @property
    def fatal_error(self):
        return self._fatal_error

    def _spawn(self, name, command):
        return self._processes.spawn(self._episode_root, name, command)

    def reset(self, task, context):
        if self._closed or self._broken or self._episode_root is not None:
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
        identity = case_identity(self.panel, case)
        try:
            if self._policy_task != task.backend_metadata["native_task"]:
                self.policy.close()
                self._policy_task = task.backend_metadata["native_task"]
            if self._worker_task != case["runtime_task"] and self._backend is not None:
                self._release(final=True)
            reuse_worker = self._backend is not None
            if reuse_worker and not service_is_running(self._worker_process):
                raise RuntimeError("RoboDojo task worker exited; restart the task from layout zero")
            for port in self._ports_to_free(reuse_worker):
                # Never connect a readiness probe to a single-accept worker owned by someone else.
                timeout_s = 90 if self._has_run_worker and port == self.worker["port"] else 0
                _wait_for_available_port(port, timeout_s)
            self._episode_root = self.root / hashlib.sha256(context.episode_id.encode()).hexdigest()
            self._episode_root.mkdir(parents=True, exist_ok=False)
            selection = {"case": case, "identity": identity}
            extra_steps = task.backend_metadata.get("extra_episode_steps", 0)
            if extra_steps:
                selection["extra_episode_steps"] = extra_steps
            for name, value in (
                ("panel.json", self.panel),
                ("case.json", selection),
            ):
                (self._episode_root / name).write_text(json.dumps(value, indent=2))
            native = self._episode_root / "worker"
            if reuse_worker:
                self._backend.next_episode(
                    case_file=self._episode_root / "case.json", output=native
                )
            else:
                self._start_worker(case, native)
            reset = self._backend.reset(task, context)
            if "layout_candidates" in self.panel:
                reply = reset.info["native_reset"]["metadata"]
                actual = reply["layout_id"]
                candidates = self.panel["layout_candidates"][case["runtime_task"]]
                if (
                    not 0 <= actual < len(candidates)
                    or reply["evaluation_case"]["layout_sha256"]
                    != candidates[actual]["layout"]["sha256"]
                    or reply["evaluation_case"]["rollout_index"] != case["rollout_index"]
                ):
                    raise ValueError("Selected native layout is outside the verified reserve")
            self.policy.start(self._episode_root)
        except BaseException as error:
            self._broken = True
            self._fatal_error = error
            self._release(final=True)
            raise
        return replace(
            reset,
            info={
                **reset.to_dict()["info"],
                "native_output": str(native),
                "panel_sha256": self.panel["panel_sha256"],
                "worker_lifecycle": "task",
            },
        )

    def _start_worker(self, case, native):
        process = self._spawn(
            "worker",
            self.worker["worker_command"]
            + (["--enable-depth"] if self.worker.get("enable_depth") else [])
            + (["--enable-calibration"] if self.worker.get("enable_calibration") else [])
            + self._monocular_args()
            + [
                "--task",
                case["runtime_task"],
                "--native-checkout",
                self.worker["native_checkout"],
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
        self._rdsim_output = native if uses_launcher(self.worker["worker_command"]) else None
        self._worker_process = process
        self._worker_task = case["runtime_task"]
        deadline = time.monotonic() + self.worker["startup_timeout_s"]
        self._has_run_worker = True

        def require_launcher():
            if not service_is_running(process):
                status = process.poll()
                detail = f": {status}" if status is not None else ""
                raise RuntimeError(f"RoboDojo worker exited during startup{detail}")

        while True:
            require_launcher()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("RoboDojo worker startup timeout")
            try:
                client = connect_robodojo(
                    host="127.0.0.1",
                    port=self.worker["port"],
                    timeout_s=self.worker["timeout_s"],
                    connect_timeout_s=min(remaining, self.worker["timeout_s"]),
                )
                break
            except ConnectionRefusedError:
                time.sleep(min(0.1, remaining))
        try:
            require_launcher()
        except RuntimeError:
            with suppress(Exception):
                client.close()
            raise
        self._backend = RoboDojoBackend(
            client=client,
            artifact_store=self.store,
            expected_harness_revision=HARNESS_REVISION,
            require_exact_layout=self.worker.get("require_exact_layout", False),
        )

    def observe(self):
        return self._backend.observe()

    def execute(self, action):
        return self.execute_guarded(action, before_dispatch=None)

    def execute_guarded(self, action, *, before_dispatch):
        try:
            return execute_with_dispatch_guard(self._backend, action, before_dispatch)
        except ActionDispatchExpired:
            raise
        except BaseException as error:
            self._broken = True
            self._fatal_error = error
            raise

    def _monocular_args(self):
        monocular = self.worker.get("monocular_depth")
        if not monocular:
            return []
        return [
            "--monocular-depth-code",
            monocular["code"],
            "--monocular-depth-weights",
            monocular["weights"],
            "--monocular-depth-encoder",
            monocular.get("encoder", "vits"),
        ]

    def _has_depth(self):
        return bool(self.worker.get("enable_depth") or self.worker.get("monocular_depth"))

    def back_project(self, *, camera, pixel_x, pixel_y):
        if not self._has_depth():
            raise RuntimeError("RoboDojo metric depth is disabled")
        return self._backend.back_project(camera=camera, pixel_x=pixel_x, pixel_y=pixel_y)

    def surface_objects(self, *, camera):
        if not self._has_depth():
            raise RuntimeError("RoboDojo metric depth is disabled")
        return self._backend.surface_objects(camera=camera)

    def reach_check(self, *, arm, waypoints):
        return self._backend.reach_check(arm=arm, waypoints=waypoints)

    def grasp_geometry(self):
        if not self.worker.get("enable_depth"):
            return None
        return self._backend.grasp_geometry()

    def gripper_command_specs(self):
        return self._backend.gripper_command_specs()

    def motion_declaration(self):
        return self._backend.motion_declaration()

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

    def _rdsim_evidence(self, files):
        """rd-sim launch mode: add the launcher's records to ``files``; return their problems.

        ``<output>-rdsim.json`` must exist and hold the manifest check made when rd-sim started:
        a missing record or check means the run was never checked, which is not the same as a
        check that passed. ``<output>-rdsim-final.json`` appears once the worker has ended.
        """
        errors = []
        for name, key, required in (
            ("rdsim.json", "manifest_check_at_start", True),
            ("rdsim-final.json", "manifest_check", False),
        ):
            path = Path(f"{self._rdsim_output}-{name}")
            if not path.exists():
                if required:
                    errors.append(f"rd-sim record {path.name} is missing; the run was not checked")
                continue
            try:
                content = path.read_bytes()
                files[name] = {"path": str(path), "sha256": hashlib.sha256(content).hexdigest()}
                check = json.loads(content).get(key)
                if not isinstance(check, dict):
                    errors.append(f"rd-sim record {path.name} has no {key}")
                elif check.get("problems"):
                    errors.append(f"rd-sim {key}: " + "; ".join(check["problems"]))
            except (ValueError, OSError, AttributeError) as exc:
                errors.append(f"rd-sim record {path.name}: {exc}")
        return errors

    def finish_episode(self):
        evidence = {"policy_metadata": self.policy.metadata, "files": {}}
        errors = []
        try:
            if self._backend is not None:
                self._backend.finish(
                    reason="terminal"
                    if self._backend.terminated or self._backend.truncated
                    else "stopped_before_native_terminal"
                )
        except Exception as exc:
            errors.append(f"native finish: {type(exc).__name__}: {exc}")
            self._broken = True
            if self._fatal_error is None:
                self._fatal_error = exc
        final = self._broken
        try:
            self._release(final=final)
        except Exception as exc:
            errors.append(f"cleanup: {type(exc).__name__}: {exc}")
            self._broken = True
            if self._fatal_error is None:
                self._fatal_error = exc
            if not final:
                try:
                    self._release(final=True)
                except Exception as exc:
                    errors.append(f"final cleanup: {type(exc).__name__}: {exc}")
        native_outcome = None
        if self._episode_root is not None:
            for relative in (
                "worker/evaluation_outcome.json",
                "worker/summary.json",
                "worker/reset.json",
                "worker/native_evaluation.json",
                "worker/initial_observation_fingerprint.json",
                "worker/resolved_config.json",
                "worker/layout_selection.json",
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
        if self._rdsim_output is not None:
            errors += self._rdsim_evidence(evidence["files"])
        if self._worker_process is None:
            self._rdsim_output = None  # the worker is gone; a new one writes its own records
        evidence["native_outcome"] = native_outcome
        evidence["cleanup_errors"] = errors
        self._episode_root = None
        return evidence

    def _release(self, *, final=False):
        errors = []
        closers = [
            self.policy.close
            if final or not self.policy.options.get("reuse_for_task")
            else lambda: None,
        ]
        if final:
            closers += [
                self._backend.close if self._backend else lambda: None,
                self._processes.close,
            ]
        for close in closers:
            try:
                close()
            except Exception as exc:
                errors.append(str(exc))
        if final:
            self._backend = None
            self._worker_process = None
            self._worker_task = None
        if errors:
            raise RuntimeError(f"RoboDojo cleanup failed: {errors}")

    def close(self):
        if not self._closed:
            self._closed = True
            self._release(final=True)
