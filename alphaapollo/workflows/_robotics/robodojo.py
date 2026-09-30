"""Fresh native worker/policy ownership for the shared RoboDojo evaluator.

The same owner implements the run's backend and policy boundaries. Reset acquires
one pair, and evaluator finalization records native evidence and releases it before
the next case. Commands are trusted deployment configuration, never task inputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import subprocess
import time
from dataclasses import replace
from pathlib import Path

from alphaapollo.common.execution.robotics.backends.robodojo import (
    RoboDojoBackend,
    connect_robodojo,
)
from alphaapollo.common.execution.robotics.backends.robodojo_protocol import (
    ACTION_LAYOUT,
    GPT_AS_POLICY_REVISION,
    OPENPI_REVISION,
    ROBODOJO_REVISION,
    native_panel,
    validate_robodojo_task,
)
from alphaapollo.common.execution.tools.robotics.vla import VLARequest
from alphaapollo.common.execution.workspace import ArtifactStore
from alphaapollo.common.generation.vla.adapters.robodojo_openpi import (
    RoboDojoOpenPIAdapter,
    connect_robodojo_policy,
)
from alphaapollo.reasoning.robotics.controller import (
    EpisodeFailureStage,
    EpisodeOutcome,
    EpisodeValidity,
)
from alphaapollo.reasoning.robotics.methods._agentic.vla_provider import AgenticVLAProvider
from alphaapollo.workflows.config import ConfigError, _closed_options, _nested_resource


def _command(value, *, name, reserved):
    if (
        not isinstance(value, (list, tuple))
        or not value
        or any(not isinstance(v, str) or not v for v in value)
    ):
        raise ConfigError(f"{name} must be a nonempty argv sequence")
    if any(v.split("=", 1)[0] in reserved for v in value):
        raise ConfigError(f"{name} cannot override evaluator-owned arguments {sorted(reserved)}")
    return list(value)


def validate_config(config):
    """Reject unsupported methods and lifecycle settings before any process starts."""
    import math

    from alphaapollo.workflows._robotics import methods
    from alphaapollo.workflows._robotics.backends import _robodojo_options

    profile = config.evaluation_profile
    backend = _nested_resource(config.environment.options["backend"], where="backend")
    if backend.type != "robodojo" or profile.benchmark != "robodojo":
        raise ConfigError("RoboDojo Profile and backend must be selected together")
    if config.execution.scope != "diagnostic":
        raise ConfigError("RoboDojo panel integration is diagnostic-only; no leaderboard claim")
    if config.execution.concurrency != 1 or config.execution.resume:
        raise ConfigError("RoboDojo requires concurrency=1 and resume=false")
    if config.workflow is not None:
        raise ConfigError(
            "RoboDojo currently supports direct or single-agent evaluation, not Workflow graphs"
        )
    worker = _robodojo_options(backend.options)
    for key in ("native_checkout", "evaluation_panel", "worker_command"):
        if key not in worker:
            raise ConfigError(f"Shared RoboDojo evaluation requires backend.options.{key}")
    if worker["host"] != "127.0.0.1":
        raise ConfigError("Managed RoboDojo workers must bind loopback on the evaluator host")
    worker["worker_command"] = _command(
        worker["worker_command"],
        name="worker_command",
        reserved={
            "--task",
            "--eval-seed",
            "--output",
            "--port",
            "--eval-manifest",
            "--case-file",
        },
    )
    if config.deployment is None or config.deployment.type != "robodojo_native":
        raise ConfigError("RoboDojo requires deployment.type=robodojo_native")
    policy = dict(
        _closed_options(
            config.deployment.options,
            allowed={
                "command",
                "checkpoint",
                "checkpoint_sha256",
                "port",
                "startup_timeout_s",
                "infer_timeout_s",
                "shutdown_timeout_s",
            },
            required={"command", "checkpoint", "checkpoint_sha256", "port"},
            where="deployment.options",
        )
    )
    policy["command"] = _command(
        policy["command"],
        name="policy command",
        reserved={
            "--port",
            "--host",
            "--checkpoint",
            "--identity-output",
        },
    )
    for key in ("native_checkout", "evaluation_panel"):
        if not isinstance(worker[key], str) or not worker[key].strip():
            raise ConfigError(f"RoboDojo {key} must be a path")
    if not isinstance(policy["checkpoint"], str) or not policy["checkpoint"].strip():
        raise ConfigError("RoboDojo checkpoint must be a path")
    digest = policy["checkpoint_sha256"]
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ConfigError("RoboDojo checkpoint_sha256 must be a SHA256 digest")
    if (
        type(policy["port"]) is not int
        or not 1 <= policy["port"] <= 65535
        or policy["port"] == worker["port"]
    ):
        raise ConfigError("RoboDojo policy requires a distinct valid port")
    for values, key, default in (
        (worker, "startup_timeout_s", 300.0),
        (policy, "startup_timeout_s", 180.0),
        (policy, "infer_timeout_s", 300.0),
        (policy, "shutdown_timeout_s", 20.0),
    ):
        number = values.setdefault(key, default)
        if type(number) not in (int, float) or not math.isfinite(number) or number <= 0:
            raise ConfigError(f"RoboDojo {key} must be finite and positive")
    spec = None
    if config.driver.type == "direct":
        _closed_options(
            config.driver.options, allowed=set(), required=set(), where="driver.options"
        )
    elif config.driver.type == "agent":
        spec = methods._validate_agent_method_options(config)
        if spec.vla_review:
            raise ConfigError(
                "RoboDojo does not support the single-arm reviewed VLA control method"
            )
        unsupported = set(spec.tool_ids) - {
            "control_arm",
            "vla_act",
            "finish",
            "view_env_state",
            "inspect_image",
            "review_history",
        }
        if unsupported:
            raise ConfigError(
                f"RoboDojo dual-arm backend does not support tools {sorted(unsupported)}"
            )
    else:
        raise ConfigError("RoboDojo requires direct or agent driver")
    return worker, policy, spec


class RoboDojoEvaluationRuntime:
    """Episode-scoped native pair, reused only as a resource owner across the run."""

    action_layout = ACTION_LAYOUT

    def __init__(self, *, worker, policy, root, artifact_root, profile):
        self.worker, self.policy = worker, policy
        self.root = Path(root) / "native"
        self.store = ArtifactStore(Path(artifact_root))
        self.profile = profile
        panel = json.loads(Path(worker["evaluation_panel"]).read_text())
        self.panel = native_panel(
            source_checkout=worker["source_checkout"],
            native_checkout=worker["native_checkout"],
            eval_seed=profile.simulator_seed,
            panel=panel,
        )
        if self.panel["eval_seed"] != profile.simulator_seed:
            raise ConfigError("RoboDojo panel group differs from evaluation Profile")
        self._backend = self._policy = self._provider = None
        self._processes = []
        self._episode_root = None
        self._closed = False
        self._metadata = None

    def _spawn(self, name, command):
        log = (self._episode_root / f"{name}.log").open("wb")
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={
                    **os.environ,
                    "no_proxy": "127.0.0.1,localhost,::1",
                    "NO_PROXY": "127.0.0.1,localhost,::1",
                },
            )
        finally:
            log.close()
        self._processes.append((name, process))
        return process

    def reset(self, task, context):
        if self._closed or self._processes:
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
        for port in (self.worker["port"], self.policy["port"]):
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
        self._backend = RoboDojoBackend(client=client, artifact_store=self.store)
        reset = self._backend.reset(task, context)
        self._spawn(
            "policy",
            self.policy["command"]
            + [
                "--checkpoint",
                self.policy["checkpoint"],
                "--host",
                "127.0.0.1",
                "--port",
                str(self.policy["port"]),
                "--identity-output",
                str(self._episode_root / "policy-identity.json"),
            ],
        )
        self._policy = connect_robodojo_policy(
            host="127.0.0.1",
            port=self.policy["port"],
            startup_timeout_s=self.policy["startup_timeout_s"],
        )
        self._metadata = self._policy.get_server_metadata()
        if self._metadata.get("policy_rng_seed") != 0:
            raise ValueError("RoboDojo requires a fresh seed-0 policy server")
        adapter = RoboDojoOpenPIAdapter(
            policy=self._policy,
            load_artifact=self.store.get,
            checkpoint_sha256=self.policy["checkpoint_sha256"],
        )
        self._provider = AgenticVLAProvider(
            adapter=adapter,
            prediction_horizon=50,
            replan_steps=50,
            close_on_fatal=self._close_policy,
        )
        return replace(
            reset,
            info={
                **reset.to_dict()["info"],
                "native_output": str(native),
                "panel_sha256": self.panel["panel_sha256"],
            },
        )

    def _close_policy(self):
        if self._policy is not None:
            self._policy._ws.close()

    def infer(self, *, observation, prompt):
        if self._provider is None:
            raise RuntimeError("RoboDojo policy is not attached to an active episode")
        return self._provider.predict(
            VLARequest(prompt, observation, 50, timeout_s=self.policy["infer_timeout_s"])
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

    def finish_episode(self, result):
        evidence = {"policy_metadata": self._metadata, "files": {}}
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
        changes = {"execution_evidence": {**dict(result.execution_evidence), "robodojo": evidence}}
        if native_outcome and native_outcome.get("status") == "invalid_native_layout":
            changes.update(
                validity=EpisodeValidity.PROTOCOL_INVALID,
                outcome=None,
                terminal_reason="invalid_native_layout",
                failure_stage=EpisodeFailureStage.RESET,
            )
        if changes.get("validity", result.validity) is EpisodeValidity.VALID:
            if errors or native_outcome is None:
                changes.update(
                    validity=EpisodeValidity.EVIDENCE_INVALID,
                    outcome=None,
                    terminal_reason="native_evidence_invalid",
                    failure_stage=EpisodeFailureStage.FINALIZATION,
                    error="; ".join(errors) or "Native outcome is absent",
                )
            elif native_outcome.get("valid_for_success_rate") is not True:
                changes.update(
                    validity=EpisodeValidity.EVIDENCE_INVALID,
                    outcome=None,
                    terminal_reason=native_outcome.get("status", "native_evidence_invalid"),
                    failure_stage=EpisodeFailureStage.FINALIZATION,
                    error="Native episode is incomplete or invalid; excluded from success rate",
                )
            elif (
                native_outcome.get("complete") is not True
                or native_outcome.get("status") != "native_completed"
                or native_outcome.get("native_control_steps") != result.policy_steps
                or native_outcome.get("native_step_limit")
                != result.spec.task.backend_metadata["max_episode_steps"]
                or native_outcome.get("native_success")
                is not (result.outcome is EpisodeOutcome.SUCCESS)
            ):
                changes.update(
                    validity=EpisodeValidity.PROTOCOL_INVALID,
                    outcome=None,
                    terminal_reason="native_outcome_mismatch",
                    failure_stage=EpisodeFailureStage.FINALIZATION,
                    error="Shared and native task success disagree",
                )
        self._episode_root = None
        self._metadata = None
        return replace(result, **changes)

    def _release(self):
        errors = []
        for close in (self._close_policy, self._backend.close if self._backend else lambda: None):
            try:
                close()
            except Exception as exc:
                errors.append(exc)
        for name, process in reversed(self._processes):
            try:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + self.policy["shutdown_timeout_s"]
                while time.monotonic() < deadline:
                    process.poll()  # Reap the launcher, but also wait for its descendants.
                    try:
                        os.killpg(process.pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.1)
                else:
                    # A launcher can exit before an Isaac child that ignores
                    # SIGTERM. Reaping only the launcher would leak that child.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                process.wait(timeout=5)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        self._processes.clear()
        self._policy = self._provider = self._backend = None
        if errors:
            raise RuntimeError(f"RoboDojo cleanup failed: {errors}")

    def close(self):
        if not self._closed:
            self._closed = True
            self._release()


def compose(
    config,
    *,
    services,
    root,
    method_spec,
    verifier_specs,
    workflow_replica_index,
    pi_configured_default,
    pi_runner_version,
):
    from alphaapollo.reasoning.robotics.evaluator import RunScopedVLAAdapter
    from alphaapollo.workflows._resources.lifecycle import _shutdown_resources
    from alphaapollo.workflows._robotics import methods
    from alphaapollo.workflows._robotics.resources import RobotEvaluationResources

    worker, policy = services
    runtime = RoboDojoEvaluationRuntime(
        worker=worker,
        policy=policy,
        root=root or config.output.directory,
        artifact_root=config.environment.options["artifact_root"],
        profile=config.evaluation_profile,
    )
    owned = [runtime]
    try:
        adapter = RunScopedVLAAdapter(runtime, close_policy=runtime._close_policy)
        method, identity = methods._build_evaluation_method(
            config,
            method_spec=method_spec,
            root=root,
            workflow_replica_index=workflow_replica_index,
            verifier_specs=verifier_specs,
            adapter=adapter,
            load_artifact=runtime.store.get,
            owned=owned,
            pi_configured_default=pi_configured_default,
            pi_runner_version=pi_runner_version,
        )
        owned.append(method)
        return RobotEvaluationResources(
            driver=method,
            method=identity,
            adapter_identity={
                "type": "robodojo_native",
                "action_layout": ACTION_LAYOUT.to_dict(),
                "openpi_source_revision": OPENPI_REVISION,
            },
            deployment_identity={
                "type": "fresh_pair_per_episode",
                "checkpoint_sha256": policy["checkpoint_sha256"],
                "checkpoint_identity_verified": False,
                "policy_rng_seed": 0,
                "configuration_sha256": hashlib.sha256(
                    json.dumps({"worker": worker, "policy": policy}, sort_keys=True).encode()
                ).hexdigest(),
            },
            backend_identity={
                "type": "robodojo",
                "benchmark_revision": ROBODOJO_REVISION,
                "gpt_as_policy_revision": GPT_AS_POLICY_REVISION,
                "panel_sha256": runtime.panel["panel_sha256"],
                "diagnostic_only": True,
            },
            checkpoint_identity_verified=False,
            _backend_factory=lambda: runtime,
            _owned=owned,
            _fatal_adapter=adapter,
            finish_episode=runtime.finish_episode,
        )
    except BaseException:
        _shutdown_resources(owned)
        raise
