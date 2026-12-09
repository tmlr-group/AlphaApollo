"""Preflight constraints for the fixed RoboDojo evaluation panel."""

import math
from dataclasses import dataclass

from alphaapollo.workflows.config import ConfigError, _closed_options, _nested_resource

_TASK_POLICY_PROFILES = frozenset({"robodojo_harness_memory60_v1", "robodojo_official_v1"})
_WORKER_RESERVED_FLAGS = frozenset(
    {
        "--task",
        "--eval-seed",
        "--enable-depth",
        "--enable-calibration",
        "--monocular-depth-code",
        "--monocular-depth-weights",
        "--monocular-depth-encoder",
        "--output",
        "--port",
        "--eval-manifest",
        "--case-file",
        "--native-checkout",
    }
)
_POLICY_ALLOWED_OPTIONS = frozenset(
    {
        "lifecycle",
        "command",
        "checkpoint",
        "checkpoint_sha256",
        "port",
        "startup_timeout_s",
        "infer_timeout_s",
        "shutdown_timeout_s",
        "reuse_for_task",
        "shared",
        "max_batch",
        "window_ms",
        "max_pending",
        "harness_port",
    }
)
_EXTERNAL_FORBIDDEN_OPTIONS = frozenset(
    {
        "command",
        "checkpoint",
        "shutdown_timeout_s",
        "reuse_for_task",
        "shared",
        "max_batch",
        "window_ms",
        "max_pending",
        "harness_port",
    }
)
_POLICY_RESERVED_FLAGS = frozenset(
    {
        "--port",
        "--host",
        "--checkpoint",
        "--identity-output",
        "--server-id",
        "--stats-output",
        "--max-batch",
        "--window-ms",
        "--max-pending",
        "--request-timeout-s",
        "--harness-port",
    }
)
_SUPPORTED_AGENT_TOOLS = frozenset(
    {
        "control_arm",
        "vla_act",
        "finish",
        "view_env_state",
        "view_camera_meta",
        "inspect_image",
        "back_project",
        "locate",
        "review_history",
        "read_robotics_skill",
        "set_gripper",
        "retreat",
        "move_to",
        "rotate_wrist",
        "observe",
        "move",
        "grasp",
        "release",
        "wait",
    }
)


@dataclass(frozen=True)
class RoboDojoWorkerAssignment:
    port: int
    server_id: str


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


def _require_path(mapping, key):
    if not isinstance(mapping[key], str) or not mapping[key].strip():
        raise ConfigError(f"RoboDojo {key} must be a path")


def _require_positive_timeout(values, key, default):
    number = values.setdefault(key, default)
    if type(number) not in (int, float) or not math.isfinite(number) or number <= 0:
        raise ConfigError(f"RoboDojo {key} must be finite and positive")


def _native_requirements(config, policy):
    """Bind the harness engine to the run-owned shared service it must call."""
    harness_port = policy.get("harness_port")
    if config.execution.engine != "harness":
        if harness_port is not None:
            raise ConfigError("deployment.options.harness_port requires execution.engine='harness'")
        return
    if not policy.get("shared"):
        raise ConfigError(
            "RoboDojo harness execution requires deployment.options.shared=true: "
            "the run owns one batched pi0.5 service that also serves the harness protocol"
        )
    if harness_port is None:
        raise ConfigError("RoboDojo harness execution requires deployment.options.harness_port")
    if config.execution.parallel_unit != "task":
        raise ConfigError(
            "RoboDojo harness execution keeps whole task streams: parallel_unit='task'"
        )
    expected = f"ws://127.0.0.1:{harness_port}"
    if config.execution.harness_endpoint != expected:
        raise ConfigError(
            f"RoboDojo harness execution requires execution.harness_endpoint={expected!r}, "
            "the run-owned shared service"
        )


def validate_native(config):
    """Preflight the harness engine for RoboDojo before any resource is acquired."""
    if config.deployment is None or config.deployment.type != "robodojo_native":
        raise ConfigError("RoboDojo harness execution requires deployment.type=robodojo_native")
    options = config.deployment.options
    if type(options.get("shared", False)) is not bool:
        raise ConfigError("deployment.options.shared must be a boolean")
    _native_requirements(config, dict(options))


def _validate_profile_and_lifecycle(config):
    """Validate RoboDojo profile compatibility, backend pairing, and run lifecycle flags."""
    profile = config.evaluation_profile
    if profile.profile_id == "robodojo_official_v1" and (
        config.execution.engine != "harness" or config.driver.type != "direct"
    ):
        raise ConfigError("Official RoboDojo requires native harness Direct execution")
    if profile.profile_id == "robodojo_fast5x50_officialloop_v1" and config.driver.type != "direct":
        raise ConfigError("The Fast official-loop diagnostic is a Direct VLA check only")
    if profile.profile_id == "robodojo_rep_officialloop_v1" and config.driver.type != "direct":
        raise ConfigError(
            "The RoboDojo representative-subset official-loop profile is a Direct VLA check only"
        )
    backend = _nested_resource(config.environment.options["backend"], where="backend")
    if backend.type != "robodojo" or profile.benchmark != "robodojo":
        raise ConfigError("RoboDojo Profile and backend must be selected together")
    if config.execution.scope != "diagnostic":
        raise ConfigError("RoboDojo panel integration is diagnostic-only; no leaderboard claim")
    if config.execution.resume:
        raise ConfigError("RoboDojo requires resume=false")
    if config.workflow is not None:
        raise ConfigError(
            "RoboDojo currently supports direct or single-agent evaluation, not Workflow graphs"
        )
    return backend


def _validate_worker_options(config, backend):
    """Validate managed RoboDojo worker options and command-line boundaries."""
    from alphaapollo.workflows.setup.robotics.backends import _robodojo_options

    worker = _robodojo_options(backend.options)
    for key in ("native_checkout", "evaluation_panel", "worker_command"):
        if key not in worker:
            raise ConfigError(f"Shared RoboDojo evaluation requires backend.options.{key}")
    if worker["host"] != "127.0.0.1":
        raise ConfigError("Managed RoboDojo workers must bind loopback on the evaluator host")
    reserved = _WORKER_RESERVED_FLAGS | (
        {"--resume-layout-cursor"} if config.execution.concurrency > 1 else set()
    )
    worker["worker_command"] = _command(
        worker["worker_command"],
        name="worker_command",
        reserved=reserved,
    )
    return worker


def _validate_vla_free_agent(config, worker):
    """Validate a VLA-free RoboDojo agent run where no policy service is launched."""
    _require_positive_timeout(worker, "startup_timeout_s", 300.0)
    if config.execution.concurrency != 1:
        raise ConfigError("A RoboDojo agent without a VLA runs one episode per process")
    for key in ("native_checkout", "evaluation_panel"):
        _require_path(worker, key)


def _validate_external_policy(config, policy):
    """Validate an externally managed RoboDojo policy attachment."""
    if config.evaluation_profile.profile_id in _TASK_POLICY_PROFILES:
        raise ConfigError(
            "External RoboDojo policy does not support Memory60 task-scoped RNG; "
            "use the managed deployment with reuse_for_task=true"
        )
    forbidden = sorted(_EXTERNAL_FORBIDDEN_OPTIONS & policy.keys())
    if forbidden:
        raise ConfigError(f"external RoboDojo policy rejects managed-only fields: {forbidden}")
    if config.execution.concurrency != 1 or config.execution.engine == "harness":
        raise ConfigError("External RoboDojo policy currently supports one fresh episode per child")


def _validate_shared_batch_policy(config, policy):
    """Validate batching and task-reuse rules for a shared managed policy service."""
    from alphaapollo.domains.robotics.policy.serving.batching import validate_batch_options

    if config.driver.type != "direct" or (
        config.execution.concurrency <= 1 and config.execution.engine != "harness"
    ):
        raise ConfigError("Shared RoboDojo policy requires parallel Direct evaluation")
    if policy.get("reuse_for_task") and config.execution.engine != "harness":
        raise ConfigError("Shared task-scoped policy requires the native harness engine")
    if config.evaluation_profile.profile_id in _TASK_POLICY_PROFILES and not policy.get(
        "reuse_for_task"
    ):
        raise ConfigError("Memory60/official shared Direct evaluation requires reuse_for_task=true")
    policy.setdefault("max_batch", config.execution.concurrency)
    policy.setdefault("window_ms", 10.0)
    policy.setdefault("max_pending", max(128, config.execution.concurrency))
    try:
        validate_batch_options(policy["max_batch"], policy["window_ms"], policy["max_pending"])
    except ValueError as error:
        raise ConfigError(str(error)) from error
    if policy["max_pending"] < config.execution.concurrency:
        raise ConfigError("max_pending must cover all concurrent workers")


def _validate_managed_policy(config, policy):
    """Validate a run-owned managed RoboDojo policy process and its batching/harness options."""
    profile = config.evaluation_profile
    missing = sorted({"command", "checkpoint"} - policy.keys())
    if missing:
        raise ConfigError(f"deployment.options is missing required keys: {missing}")
    policy["command"] = _command(
        policy["command"],
        name="policy command",
        reserved=_POLICY_RESERVED_FLAGS,
    )
    if type(policy.get("shared", False)) is not bool:
        raise ConfigError("deployment.options.shared must be a boolean")
    if policy.get("shared"):
        _validate_shared_batch_policy(config, policy)
    elif config.execution.concurrency != 1:
        raise ConfigError("Parallel RoboDojo requires deployment.options.shared=true")
    elif {"max_batch", "window_ms", "max_pending", "harness_port"} & policy.keys():
        raise ConfigError("Batch options require deployment.options.shared=true")
    _native_requirements(config, policy)
    if type(policy.get("reuse_for_task", False)) is not bool:
        raise ConfigError("reuse_for_task must be a boolean")
    if policy.get("reuse_for_task") and (
        profile.profile_id not in _TASK_POLICY_PROFILES
        or config.driver.type != "direct"
        or profile.replan_steps != 50
    ):
        raise ConfigError("Task-scoped policy requires a Memory60 or official Direct VLA profile")
    _require_path(policy, "checkpoint")


def _validate_policy_ports_and_timeouts(config, worker, policy, *, lifecycle):
    """Validate worker/policy paths, checkpoint digest, disjoint ports, and timeouts."""
    for key in ("native_checkout", "evaluation_panel"):
        _require_path(worker, key)
    digest = policy["checkpoint_sha256"]
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ConfigError("RoboDojo checkpoint_sha256 must be a SHA256 digest")
    concurrency = config.execution.concurrency
    worker_port = worker["port"]
    if (
        type(policy["port"]) is not int
        or not 1 <= policy["port"] <= 65535
        or worker_port <= policy["port"] < worker_port + concurrency
    ):
        raise ConfigError("RoboDojo policy requires a distinct valid port")
    if worker_port + concurrency - 1 > 65535:
        raise ConfigError("RoboDojo worker port range exceeds 65535")
    harness_port = policy.get("harness_port")
    if harness_port is not None and (
        type(harness_port) is not int
        or not 1 <= harness_port <= 65535
        or harness_port == policy["port"]
        or worker_port <= harness_port < worker_port + concurrency
    ):
        raise ConfigError("RoboDojo harness_port must be a distinct valid port")
    timeouts = [
        (worker, "startup_timeout_s", 300.0),
        (policy, "startup_timeout_s", 180.0),
        (policy, "infer_timeout_s", 300.0),
    ]
    if lifecycle == "managed":
        timeouts.append((policy, "shutdown_timeout_s", 30.0))
    for values, key, default in timeouts:
        _require_positive_timeout(values, key, default)


def _validate_policy_deployment(config, worker):
    """Validate the ``robodojo_native`` deployment block and return normalized policy options."""
    if config.deployment is None or config.deployment.type != "robodojo_native":
        raise ConfigError("RoboDojo requires deployment.type=robodojo_native")
    policy = dict(
        _closed_options(
            config.deployment.options,
            allowed=_POLICY_ALLOWED_OPTIONS,
            required={"checkpoint_sha256", "port"},
            where="deployment.options",
        )
    )
    lifecycle = policy.get("lifecycle", "managed")
    if lifecycle not in {"managed", "external"}:
        raise ConfigError("deployment.options.lifecycle must be 'managed' or 'external'")
    if lifecycle == "external":
        _validate_external_policy(config, policy)
    else:
        _validate_managed_policy(config, policy)
    _validate_policy_ports_and_timeouts(config, worker, policy, lifecycle=lifecycle)
    return policy


def _validate_driver_options(config, policy):
    """Validate driver mode, agent toolset grants, and method spec compatibility."""
    from alphaapollo.workflows.setup.robotics import methods

    if config.driver.type == "direct":
        _closed_options(
            config.driver.options, allowed=set(), required=set(), where="driver.options"
        )
        return None
    if config.driver.type == "agent":
        spec = methods._validate_agent_method_options(config)
        if spec.vla_review:
            raise ConfigError(
                "RoboDojo does not support the single-arm reviewed VLA control method"
            )
        if policy is None and "vla_act" in spec.capabilities.tool_ids:
            raise ConfigError(
                "granting vla_act on RoboDojo requires deployment.type=robodojo_native"
            )
        unsupported = set(spec.capabilities.tool_ids) - _SUPPORTED_AGENT_TOOLS
        if unsupported:
            raise ConfigError(
                f"RoboDojo dual-arm backend does not support tools {sorted(unsupported)}"
            )
        return spec
    if config.driver.type == "replay":
        return methods._replay_method_spec(config.driver)
    raise ConfigError("RoboDojo requires direct, agent or replay driver")


def validate_config(config):
    """Reject unsupported methods and lifecycle settings before any process starts."""
    backend = _validate_profile_and_lifecycle(config)
    worker = _validate_worker_options(config, backend)
    if config.deployment is None and config.driver.type == "agent" and config.policy is None:
        # A VLA-free agent method: no policy service is started or attached.
        _validate_vla_free_agent(config, worker)
        policy = None
    else:
        policy = _validate_policy_deployment(config, worker)
    spec = _validate_driver_options(config, policy)
    return worker, policy, spec
