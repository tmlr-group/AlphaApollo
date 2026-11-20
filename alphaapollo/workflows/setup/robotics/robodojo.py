"""Preflight constraints for the fixed RoboDojo evaluation panel."""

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

    from alphaapollo.workflows.setup.robotics import methods
    from alphaapollo.workflows.setup.robotics.backends import _robodojo_options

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
            "--enable-depth",
            "--enable-calibration",
            "--output",
            "--port",
            "--eval-manifest",
            "--case-file",
            "--native-checkout",
        },
    )
    if config.deployment is None or config.deployment.type != "robodojo_native":
        raise ConfigError("RoboDojo requires deployment.type=robodojo_native")
    managed_only = {"command", "checkpoint", "shutdown_timeout_s", "reuse_for_task"}
    policy = dict(
        _closed_options(
            config.deployment.options,
            allowed=managed_only
            | {"lifecycle", "checkpoint_sha256", "port", "startup_timeout_s", "infer_timeout_s"},
            required={"checkpoint_sha256", "port"},
            where="deployment.options",
        )
    )
    # Managed recipes keep their recorded option set; only an explicit lifecycle is stored.
    lifecycle = policy.get("lifecycle", "managed")
    if lifecycle not in {"managed", "external"}:
        raise ConfigError("deployment.options.lifecycle must be 'managed' or 'external'")
    if lifecycle == "external":
        if profile.profile_id == "robodojo_harness_memory60_v1":
            raise ConfigError(
                "External RoboDojo policy does not support Memory60 task-scoped RNG; "
                "use the managed deployment with reuse_for_task=true"
            )
        # The operator starts one shared service; the episode only opens a session on it.
        forbidden = sorted(managed_only & policy.keys())
        if forbidden:
            raise ConfigError(f"external RoboDojo policy rejects managed-only fields: {forbidden}")
    else:
        missing = sorted({"command", "checkpoint"} - policy.keys())
        if missing:
            raise ConfigError(f"deployment.options is missing required keys: {missing}")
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
        if type(policy.get("reuse_for_task", False)) is not bool:
            raise ConfigError("reuse_for_task must be a boolean")
        if policy.get("reuse_for_task") and (
            profile.profile_id != "robodojo_harness_memory60_v1"
            or config.driver.type != "direct"
            or profile.replan_steps != 50
        ):
            raise ConfigError("Task-scoped policy is reserved for the Memory Direct VLA comparison")
        if not isinstance(policy["checkpoint"], str) or not policy["checkpoint"].strip():
            raise ConfigError("RoboDojo checkpoint must be a path")
    for key in ("native_checkout", "evaluation_panel"):
        if not isinstance(worker[key], str) or not worker[key].strip():
            raise ConfigError(f"RoboDojo {key} must be a path")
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
    timeouts = [
        (worker, "startup_timeout_s", 300.0),
        (policy, "startup_timeout_s", 180.0),
        (policy, "infer_timeout_s", 300.0),
    ]
    if lifecycle == "managed":
        timeouts.append((policy, "shutdown_timeout_s", 20.0))
    for values, key, default in timeouts:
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
        unsupported = set(spec.capabilities.tool_ids) - {
            "act",
            "control_arm",
            "vla_act",
            "finish",
            "view_env_state",
            "view_camera_meta",
            "inspect_image",
            "back_project",
            "locate",
            "grasp_plan",
            "execute_grasp",
            "review_history",
            "read_robotics_skill",
            "set_gripper",
            "retreat",
            "move_to",
            "rotate_wrist",
        }
        if unsupported:
            raise ConfigError(
                f"RoboDojo dual-arm backend does not support tools {sorted(unsupported)}"
            )
    else:
        raise ConfigError("RoboDojo requires direct or agent driver")
    return worker, policy, spec
