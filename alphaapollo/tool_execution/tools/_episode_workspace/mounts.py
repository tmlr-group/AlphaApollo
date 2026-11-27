"""Container mount layout, cgroup limit negotiation, shell env, and idle probing."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from alphaapollo.tool_execution.tools._episode_workspace.policy import (
    _CGROUP_CONTROLLERS,
    _LIMIT_FALLBACKS,
    agent_area_watch_bounds,
)
from alphaapollo.tool_execution.tools._harness_area import HarnessArea
from alphaapollo.tool_execution.tools.pi_file_tools import OPERATIONS
from alphaapollo.tool_execution.tools.pi_shell_tools import (
    FILE_SIZE_LIMIT_BYTES,
    SUPERVISOR,
    TMP_SIZE,
)

_TOOLS_DIR = Path(__file__).resolve().parent.parent
_WORKER = _TOOLS_DIR / "_episode_worker.py"
_BOUNDED_CORE = _TOOLS_DIR / "_bounded_write_worker.py"
_READONLY_CORE = _TOOLS_DIR / "_readonly_worker.py"


def configure_episode_mounts(
    temporary: Path,
    data: Path,
    reader: Path,
    metadata: Path,
    *,
    cited_calls: Callable[[], set[int]] | None,
    has_pi_tools: bool,
    extra_mounts: Mapping[str, Path],
) -> tuple[HarnessArea, dict[str, Path]]:
    """Stage the harness area, writable agent mounts, and read-only worker scripts."""

    harness = HarnessArea(temporary / "harness", cited_calls=cited_calls)
    agent = temporary / "agent"
    agent.mkdir(mode=0o700)
    for name in ("notes", "scripts"):
        (agent / name).mkdir(mode=0o700)
    core = temporary / "readonly-core.py"
    core.write_bytes(_READONLY_CORE.read_bytes())
    core.chmod(0o444)
    bounded = temporary / "bounded-core.py"
    bounded.write_bytes(_BOUNDED_CORE.read_bytes())
    bounded.chmod(0o444)
    reader.chmod(0o600)
    reader.write_bytes(_WORKER.read_bytes())
    reader.chmod(0o444)
    mounts: dict[str, Path] = {
        "/workspace": harness.root,
        "/workspace/notes": agent / "notes",
        "/workspace/scripts": agent / "scripts",
        "/opt/workspace-reader.py": reader,
        "/opt/readonly-core.py": core,
        "/opt/bounded-core.py": bounded,
        "/opt/workspace-manifest.json": metadata,
    }
    if has_pi_tools:
        operations = temporary / "pi-operations.py"
        operations.write_bytes(OPERATIONS.read_bytes())
        operations.chmod(0o444)
        mounts["/opt/pi-operations.py"] = operations
    for name in ("robokit", "skills", "memory"):
        if (data / name).is_dir():
            mounts["/workspace/" + name] = data / name
    mounts.update(extra_mounts)
    return harness, mounts


def extra_episode_mounts(temporary: Path, *, has_shell: bool, robot: Any) -> dict[str, Path]:
    """Further read-only mounts as ``{container path: host path}``."""

    mounts: dict[str, Path] = {}
    if has_shell:
        runner = temporary / "shell-runner.py"
        runner.write_bytes(SUPERVISOR.read_bytes())
        runner.chmod(0o444)
        mounts["/opt/shell-runner.py"] = runner
    if robot is not None:
        # The robot module and its Unix socket, both read-only (see attach_robot).
        mounts.update(robot.mounts)
    return mounts


def compute_cgroup_limits(engine_info: Mapping[str, Any]) -> frozenset[str]:
    """Return the subset of shell limits whose cgroup v2 controllers this engine delegates."""

    # Each limit is passed only when its controller is delegated to this engine:
    # rootless cgroup v1 ignores all of them, and a cgroup v2 host may delegate
    # only some (Podman refuses to start a container with --cpus and no cpu).
    host = engine_info.get("host", {})
    controllers = (
        set(host.get("cgroupControllers") or ()) if host.get("cgroupVersion") == "v2" else set()
    )
    return frozenset(
        name for name, controller in _CGROUP_CONTROLLERS.items() if controller in controllers
    )


def shell_container_arguments(
    base_arguments: list[str],
    shell_options: Any,
    cgroup_limits: frozenset[str],
) -> list[str]:
    """Append delegated cgroup limit flags and the scratch ``/tmp`` tmpfs mount."""

    arguments = list(base_arguments)
    if "pids_limit" in cgroup_limits:
        arguments.append(f"--pids-limit={shell_options.pids_limit}")
    if "memory" in cgroup_limits:
        # Without --memory-swap the container may use as much swap again.
        arguments += [f"--memory={shell_options.memory}", f"--memory-swap={shell_options.memory}"]
    if "cpus" in cgroup_limits:
        arguments.append(f"--cpus={shell_options.cpus:g}")
    # Scratch space for commands; the root file system stays read-only.
    return [*arguments, f"--tmpfs=/tmp:rw,noexec,nosuid,nodev,size={TMP_SIZE}"]


def build_shell_environment(files: Mapping[str, Any], robot: Any) -> dict[str, str]:
    """Variables added to the fixed environment of every command.

    With the robot module, ``PYTHONPATH`` lets a program ``import robot``.
    When skills are mounted under ``/workspace/skills/<name>/scripts``, those
    read-only script directories are appended to ``PYTHONPATH`` so programs can
    import skill helpers directly without ``sys.path`` boilerplate.
    """

    env = {} if robot is None else dict(robot.container_environment)
    skill_dirs = sorted(
        {
            f"/workspace/{parts[0]}/{parts[1]}/{parts[2]}"
            for path in files
            for parts in (path.split("/"),)
            if len(parts) == 4 and parts[0] == "skills" and parts[2] == "scripts"
        }
    )
    if skill_dirs:
        existing = env.get("PYTHONPATH", "")
        parts = ([existing] if existing else []) + skill_dirs
        env["PYTHONPATH"] = ":".join(parts)
    return env


def container_is_idle(run_fn: Callable[..., tuple[int, str]], container: str) -> bool:
    """True when, seen from the engine, only the container's init is running.

    Checked from the host after each command, independently of what the
    runner inside reported. A process that is still exiting gets a moment.
    """

    for attempt in range(5):
        if attempt:
            time.sleep(0.2)
        try:
            code, output = run_fn(["top", container, "pid"], time.monotonic() + 30, cleanup=True)
        except Exception:  # noqa: BLE001 - unknown means not idle
            return False
        if code:
            return False
        if output.split() == ["PID", "1"]:
            return True
    return False


def build_shell_evidence(
    shell_options: Any,
    cgroup_limits: frozenset[str] | None,
    shell_observed: Mapping[str, Any],
) -> dict[str, Any]:
    """What bounds a command, as enforced on this engine rather than as configured."""

    max_bytes, max_entries, min_free_bytes, watch_interval_s, _ = agent_area_watch_bounds()
    if cgroup_limits is None:
        enforcement, scope = None, "shell enabled; the container was not created"
    else:
        # Per limit: a cgroup limit on the container, or the runner's fallback.
        enforcement = {
            name: "cgroup" if name in cgroup_limits else fallback
            for name, fallback in _LIMIT_FALLBACKS.items()
        }
        scope = (
            "per limit: cgroup = enforced on the container (memory without swap); "
            "runner_watch = the runner samples the container's tasks or the resident "
            "memory of its processes every 0.1 s and stops the command past the limit "
            "(a burst shorter than that is not seen; RLIMIT_NPROC at 4x and RLIMIT_AS "
            "per process remain as backstops); "
            "none = not contained (CPU affinity is set but the command can widen it)"
        )
    return {
        "fixed_file_operations_only": False,
        "shell_enabled": True,
        "resource_scope": scope,
        "resource_limits": {
            "requested": {
                "pids_limit": shell_options.pids_limit,
                "memory": shell_options.memory,
                "cpus": shell_options.cpus,
            },
            "enforcement": enforcement,
            # As the runner of the last command saw them from inside.
            "observed": dict(shell_observed),
            "file_size_bytes": FILE_SIZE_LIMIT_BYTES,
            "tmp_size": TMP_SIZE,
            # Host-side watch of notes/ and scripts/ while a command runs.
            "agent_area_watch": {
                "max_bytes": max_bytes,
                "max_entries": max_entries,
                "min_free_bytes": min_free_bytes,
                "interval_s": watch_interval_s,
            },
        },
    }
