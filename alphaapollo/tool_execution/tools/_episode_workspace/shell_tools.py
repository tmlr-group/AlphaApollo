"""Pi file/shell tool dispatch, host-side area watching, and bash receipt assembly."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import math
import os
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from alphaapollo.tool_execution.tools._episode_workspace.policy import (
    _PI_OUTPUT_BYTES,
    agent_area_usage,
    agent_area_watch_bounds,
)
from alphaapollo.tool_execution.tools._harness_area import MAX_OBS_FILE_BYTES
from alphaapollo.tool_execution.tools._readonly_worker import normalized_path
from alphaapollo.tool_execution.tools._shell_runner import _MAX_ERROR_CHARS
from alphaapollo.tool_execution.tools.pi_shell_tools import (
    CALL_OVERHEAD_S,
    FILE_SIZE_LIMIT_BYTES,
    OUTPUT_LIMIT_BYTES,
    SHELL_TOOL_IDS,
    memory_bytes,
)
from alphaapollo.tool_execution.tools.readonly_podman import WorkspaceRefusal


def build_shell_request(
    shell_options: Any,
    temporary: Path,
    cgroup_limits: frozenset[str] | None,
    nonce: str,
    shell_env: Mapping[str, str],
    deadline: float,
) -> dict[str, Any]:
    """The limits one command runs under, within what is left of this call."""

    # The call's deadline leaves CALL_OVERHEAD_S around the command; the limits
    # shrink only when the Environment gave this call less time than that.
    budget = max(1, math.floor(deadline - time.monotonic() - CALL_OVERHEAD_S / 2))
    activity = temporary / "robot-activity"
    activity.unlink(missing_ok=True)
    limits: dict[str, Any] = {"file_size": FILE_SIZE_LIMIT_BYTES}
    enforced = cgroup_limits or frozenset()
    if "pids_limit" not in enforced:
        limits["processes"] = shell_options.pids_limit
    if "memory" not in enforced:
        limits["address_space"] = memory_bytes(shell_options.memory)
        limits["memory"] = memory_bytes(shell_options.memory)
    if "cpus" not in enforced:
        limits.update(
            cpu_affinity=max(1, math.ceil(shell_options.cpus)),
            cpu_offset=int(nonce[:8], 16),
        )
    return {
        "timeout_s": min(shell_options.timeout_s, budget),
        "robot_timeout_s": min(shell_options.max_timeout_s, budget),
        "activity_file": str(activity),
        "output_limit": OUTPUT_LIMIT_BYTES,
        "limits": limits,
        "threads": max(1, math.ceil(shell_options.cpus)),
        "env": dict(shell_env),
    }


@contextlib.contextmanager
def watching_agent_area(
    temporary: Path,
    run_fn: Callable[..., Any],
    container: str,
    stop: threading.Event,
    verdict: dict[str, Any],
):
    """Watch notes/ and scripts/ while a command runs; stop it past the bounds.

    They are host directories (bind mounts) whose quota is applied only after
    the call, so a command could otherwise fill the host file system until
    its time limit. Past a bound ``stop`` is set (the command is stopped like
    at a timeout) and, if the call has not ended ``_HARD_STOP_S`` later, the
    container is stopped. ``verdict`` then holds what was seen.
    """

    max_bytes, max_entries, min_free_bytes, watch_interval_s, hard_stop_s = (
        agent_area_watch_bounds()
    )
    agent = temporary / "agent"
    directories = (agent / "notes", agent / "scripts")
    finished = threading.Event()

    def free_bytes() -> int:
        info = os.statvfs(agent)
        return info.f_bavail * info.f_frsize

    def watch() -> None:
        try:
            free_at_start = free_bytes()
            while not finished.wait(watch_interval_s):
                size, entries = agent_area_usage(directories, max_entries=max_entries)
                free = free_bytes()
                if (
                    size > max_bytes
                    or entries > max_entries
                    or (free < min_free_bytes and free < free_at_start)
                ):
                    verdict.update(bytes=size, entries=entries, free_bytes=free)
                    break
            else:
                return
        except Exception as error:  # noqa: BLE001 - an unreadable area stops the command
            verdict.update(error=type(error).__name__)
        stop.set()
        if not finished.wait(hard_stop_s):
            verdict["container_stopped"] = True
            try:
                run_fn(
                    ["stop", "--time", "0", container],
                    time.monotonic() + 30,
                    cleanup=True,
                )
            except Exception:  # noqa: BLE001 - the lost runner then restarts it again
                pass

    watcher = threading.Thread(target=watch, name="agent-area-watch", daemon=True)
    watcher.start()
    try:
        yield
    finally:
        finished.set()
        watcher.join()


def _verify_pi_writes(
    tool: str,
    arguments: Mapping[str, Any],
    writes: list[dict[str, Any]],
    written_map: dict[str, str],
    files_map: dict[str, str],
) -> None:
    for written in writes:
        path = normalized_path(arguments.get("path", ""))
        # Pi's edit computes the new text; the adapter returns it with the receipt.
        content = written.pop("content", None) if tool == "edit" else arguments.get("content")
        if (
            tool not in ("write", "edit")
            or not isinstance(content, str)
            or written
            != {
                "path": path,
                "bytes": len(content.encode("utf-8")),
                "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        ):
            raise RuntimeError("workspace write receipt identity mismatch")
        written_map[path] = written["sha256"]
        files_map[path] = content


def run_pi_tool_call(
    executor: Any, tool: str, arguments: Mapping[str, Any], deadline: float
) -> str:
    """Run Pi's own tool; its file operations run in ``executor``'s container."""

    request: dict[str, Any] = {
        "tool": tool,
        "arguments": dict(arguments),
        "call_id": executor._current_call or "prepare",
        "engine": executor._engine,
        "engine_env": executor._env,
        "container": executor._container,
        "python": executor._python,
        "written": executor._written,
    }
    tools = executor._pi
    if executor._shell is not None and tool in SHELL_TOOL_IDS:
        tools = executor._shell
        request["shell"] = executor._shell_request(deadline)

    def call():
        return tools.call(request, timeout_s=max(0.001, deadline - time.monotonic()))

    watch: dict[str, Any] = {}
    if tool == "bash":
        # Set by the area watch or the robot relay: the command is stopped like
        # at a timeout (pi_shell_tools.mjs), and the container restarted after.
        stop = threading.Event()

        def call():  # noqa: F811 - a bash call can be stopped while it runs
            with executor._watching_agent_area(stop, watch):
                return tools.call(
                    request, timeout_s=max(0.001, deadline - time.monotonic()), stop=stop
                )

    if executor._robot is not None and tool == "bash":
        # The command runs on a helper thread while the robot actions of its
        # program are stepped here, on the thread of this bash step. Actions are
        # admitted until the longest time this command may run; the relay stops
        # the program when the episode ends or the call's actions are used up.
        result = executor._robot.during_bash(
            executor._current_call,
            call,
            timeout_s=request["shell"]["robot_timeout_s"],
            stop=stop.set,
        )
    else:
        result = call()
    # A command is not a file operation, and Pi refuses a malformed edit before
    # it reads the file; every other call reports the kernel facts it ran under.
    if not result["kernel_facts"] and not (
        tools is executor._shell and (tool == "bash" or result["isError"])
    ):
        raise RuntimeError("Pi file tool made no workspace operation")
    for facts in result["kernel_facts"]:
        executor._validate_kernel_facts(facts)
        executor._facts = facts
    _verify_pi_writes(tool, arguments, result["writes"], executor._written, executor._files)
    texts = [b["text"] for b in result["content"] if b.get("type") == "text"]
    images = [b for b in result["content"] if b.get("type") == "image"]
    text = "\n".join(t for t in texts if isinstance(t, str))
    if tool == "bash":
        text = executor._finish_bash(result["shell"], text, watch)
    if len(images) > 1 or len(text.encode("utf-8")) > _PI_OUTPUT_BYTES:
        raise RuntimeError("Pi file tool returned an oversized result")
    if result["isError"]:
        raise WorkspaceRefusal(text)
    if images:
        media, data = images[0].get("mimeType"), base64.b64decode(images[0].get("data", ""))
        if media not in {"image/png", "image/jpeg"} or len(data) > MAX_OBS_FILE_BYTES:
            raise RuntimeError("Pi file tool returned an unexpected image")
        with executor._image_lock:
            executor._images[executor._current_call] = (media, data)
    return text


def _append_bash_notices(
    text: str,
    shell_options: Any,
    runner: Mapping[str, Any],
    watch: Mapping[str, Any],
    removed: list[tuple[str, str]],
) -> tuple[str, str | None, dict[str, Any]]:
    max_bytes, max_entries, _, _, _ = agent_area_watch_bounds()
    exceeded = runner.get("exceeded") or {}
    failure = runner.get("runner_error")
    if isinstance(failure, str) and failure:
        failure = failure[:_MAX_ERROR_CHARS]
        text += (
            f"\n\n[The workspace could not run the command ({failure}). This is a fault "
            "of the workspace, not of the command; the container was restarted.]"
        )
    else:
        failure = None
    if exceeded:
        what = (
            f"more than {shell_options.pids_limit} processes and threads"
            if "processes" in exceeded
            else f"more than {memory_bytes(shell_options.memory) // 2**20} MiB of memory"
        )
        text += f"\n\n[The command was stopped: together its processes used {what}.]"
    if watch:
        text += (
            "\n\n[The command was stopped: while it ran, notes/ and scripts/ grew past "
            f"{max_bytes // (1024 * 1024)} MiB or {max_entries} "
            "entries, or the host disk ran low. Use /tmp for large or many files.]"
        )
    if removed:
        listed = "; ".join(f"{path} ({reason})" for path, reason in removed[:10])
        more = f" and {len(removed) - 10} more" if len(removed) > 10 else ""
        text += (
            f"\n\n[Removed from the workspace: {listed}{more}. notes/<name> and "
            "scripts/<name> hold plain UTF-8 text files of at most 16 KiB, 32 files and "
            "256 KiB per episode; use /tmp for anything else.]"
        )
    return text, failure, dict(exceeded)


def _build_bash_receipt(
    facts: Mapping[str, Any],
    text: str,
    *,
    restarted: bool,
    removed: list[tuple[str, str]],
    exceeded: dict[str, Any],
    failure: str | None,
    watch: Mapping[str, Any],
) -> dict[str, Any]:
    receipt: dict[str, Any] = {
        key: facts.get(key)
        for key in (
            "command_bytes",
            "exit_code",
            "duration_s",
            "timeout_s",
            "timed_out",
            "timeout_extended",
            "output_bytes",
            "output_capped",
        )
    }
    receipt.update(
        returned_bytes=len(text.encode("utf-8")),
        container_restarted=restarted,
        removed_files=[path for path, _ in removed],
        stopped_by_host=bool(facts.get("stopped_by_host")),
    )
    if exceeded:
        receipt["limit_exceeded"] = dict(exceeded)
    if failure:
        receipt["runner_error"] = failure
    if watch:
        receipt["agent_area_exceeded"] = dict(watch)
    return receipt


def finish_bash(
    executor: Any,
    facts: Mapping[str, Any],
    text: str,
    watch: Mapping[str, Any] | None = None,
    *,
    recover_container: Callable[[], None],
) -> str:
    """Record what the command did and bring the agent's files back under the rules."""

    runner = facts.get("runner") or {}
    watch = watch or {}
    # The runner's status is trusted only for a command that ended by itself
    # and was not stopped; otherwise, or when the engine shows any process
    # besides init, the container is restarted: that ends everything in it.
    doubt = bool(
        facts.get("lost")
        or facts.get("timed_out")
        or facts.get("output_capped")
        or facts.get("stopped_by_host")
        or watch
        or not isinstance(runner.get("exit_code"), int)
        or runner.get("stopped") is not False
        or runner.get("processes_left")
    )
    restarted = doubt or not executor._container_is_idle()
    if restarted:
        # Nothing confirmed that the command and its children ended.
        recover_container()
    executor._shell_observed = {
        key: runner[key] for key in ("limits", "cgroup", "shell") if key in runner
    }
    removed = executor._resync()
    text, failure, exceeded = _append_bash_notices(
        text, executor._shell.options, runner, watch, removed
    )
    receipt = _build_bash_receipt(
        facts,
        text,
        restarted=restarted,
        removed=removed,
        exceeded=exceeded,
        failure=failure,
        watch=watch,
    )
    executor._calls[-1]["shell"] = receipt
    with executor._image_lock:
        executor._shell_receipts[executor._current_call] = receipt
    return text
