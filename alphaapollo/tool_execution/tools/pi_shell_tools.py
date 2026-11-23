"""Pi Coding Agent's own ``bash`` and ``edit`` for the episode workspace (opt-in).

With ``driver.options.workspace.shell.enabled: true`` (which requires
``file_tools: pi``) the model also gets Pi's ``bash`` and ``edit``: Pi's
descriptions, schemas, output truncation and exit-code texts. Each call is one
Environment step like any workspace call. Pi's tool code runs with Node on the
host (``pi_shell_tools.mjs``); the command runs inside the episode container
under the fixed runner (``_shell_runner.py``), and ``edit`` reads and writes
through the same container operations as Pi's file tools.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import threading
from pathlib import Path
from typing import Any

from alphaapollo.tool_execution.tools.base import ToolSpec
from alphaapollo.tool_execution.tools.pi_file_tools import (
    MAX_RESULT_BYTES,
    PI_PACKAGE_NAME,
    PiFileTools,
    _node_environment,
)

RUNNER = Path(__file__).with_name("pi_shell_tools.mjs")
SUPERVISOR = Path(__file__).with_name("_shell_runner.py")
SHELL_TOOL_IDS = ("bash", "edit")
# Output a command may produce before it is stopped. Pi shows the model the
# last 50 KB; the rest only costs host memory and disk.
OUTPUT_LIMIT_BYTES = 4 * 1024 * 1024
MAX_COMMAND_BYTES = 32 * 1024
# A file a command writes cannot grow past this, on /tmp or in notes/ and scripts/;
# well below the bound the host watches notes/ and scripts/ against during a command
# (episode_workspace.AGENT_AREA_MAX_BYTES).
FILE_SIZE_LIMIT_BYTES = 16 * 1024 * 1024
TMP_SIZE = "64m"
# Node start-up, engine round trips and stopping a command, on top of its own limit.
CALL_OVERHEAD_S = 30
_MEMORY = re.compile(r"([1-9][0-9]{0,6})([kmg])\Z")


def memory_bytes(value: str) -> int:
    """``512m`` or ``2g`` as bytes; the spelling Podman's ``--memory`` accepts."""

    match = _MEMORY.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ValueError("memory must look like 512m or 2g")
    return int(match.group(1)) * 1024 ** ("kmg".index(match.group(2)) + 1)


@dataclasses.dataclass(frozen=True)
class ShellOptions:
    """Limits of the shell: all of them change what a command can do."""

    timeout_s: float = 120
    # The limit for a call that drove the robot; equal to timeout_s when unset.
    robot_timeout_s: float | None = None
    pids_limit: int = 128
    memory: str = "2g"
    cpus: float = 2

    def __post_init__(self) -> None:
        for name, value, low, high in (
            ("timeout_s", self.timeout_s, 0, 1800),
            ("cpus", self.cpus, 0, 64),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not low < value <= high
            ):
                raise ValueError(f"shell.{name} must be within ({low}, {high}]")
        robot = self.robot_timeout_s
        if robot is not None and (
            isinstance(robot, bool)
            or not isinstance(robot, (int, float))
            or not math.isfinite(robot)
            or not self.timeout_s <= robot <= 1800
        ):
            raise ValueError("shell.robot_timeout_s must be within [timeout_s, 1800]")
        if type(self.pids_limit) is not int or not 16 <= self.pids_limit <= 4096:
            raise ValueError("shell.pids_limit must be an integer within 16..4096")
        if not 64 * 1024 * 1024 <= memory_bytes(self.memory) <= 64 * 1024**3:
            raise ValueError("shell.memory must be within 64m..64g")

    @property
    def max_timeout_s(self) -> float:
        return self.timeout_s if self.robot_timeout_s is None else self.robot_timeout_s

    def identity(self) -> dict[str, Any]:
        return {
            "timeout_s": self.timeout_s,
            "robot_timeout_s": self.max_timeout_s,
            "pids_limit": self.pids_limit,
            "memory": self.memory,
            "cpus": self.cpus,
        }


def _source_sha256() -> str:
    digest = hashlib.sha256()
    for path in (RUNNER, SUPERVISOR):
        digest.update(path.read_bytes())
    return digest.hexdigest()


class PiShellTools:
    """Pi's ``bash`` and ``edit`` from the same Pi package as the file tools."""

    def __init__(self, pi: PiFileTools, options: ShellOptions | None = None) -> None:
        if not isinstance(pi, PiFileTools):
            raise TypeError("the shell requires Pi's file tools (file_tools: pi)")
        self.pi = pi
        self.options = ShellOptions() if options is None else options
        if not isinstance(self.options, ShellOptions):
            raise TypeError("options must be ShellOptions")

    @property
    def specs(self) -> tuple[ToolSpec, ...]:
        return _describe(self.pi.node, self.pi.package, self.pi.version)

    def identity(self) -> dict[str, Any]:
        """What changes the two tools: our adapter and the limits (Pi's version
        is already part of the file tools' identity)."""

        return {
            "adapter_sha256": _source_sha256(),
            "output_limit_bytes": OUTPUT_LIMIT_BYTES,
            "file_size_limit_bytes": FILE_SIZE_LIMIT_BYTES,
            "tmp_size": TMP_SIZE,
            **self.options.identity(),
        }

    def call(
        self,
        request: dict[str, Any],
        *,
        timeout_s: float,
        stop: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Run one tool call; raise on anything but a complete, well-formed result.

        Setting ``stop`` asks the adapter to stop a running command, the same way
        a timeout does; the call then returns its result as usual.
        """

        process = subprocess.Popen(
            [self.pi.node, str(RUNNER), "call", self.pi.package],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_node_environment(),
            start_new_session=True,
        )
        finished = threading.Event()

        def forward_stop() -> None:
            while not finished.is_set():
                if stop.wait(0.1):
                    if not finished.is_set():
                        try:
                            process.send_signal(signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    return

        if stop is not None:
            threading.Thread(target=forward_stop, name="pi-shell-stop", daemon=True).start()
        try:
            stdout, stderr = process.communicate(
                json.dumps(request, ensure_ascii=False).encode("utf-8"), timeout=timeout_s
            )
        except BaseException:
            finished.set()
            # Node and its engine clients; the container side is stopped by the caller.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            raise
        finished.set()
        if process.returncode != 0 or len(stdout) > MAX_RESULT_BYTES:
            raise RuntimeError("Pi shell tool failed: " + stderr.decode()[-500:].strip())
        result = json.loads(stdout)
        if (
            not isinstance(result, dict)
            or not isinstance(result.get("content"), list)
            or not isinstance(result.get("isError"), bool)
            or not isinstance(result.get("writes"), list)
            or not isinstance(result.get("kernel_facts"), list)
            or not isinstance(result.get("shell"), dict)
        ):
            raise RuntimeError("Pi shell tool returned an invalid result")
        return result


@functools.lru_cache(maxsize=8)
def _describe(node: str, package: str, version: str) -> tuple[ToolSpec, ...]:
    completed = subprocess.run(
        [node, str(RUNNER), "describe", package],
        capture_output=True,
        timeout=60,
        env=_node_environment(),
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError("cannot describe Pi shell tools: " + completed.stderr.decode()[-500:])
    tools = json.loads(completed.stdout)
    if [tool.get("name") for tool in tools] != list(SHELL_TOOL_IDS):
        raise RuntimeError("Pi shell tools changed their names")
    return tuple(
        ToolSpec(
            tool_id=tool["name"],
            description=tool["description"],
            parameters=tool["parameters"],
            source=f"{PI_PACKAGE_NAME} {version}",
        )
        for tool in tools
    )
