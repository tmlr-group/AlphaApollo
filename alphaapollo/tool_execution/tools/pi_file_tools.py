"""Pi Coding Agent's own file tools for the episode workspace (opt-in).

With ``driver.options.workspace.file_tools: pi`` the model gets Pi's ``read``,
``ls``, ``grep``, ``find`` and ``write``: Pi's descriptions, schemas, paging and
output. Each call is still one Environment step, like any workspace call
(receipts, call budget, records). The workspace executor runs Pi's tool code
with Node on the host (``pi_file_tools.mjs``); every file access inside it is
one fixed operation in the episode container (``_pi_operations.py``).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from alphaapollo.tool_execution.tools.base import ToolSpec

PI_PACKAGE_NAME = "@earendil-works/pi-coding-agent"
RUNNER = Path(__file__).with_name("pi_file_tools.mjs")
OPERATIONS = Path(__file__).with_name("_pi_operations.py")
PI_TOOL_IDS = ("read", "ls", "grep", "find", "write")
MAX_RESULT_BYTES = 8 * 1024 * 1024


def _source_sha256() -> str:
    digest = hashlib.sha256()
    for path in (RUNNER, OPERATIONS):
        digest.update(path.read_bytes())
    return digest.hexdigest()


class PiFileTools:
    """One installed Pi package and the Node executable that runs its tools."""

    def __init__(self, node: str, package: str) -> None:
        if not isinstance(node, str) or not Path(node).is_absolute():
            raise ValueError("Pi file tools require an absolute node path")
        if not isinstance(package, str) or not Path(package).is_absolute():
            raise ValueError("Pi file tools require an absolute Pi package directory")
        try:
            manifest = json.loads((Path(package) / "package.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"no Pi package at {package}") from exc
        if manifest.get("name") != PI_PACKAGE_NAME or not isinstance(manifest.get("version"), str):
            raise ValueError(f"{package} is not {PI_PACKAGE_NAME}")
        self.node = node
        self.package = package
        self.version = manifest["version"]

    @property
    def specs(self) -> tuple[ToolSpec, ...]:
        return _describe(self.node, self.package, self.version)

    def identity(self) -> dict[str, str]:
        """What changes the agent-facing tools: the Pi version and our adapter."""

        return {"pi_version": self.version, "adapter_sha256": _source_sha256()}

    def call(self, request: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        """Run one tool call; raise on anything but a complete, well-formed result."""

        completed = subprocess.run(
            [self.node, str(RUNNER), "call", self.package],
            input=json.dumps(request, ensure_ascii=False).encode("utf-8"),
            capture_output=True,
            timeout=timeout_s,
            env=_node_environment(),
            check=False,
        )
        if completed.returncode != 0 or len(completed.stdout) > MAX_RESULT_BYTES:
            raise RuntimeError("Pi file tool failed: " + completed.stderr.decode()[-500:].strip())
        result = json.loads(completed.stdout)
        if (
            not isinstance(result, dict)
            or not isinstance(result.get("content"), list)
            or not isinstance(result.get("isError"), bool)
            or not isinstance(result.get("writes"), list)
            or not isinstance(result.get("kernel_facts"), list)
        ):
            raise RuntimeError("Pi file tool returned an invalid result")
        return result


def _node_environment() -> dict[str, str]:
    return {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": os.path.expanduser("~")}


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
        raise RuntimeError("cannot describe Pi file tools: " + completed.stderr.decode()[-500:])
    tools = json.loads(completed.stdout)
    if [tool.get("name") for tool in tools] != list(PI_TOOL_IDS):
        raise RuntimeError("Pi file tools changed their names")
    return tuple(
        ToolSpec(
            tool_id=tool["name"],
            description=tool["description"],
            parameters=tool["parameters"],
            source=f"{PI_PACKAGE_NAME} {version}",
        )
        for tool in tools
    )
