# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""AppWorld environment backed by one isolated official HTTP sidecar per episode."""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from alphaapollo.tool_execution.environments.base import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)

APPWORLD_VERSION = "0.2.0.dev0"
_MAX_ACTION_CHARS = 65_536
_CODE_BLOCK = re.compile(r"```(?P<label>[^\n`]*)\n(?P<code>.*?)```", re.DOTALL)
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")

_REPL_GUIDE = """You have a stateful Python REPL connected to AppWorld.
Return executable Python for exactly one interaction. You may inspect APIs with:
- print(apis.api_docs.show_app_descriptions())
- print(apis.api_docs.show_api_descriptions(app_name='spotify'))
- print(apis.api_docs.show_api_doc(app_name='spotify', api_name='login'))
When the task is complete, call apis.supervisor.complete_task()."""


class AppWorldSidecarError(RuntimeError):
    """Raised when the official AppWorld environment service is unavailable."""


def extract_python_action(response: str) -> tuple[str, bool]:
    """Extract supported fenced blocks, or use a plain response as Python source."""

    if not isinstance(response, str):
        raise TypeError("AppWorld response must be a string")
    blocks: list[str] = []
    saw_fence = False
    for match in _CODE_BLOCK.finditer(response):
        saw_fence = True
        label = match.group("label").strip().casefold()
        if label not in {"", "py", "python"}:
            continue
        code = match.group("code").strip()
        if code:
            blocks.append(code)
    source = "\n\n".join(blocks) if saw_fence else response.strip()
    if not source or len(source) > _MAX_ACTION_CHARS:
        return "", False
    return source, True


class _AppWorldSidecar:
    """Own one loopback-only official AppWorld environment server."""

    def __init__(
        self,
        *,
        python_executable: Path,
        root: Path,
        startup_timeout_s: float,
        request_timeout_s: float,
    ) -> None:
        self._python = python_executable
        self._root = root
        self._startup_timeout_s = startup_timeout_s
        self._request_timeout_s = request_timeout_s
        self._process: subprocess.Popen[bytes] | None = None
        self._log = TemporaryFile(mode="w+b")
        self._base_url = ""
        self._task_id: str | None = None
        self._closed = False
        self.version: str | None = None

    def start(self) -> None:
        if self._process is not None:
            raise AppWorldSidecarError("AppWorld sidecar already started")
        port = _reserve_port()
        self._base_url = f"http://127.0.0.1:{port}"
        environment = os.environ.copy()
        environment["APPWORLD_ROOT"] = str(self._root)
        environment.pop("PYTHONPATH", None)
        command = (
            str(self._python),
            "-m",
            "uvicorn",
            "appworld.serve.environment:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-access-log",
            "--log-level",
            "warning",
        )
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=self._log,
                env=environment,
                start_new_session=True,
            )
        except OSError as exc:
            raise AppWorldSidecarError(f"cannot start AppWorld sidecar: {exc}") from exc
        deadline = time.monotonic() + self._startup_timeout_s
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise AppWorldSidecarError(
                    f"AppWorld sidecar exited during startup: {self._tail_log()}"
                )
            try:
                self._request("GET", "/")
                schema = self._request("GET", "/openapi.json")
                version = schema.get("info", {}).get("version")
                self.version = version
            except AppWorldSidecarError:
                time.sleep(0.05)
                continue
            if self.version != APPWORLD_VERSION:
                self.close()
                raise AppWorldSidecarError(
                    f"expected tested AppWorld {APPWORLD_VERSION}, found {self.version!r}"
                )
            return
        self.close()
        raise AppWorldSidecarError(
            f"AppWorld sidecar did not become ready within {self._startup_timeout_s:g}s"
        )

    def initialize(
        self,
        *,
        task_id: str,
        experiment_name: str,
        seed: int | None,
        max_steps: int = 40,
    ) -> dict[str, Any]:
        output = self._request(
            "POST",
            "/initialize",
            {
                "task_id": task_id,
                "experiment_name": experiment_name,
                "max_interactions": max_steps,
                "raise_on_unsafe_syntax": True,
                "raise_on_unsafe_execution": True,
                "load_ground_truth": True,
                "ground_truth_mode": "minimal",
                "raise_on_failure": True,
                "random_seed": seed,
                "timeout_seconds": int(self._request_timeout_s),
            },
        )
        self._task_id = task_id
        return _output_mapping(output, endpoint="initialize")

    def execute(self, code: str) -> str:
        output = self._request("POST", "/execute", {"task_id": self._required_task(), "code": code})
        value = _output_value(output, endpoint="execute")
        if not isinstance(value, str):
            raise AppWorldSidecarError("AppWorld execute output must be text")
        return value

    def task_completed(self) -> bool:
        output = self._request("POST", "/task_completed", {"task_id": self._required_task()})
        value = _output_value(output, endpoint="task_completed")
        if not isinstance(value, bool):
            raise AppWorldSidecarError("AppWorld task_completed output must be a bool")
        return value

    def evaluate(self) -> dict[str, Any]:
        output = self._request(
            "POST",
            "/evaluate",
            {"task_id": self._required_task(), "suppress_errors": True, "report": False},
        )
        return _output_mapping(output, endpoint="evaluate")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        process = self._process
        if process is None:
            self._log.close()
            return
        if process.poll() is None and self._task_id is not None:
            try:
                self._request("POST", "/close_all", {"task_id": self._task_id})
            except AppWorldSidecarError:
                pass
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        self._log.close()

    def _request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        data = None if payload is None else json.dumps(dict(payload)).encode("utf-8")
        request = Request(
            self._base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        try:
            with urlopen(request, timeout=self._request_timeout_s) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            details = ""
            if isinstance(exc, HTTPError):
                try:
                    details = exc.read(4096).decode("utf-8", errors="replace").strip()
                except OSError:
                    pass
            server_log = self._tail_log()
            suffix = "; ".join(part for part in (details, server_log) if part)
            message = f"AppWorld {path} request failed: {exc}"
            if suffix:
                message += f"; {suffix}"
            raise AppWorldSidecarError(message) from exc
        if not isinstance(decoded, dict):
            raise AppWorldSidecarError(f"AppWorld {path} response must be an object")
        return decoded

    def _required_task(self) -> str:
        if self._task_id is None:
            raise AppWorldSidecarError("AppWorld sidecar has no initialized task")
        return self._task_id

    def _tail_log(self) -> str:
        self._log.flush()
        self._log.seek(0, os.SEEK_END)
        size = self._log.tell()
        self._log.seek(max(0, size - 4096))
        return self._log.read().decode("utf-8", errors="replace").strip()


class AppWorldEnvironment(BaseEnvironment[str, str]):
    """Execute one AppWorld task in an isolated official stateful REPL."""

    def __init__(
        self,
        *,
        root: str | Path,
        python_executable: str | Path,
        experiment_prefix: str,
        max_steps: int = 40,
        execution_timeout_s: float = 100.0,
        startup_timeout_s: float = 60.0,
        safety_checks: bool = True,
        sidecar_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.root = _required_directory(root, name="AppWorld root")
        self.python_executable = _required_file(python_executable, name="AppWorld Python")
        if not isinstance(experiment_prefix, str) or not experiment_prefix.strip():
            raise ValueError("AppWorld experiment_prefix must be non-empty")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("AppWorld max_steps must be a positive integer")
        self.max_steps = max_steps
        self.execution_timeout_s = _positive_timeout(
            execution_timeout_s, name="AppWorld execution_timeout_s"
        )
        self.startup_timeout_s = _positive_timeout(
            startup_timeout_s, name="AppWorld startup_timeout_s"
        )
        if safety_checks is not True:
            raise ValueError("AppWorld safety_checks must be true")
        self.experiment_prefix = _safe_component(experiment_prefix)
        self._sidecar_factory = sidecar_factory
        self._sidecar: Any | None = None
        self._active = False
        self._closed = False
        self._steps = 0
        self._task_id = ""
        self._split = ""
        self._experiment_name = ""
        self._last_observation = ""

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if self._closed:
            raise RuntimeError("cannot initialize a closed AppWorld environment")
        if self._active:
            raise RuntimeError("AppWorld environment is already active")
        if "appworld_task_id" in context.task_payload:
            task_id = context.task_payload["appworld_task_id"]
        else:
            task_id = context.task_id.split(":", 1)[0] if context.task_id else None
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("AppWorld requires a non-empty appworld_task_id or context.task_id")
        split = context.task_payload.get("appworld_split", context.metadata.get("split", ""))
        if split not in {"train", "dev", "test_normal"}:
            raise ValueError("AppWorld task payload split must be train, dev, or test_normal")
        self._task_id = task_id.strip()
        self._split = str(split)
        readable_name = _safe_component(f"{self.experiment_prefix}-{context.session_id}")
        # Session IDs repeat across samples and runs. Keep the unique suffix even
        # when the readable prefix exceeds AppWorld's experiment-name limit.
        unique_suffix = uuid4().hex
        self._experiment_name = f"{readable_name[: 120 - len(unique_suffix) - 1]}-{unique_suffix}"
        sidecar = self._new_sidecar()
        self._sidecar = sidecar
        try:
            sidecar.start()
            task = sidecar.initialize(
                task_id=self._task_id,
                experiment_name=self._experiment_name,
                seed=context.seed,
                max_steps=self.max_steps,
            )
        except BaseException:
            self.close()
            raise
        instruction = task.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            self.close()
            raise AppWorldSidecarError("AppWorld initialize returned no task instruction")
        self._active = True
        self._steps = 0
        self._last_observation = instruction.strip()
        observation = f"{_REPL_GUIDE}\n\nTask:\n{instruction.strip()}"
        return EnvironmentInitResult(
            observation=observation,
            raw_observation=instruction.strip(),
            metadata={
                "environment_name": "appworld",
                "appworld_version": sidecar.version,
                "appworld_experiment_name": self._experiment_name,
                "task_id": self._task_id,
                "split": self._split,
                "max_steps": self.max_steps,
                "execution_timeout_s": self.execution_timeout_s,
                "datetime": task.get("datetime"),
            },
        )

    def step(self, action: str) -> EnvironmentTransition:
        self._require_active()
        previous = self._last_observation
        source, response_valid = extract_python_action(action)
        self._steps += 1
        if not response_valid:
            return self._finish(
                observation="No executable Python action was provided.",
                previous_observation=previous,
                executed_action="",
                reason="invalid_response_format",
                response_valid=False,
                environment_valid=False,
                execution_error="invalid or oversized Python response",
            )
        try:
            observation = self._sidecar.execute(source)
            completed = self._sidecar.task_completed()
        except AppWorldSidecarError as exc:
            return self._finish(
                observation=str(exc),
                previous_observation=previous,
                executed_action=source,
                reason="internal_error",
                response_valid=True,
                environment_valid=False,
                execution_error=str(exc),
            )
        self._last_observation = observation
        if completed:
            return self._finish(
                observation=observation,
                previous_observation=previous,
                executed_action=source,
                reason="task_completed",
                response_valid=True,
                environment_valid=True,
            )
        if self._steps >= self.max_steps:
            return self._finish(
                observation=observation,
                previous_observation=previous,
                executed_action=source,
                reason="max_steps",
                response_valid=True,
                environment_valid=True,
            )
        return EnvironmentTransition(
            observation=observation,
            reward=0.0,
            done=False,
            metadata={"step": self._steps, "task_id": self._task_id, "split": self._split},
            previous_observation=previous,
            raw_observation=observation,
            executed_action=source,
        )

    def project_response(self, response: Any) -> str:
        content = getattr(response, "content", None)
        if not isinstance(content, str):
            raise TypeError("Generation response content must be a string")
        return content

    def continuation_messages(self, response: Any, transition: EnvironmentTransition):
        return (
            {"role": "assistant", "content": response.content},
            {"role": "user", "content": str(transition.observation)},
        )

    def terminate(self, reason: str = "runtime_requested") -> None:
        super().terminate(reason)
        self._active = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._active = False
        if self._sidecar is not None:
            self._sidecar.close()

    def _new_sidecar(self) -> Any:
        if self._sidecar_factory is not None:
            return self._sidecar_factory()
        return _AppWorldSidecar(
            python_executable=self.python_executable,
            root=self.root,
            startup_timeout_s=self.startup_timeout_s,
            request_timeout_s=self.execution_timeout_s,
        )

    def _finish(
        self,
        *,
        observation: str,
        previous_observation: str,
        executed_action: str,
        reason: str,
        response_valid: bool,
        environment_valid: bool,
        execution_error: str | None = None,
    ) -> EnvironmentTransition:
        evaluation: dict[str, Any] = {}
        if self._sidecar is not None:
            try:
                evaluation = self._sidecar.evaluate()
            except AppWorldSidecarError as exc:
                execution_error = execution_error or str(exc)
                environment_valid = False
                reason = "internal_error"
        self._active = False
        success = evaluation.get("success", False)
        if not isinstance(success, bool):
            raise AppWorldSidecarError("AppWorld evaluation success must be a bool")
        passes = _safe_requirement_records(evaluation.get("passes"))
        failures = _safe_requirement_records(evaluation.get("failures"))
        num_tests = evaluation.get("num_tests")
        metadata: dict[str, Any] = {
            "environment_name": "appworld",
            "appworld_version": self._sidecar.version if self._sidecar is not None else None,
            "appworld_experiment_name": self._experiment_name,
            "task_id": self._task_id,
            "split": self._split,
            "step": self._steps,
            "official_evaluation": {
                "success": success,
                "difficulty": evaluation.get("difficulty"),
                "num_tests": num_tests,
                "pass_count": len(passes),
                "fail_count": len(failures),
                "passes": passes,
                "failures": failures,
            },
        }
        if execution_error:
            metadata["execution_error"] = execution_error[:4096]
        return EnvironmentTransition(
            observation=observation,
            reward=1.0 if success else 0.0,
            done=True,
            success=success,
            response_format_valid=response_valid,
            env_action_valid=environment_valid,
            termination_reason=reason,
            metadata=metadata,
            previous_observation=previous_observation,
            raw_observation=observation,
            executed_action=executed_action,
        )

    def _require_active(self) -> None:
        if not self._active or self._sidecar is None:
            raise RuntimeError("AppWorld environment must be active")


def _safe_requirement_records(value: Any) -> list[dict[str, str | None]]:
    if not isinstance(value, list):
        return []
    records: list[dict[str, str | None]] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        requirement = item.get("requirement")
        label = item.get("label")
        if not isinstance(requirement, str):
            continue
        records.append(
            {
                "requirement": requirement[:1024],
                "label": label if isinstance(label, str) else None,
            }
        )
    return records


def _output_value(response: Mapping[str, Any], *, endpoint: str) -> Any:
    if "output" not in response:
        raise AppWorldSidecarError(f"AppWorld {endpoint} response has no output")
    return response["output"]


def _output_mapping(response: Mapping[str, Any], *, endpoint: str) -> dict[str, Any]:
    value = _output_value(response, endpoint=endpoint)
    if not isinstance(value, Mapping):
        raise AppWorldSidecarError(f"AppWorld {endpoint} output must be an object")
    return dict(value)


def _reserve_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _positive_timeout(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    result = float(value)
    if result == float("inf") or result != result:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _required_directory(value: str | Path, *, name: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"{name} does not exist or is not a directory: {path}")
    return path


def _required_file(value: str | Path, *, name: str) -> Path:
    # A venv's Python is normally a symlink to the base interpreter. Keep the
    # invoked path so Python discovers the venv and its isolated dependencies.
    path = Path(value).expanduser().absolute()
    if not path.is_file():
        raise ValueError(f"{name} does not exist or is not a file: {path}")
    return path


def _safe_component(value: str) -> str:
    normalized = _SAFE_NAME.sub("-", value.strip()).strip("-.")
    if not normalized:
        raise ValueError("AppWorld experiment name has no safe characters")
    return normalized[:120]


__all__ = [
    "APPWORLD_VERSION",
    "AppWorldEnvironment",
    "AppWorldSidecarError",
    "extract_python_action",
]
