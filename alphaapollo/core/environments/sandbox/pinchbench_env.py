"""PinchBench environment wrapper for the OpenClaw sandbox system.

PinchBenchEnv adapts PinchBench's run.sh-based execution to the unified BaseEnv
interface. Commands are executed inside a Docker container for full isolation.
Task evaluation (check_solved) still runs on the host via subprocess, since it
needs access to the cloned PinchBench repository.

Requires: Docker daemon running, `docker` Python package installed.
Optional: git clone https://github.com/pinchbench/skill (for check_solved)
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any, Optional

import docker
from docker.models.containers import Container

from alphaapollo.core.environments.sandbox.base_env import BaseEnv, EnvResult, FsDiff, StateSnapshot

logger = logging.getLogger(__name__)


def _check_pinchbench_dir(pinchbench_dir: Optional[str]) -> Optional[Path]:
    """Validate PinchBench directory; return Path or None."""
    if pinchbench_dir is None:
        return None
    p = Path(pinchbench_dir)
    if not p.exists():
        raise FileNotFoundError(
            f"PinchBench directory not found: {pinchbench_dir}\n"
            "Clone PinchBench with: git clone https://github.com/pinchbench/skill"
        )
    run_sh = p / "scripts" / "run.sh"
    if not run_sh.exists():
        raise FileNotFoundError(
            f"scripts/run.sh not found in PinchBench directory: {pinchbench_dir}\n"
            "Ensure you have cloned https://github.com/pinchbench/skill"
        )
    return p


class PinchBenchEnv(BaseEnv):
    """Docker-based PinchBench execution environment.

    Commands are executed inside a long-lived Docker container for full
    isolation (same pattern as CLISandboxEnv). The container is created on
    init and torn down on close().

    Task evaluation via check_solved() runs on the host (needs PinchBench repo).

    Args:
        task: A TaskInstance or object with a `task_id` attribute.
        pinchbench_dir: Path to cloned PinchBench repo (pinchbench/skill).
                        None is allowed for import/check-only usage.
        model: Model identifier for run.sh (e.g., "openrouter/anthropic/claude-sonnet-4").
        docker_image: Docker image for the execution container. Default: "python:3.11-slim".
    """

    def __init__(
        self,
        task: Any,
        pinchbench_dir: Optional[str] = None,
        model: Optional[str] = None,
        docker_image: str = "python:3.11-slim",
    ) -> None:
        self._task = task
        self._task_id: str = getattr(task, "task_id", str(task))
        self._pinchbench_dir: Optional[Path] = _check_pinchbench_dir(pinchbench_dir)
        self._model = model
        self._docker_image = docker_image
        self._cwd: str = "/"
        self._client: docker.DockerClient = docker.from_env()
        self._container: Optional[Container] = None
        self._start_container()
        logger.info("PinchBenchEnv initialized for task %s (image=%s)", self._task_id, docker_image)

    # ------------------------------------------------------------------
    # Container lifecycle
    # ------------------------------------------------------------------

    def _start_container(self) -> None:
        """Pull image (if needed) and start long-lived container."""
        container_name = f"pinchbench_{self._task_id}"

        # Remove any pre-existing container with the same name
        try:
            old = self._client.containers.get(container_name)
            old.remove(force=True)
            logger.debug("Removed pre-existing container %s", container_name)
        except docker.errors.NotFound:
            pass

        logger.info("Starting container %s from image %s", container_name, self._docker_image)
        self._container = self._client.containers.run(
            image=self._docker_image,
            command="/bin/bash",
            tty=True,
            stdin_open=True,
            detach=True,
            remove=False,
            name=container_name,
        )

    def close(self) -> None:
        """Stop and remove the Docker container."""
        if self._container is not None:
            try:
                self._container.stop(timeout=5)
                self._container.remove()
                logger.info("Container %s stopped and removed", self._container.name)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error closing container: %s", exc)
            finally:
                self._container = None

    def __enter__(self) -> "PinchBenchEnv":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # BaseEnv interface
    # ------------------------------------------------------------------

    def execute(self, cmd: str) -> EnvResult:
        """Execute a shell command inside the Docker container.

        Working directory persists across calls via explicit cwd tracking.
        FsDiff is always empty (PinchBench does not expose file system diffs).

        Args:
            cmd: Shell command to execute.

        Returns:
            EnvResult with stdout, stderr, exit_code, and empty fs_diff.
        """
        assert self._container is not None, "Container is not running"

        full_cmd = f"cd {self._cwd} && {cmd}"
        try:
            exec_result = self._container.exec_run(
                cmd=["bash", "-c", full_cmd],
                stdout=True,
                stderr=True,
                demux=True,
            )

            stdout_bytes, stderr_bytes = exec_result.output
            stdout = (stdout_bytes or b"").decode("utf-8", errors="replace")
            stderr = (stderr_bytes or b"").decode("utf-8", errors="replace")
            exit_code: int = exec_result.exit_code
        except Exception as exc:  # noqa: BLE001
            logger.error("PinchBenchEnv execute error: %s", exc)
            stdout = ""
            stderr = str(exc)
            exit_code = 1

        # Update tracked cwd if the command changed directory
        if exit_code == 0:
            self._update_cwd(cmd)

        return EnvResult(stdout=stdout, stderr=stderr, exit_code=exit_code, fs_diff=FsDiff())

    def reset(self) -> None:
        """Reset environment state (clears tracked cwd)."""
        self._cwd = "/"
        logger.debug("PinchBenchEnv reset for task %s", self._task_id)

    def get_state(self) -> StateSnapshot:
        """Return current working directory and its file listing.

        Returns:
            StateSnapshot with cwd and working_dir_contents.
        """
        assert self._container is not None, "Container is not running"

        try:
            # Query actual pwd
            exec_result = self._container.exec_run(
                cmd=["bash", "-c", f"cd {self._cwd} && pwd"],
                stdout=True,
                stderr=True,
                demux=True,
            )
            stdout_bytes, _ = exec_result.output
            if exec_result.exit_code == 0 and stdout_bytes:
                self._cwd = stdout_bytes.decode("utf-8", errors="replace").strip()

            # Get directory listing
            exec_result = self._container.exec_run(
                cmd=["bash", "-c", f"ls -la {self._cwd}"],
                stdout=True,
                stderr=True,
                demux=True,
            )
            stdout_bytes, _ = exec_result.output
            listing = (stdout_bytes or b"").decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            logger.error("PinchBenchEnv get_state error: %s", exc)
            listing = ""

        return StateSnapshot(cwd=self._cwd, working_dir_contents=listing)

    def check_solved(self) -> bool:
        """Run PinchBench evaluation for the current task and return pass/fail.

        Invokes scripts/run.sh --suite <task_id> and parses output for
        pass/fail indicators. Returns False if PinchBench dir not configured.

        Note: This runs on the HOST (not inside Docker) because it needs
        access to the cloned PinchBench repository.

        Returns:
            True if the task passed PinchBench evaluation; False otherwise.
        """
        if self._pinchbench_dir is None:
            logger.warning(
                "PinchBenchEnv.check_solved() requires pinchbench_dir — "
                "set pinchbench_dir to enable full evaluation."
            )
            return False

        run_sh = self._pinchbench_dir / "scripts" / "run.sh"
        cmd_parts = [str(run_sh), "--suite", self._task_id]
        if self._model:
            cmd_parts.extend(["--model", self._model])

        try:
            proc = subprocess.run(
                cmd_parts,
                capture_output=True,
                text=True,
                timeout=600,
                cwd=str(self._pinchbench_dir),
            )
            output = proc.stdout + proc.stderr
            logger.debug("PinchBench check_solved output: %s", output[:500])

            # Parse pass/fail from output
            output_lower = output.lower()
            if proc.returncode == 0 and any(
                kw in output_lower for kw in ("passed", "success", "score: 1", "\u2713")
            ):
                return True
            if any(kw in output_lower for kw in ("failed", "error", "score: 0", "\u2717")):
                return False

            # Fall back to exit code
            return proc.returncode == 0

        except subprocess.TimeoutExpired:
            logger.warning("PinchBench check_solved timed out for task %s", self._task_id)
            return False
        except Exception as exc:  # noqa: BLE001
            logger.error("PinchBench check_solved error: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_cwd(self, cmd: str) -> None:
        """If cmd starts with 'cd', query container for new cwd."""
        if self._container is None:
            return
        stripped = cmd.strip()
        if stripped.startswith("cd ") or stripped == "cd":
            full_cmd = f"cd {self._cwd} && {cmd} && pwd"
            exec_result = self._container.exec_run(
                cmd=["bash", "-c", full_cmd],
                stdout=True,
                stderr=True,
                demux=True,
            )
            stdout_bytes, _ = exec_result.output
            if exec_result.exit_code == 0 and stdout_bytes:
                new_cwd = stdout_bytes.decode("utf-8", errors="replace").strip().splitlines()[-1]
                if new_cwd:
                    self._cwd = new_cwd
