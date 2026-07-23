"""General-purpose Docker bash sandbox environment.

CLISandboxEnv spins up one long-lived Docker container per task instance
and executes arbitrary bash commands inside it. It is not tied to any
specific benchmark — any Docker image works. SWE-bench is the primary
reference use-case, but the same class can drive custom benchmarks,
CI tasks, or research experiments with any container image.

Commands are executed via container.exec_run() with explicit cwd tracking
to simulate a stateful shell session. FsDiff is computed via git.
"""
from __future__ import annotations

import logging
from typing import Any

import docker
from docker.models.containers import Container

from alphaapollo.common.execution.sandbox.base_env import BaseEnv, EnvResult, FsDiff, StateSnapshot

logger = logging.getLogger(__name__)


class CLISandboxEnv(BaseEnv):
    """General-purpose Docker bash sandbox for CLI benchmark tasks.

    One container is created at construction time and reused across all
    execute() calls within the task. The container is NOT automatically
    torn down — call close() explicitly or use as a context manager.

    Args:
        image_name: Any Docker image name (e.g., 'ubuntu:22.04', 'node:20-slim',
            'python:3.11-slim', or a custom benchmark image).
        instance_id: Unique string used to name the container (e.g., a task ID or
            any slug). Does not need to follow SWE-bench conventions.
        workdir: Initial working directory inside the container. Defaults to '/'.

    General-Purpose Usage
    ---------------------
    CLISandboxEnv is not limited to SWE-bench. Any Docker image and any task can
    be plugged in. Three common patterns:

    **1. Custom docker_image** — swap the image for any environment you need::

        env = CLISandboxEnv(image_name="ubuntu:22.04", instance_id="my-task-001")
        result = env.execute("apt-get install -y jq && echo 'ready'")

    **2. check_cmd evaluation** — pass a shell command string that exits 0 on success
    as a lightweight alternative to subclassing ``check_solved()``::

        # After running the agent, evaluate success with a one-liner:
        check_result = env.execute("[ -f /workspace/solution.txt ] && grep -q 'PASS' /workspace/solution.txt")
        solved = (check_result.exit_code == 0)

    **3. Minimal "MyBench" snippet** — wrapping CLISandboxEnv for a custom benchmark
    (no subclassing required)::

        from alphaapollo.common.execution.sandbox.cli_sandbox_env import CLISandboxEnv

        task_description = "Install numpy and print its version."
        docker_image = "python:3.11-slim"
        check_cmd = "python3 -c 'import numpy; print(numpy.__version__)'"

        with CLISandboxEnv(image_name=docker_image, instance_id="mybench-task-001") as env:
            env.execute("pip install numpy -q")
            check = env.execute(check_cmd)
            solved = (check.exit_code == 0)
            print("solved:", solved, "| output:", check.stdout.strip())

    Out-of-scope
    ------------
    GUI / desktop environments (OSWorld-style VM or QEMU images) are **not supported**.
    CLISandboxEnv is a bash-only sandbox: it communicates via exec_run() stdin/stdout
    and has no display, VNC, or accessibility tree support.
    """

    def __init__(
        self,
        image_name: str,
        instance_id: str,
        workdir: str = "/",
        network_mode: str | None = None,
    ) -> None:
        self._image_name = image_name
        self._instance_id = instance_id
        self._cwd: str = workdir
        self._shell: str = "/bin/bash"
        # #6: Docker network policy. ``network_mode="none"`` runs the container with
        # NO network (the enforcement the formal/Lean + executable sandboxes need —
        # threat T-02-21). ``None`` leaves Docker's default (bridge); the caller
        # (SandboxManager) sets "none" for trust-bearing kinds.
        self._network_mode = network_mode
        self._client: docker.DockerClient = docker.from_env()
        self._container: Container | None = None
        self._start_container()

    # ------------------------------------------------------------------
    # Container lifecycle
    # ------------------------------------------------------------------

    def _start_container(self) -> None:
        """Pull image (if needed) and start long-lived container."""
        container_name = f"openclaw_{self._instance_id}"

        # Remove any pre-existing container with the same name
        try:
            old = self._client.containers.get(container_name)
            old.remove(force=True)
            logger.debug("Removed pre-existing container %s", container_name)
        except docker.errors.NotFound:
            pass

        logger.info("Starting container %s from image %s", container_name, self._image_name)
        run_kwargs: dict[str, Any] = {
            "image": self._image_name,
            "command": "/bin/sh",
            "tty": True,
            "stdin_open": True,
            "detach": True,
            "remove": False,
            "name": container_name,
        }
        # #6: enforce the no-network policy at the Docker runtime (not just in docs).
        if self._network_mode is not None:
            run_kwargs["network_mode"] = self._network_mode
        self._container = self._client.containers.run(**run_kwargs)
        self._shell = self._detect_shell()

    def _detect_shell(self) -> str:
        """Prefer bash when available; fall back to POSIX sh for minimal images."""
        assert self._container is not None, "Container is not running"
        if not hasattr(self._container, "exec_run"):
            return self._shell
        for shell in ("/bin/bash", "bash", "/bin/sh", "sh"):
            result = self._container.exec_run(
                cmd=["/bin/sh", "-c", f"command -v {shell} >/dev/null 2>&1"],
                stdout=False,
                stderr=False,
            )
            if result.exit_code == 0:
                return shell
        return "/bin/sh"

    def close(self) -> None:
        """Stop and remove the container. Call when the task is finished."""
        if self._container is not None:
            try:
                self._container.stop(timeout=5)
                self._container.remove()
                logger.info("Container %s stopped and removed", self._container.name)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error closing container: %s", exc)
            finally:
                self._container = None

    def __enter__(self) -> CLISandboxEnv:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # BaseEnv interface
    # ------------------------------------------------------------------

    def execute(self, cmd: str) -> EnvResult:
        """Execute a bash command and return structured results.

        Working directory persists across calls via explicit cwd tracking.
        FsDiff is computed using git status/diff if the cwd is inside a git repo.

        Args:
            cmd: Bash command string to execute.

        Returns:
            EnvResult with stdout, stderr, exit_code, and fs_diff.
        """
        assert self._container is not None, "Container is not running"

        # Capture pre-execution git state for fs_diff
        pre_status = self._git_status()

        # Run the command with cwd prefix for stateful session
        full_cmd = f"cd {self._cwd} && {cmd}"
        exec_result = self._container.exec_run(
            cmd=[self._shell, "-c", full_cmd],
            stdout=True,
            stderr=True,
            demux=True,
        )

        stdout_bytes, stderr_bytes = exec_result.output
        stdout = (stdout_bytes or b"").decode("utf-8", errors="replace")
        stderr = (stderr_bytes or b"").decode("utf-8", errors="replace")
        exit_code: int = exec_result.exit_code

        # Update tracked cwd if the command changed directory successfully
        if exit_code == 0:
            self._update_cwd(cmd)

        # Compute fs_diff from git state change
        fs_diff = self._compute_fs_diff(pre_status)

        return EnvResult(stdout=stdout, stderr=stderr, exit_code=exit_code, fs_diff=fs_diff)

    def reset(self) -> None:
        """Reset the environment by discarding all uncommitted file changes.

        Runs `git reset --hard HEAD && git clean -fd` inside the repo root.
        Does NOT restart the container. Working directory is reset to '/'.
        """
        assert self._container is not None, "Container is not running"

        reset_cmd = "git reset --hard HEAD && git clean -fd"
        self._container.exec_run(
            cmd=[self._shell, "-c", reset_cmd],
            stdout=True,
            stderr=True,
        )
        self._cwd = "/"
        logger.debug("Environment reset for instance %s", self._instance_id)

    def get_state(self) -> StateSnapshot:
        """Return current working directory and its file listing.

        Returns:
            StateSnapshot with cwd and working_dir_contents (output of ls -la).
        """
        assert self._container is not None, "Container is not running"

        ls_cmd = f"ls -la {self._cwd}"
        exec_result = self._container.exec_run(
            cmd=[self._shell, "-c", ls_cmd],
            stdout=True,
            stderr=True,
            demux=True,
        )
        stdout_bytes, _ = exec_result.output
        listing = (stdout_bytes or b"").decode("utf-8", errors="replace")

        return StateSnapshot(cwd=self._cwd, working_dir_contents=listing)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_cwd(self, cmd: str) -> None:
        """If cmd starts with 'cd', query container for new cwd."""
        stripped = cmd.strip()
        if stripped.startswith("cd ") or stripped == "cd":
            # Ask container for actual pwd after the cd
            full_cmd = f"cd {self._cwd} && {cmd} && pwd"
            exec_result = self._container.exec_run(
                cmd=[self._shell, "-c", full_cmd],
                stdout=True,
                stderr=True,
                demux=True,
            )
            stdout_bytes, _ = exec_result.output
            if exec_result.exit_code == 0 and stdout_bytes:
                new_cwd = stdout_bytes.decode("utf-8", errors="replace").strip().splitlines()[-1]
                if new_cwd:
                    self._cwd = new_cwd

    def _git_status(self) -> str:
        """Run git status --porcelain in the container; return output or empty string."""
        if self._container is None:
            return ""
        exec_result = self._container.exec_run(
            cmd=[self._shell, "-c", "git status --porcelain 2>/dev/null || true"],
            stdout=True,
            stderr=False,
            demux=True,
        )
        stdout_bytes, _ = exec_result.output
        return (stdout_bytes or b"").decode("utf-8", errors="replace")

    def _compute_fs_diff(self, pre_status: str) -> FsDiff:
        """Compute FsDiff by comparing pre/post git status.

        Uses git status --porcelain output format:
          'M ' = modified, '??' = untracked (new), ' D' = deleted
        """
        post_status = self._git_status()

        def parse_status(status_output: str) -> dict[str, str]:
            result: dict[str, str] = {}
            for line in status_output.splitlines():
                if len(line) >= 3:
                    code = line[:2]
                    path = line[3:].strip()
                    result[path] = code
            return result

        pre = parse_status(pre_status)
        post = parse_status(post_status)

        created: list[str] = []
        deleted: list[str] = []
        modified: dict[str, dict[str, str]] = {}

        all_paths = set(pre.keys()) | set(post.keys())
        for path in all_paths:
            pre_code = pre.get(path, "")
            post_code = post.get(path, "")

            if post_code.startswith("??") and not pre_code.startswith("??"):
                created.append(path)
            elif " D" in post_code and " D" not in pre_code:
                deleted.append(path)
            elif post_code and post_code != pre_code and not post_code.startswith("??"):
                # Modified file — get content diff
                diff_cmd = f"git diff HEAD -- {path} 2>/dev/null || true"
                exec_result = self._container.exec_run(
                    cmd=[self._shell, "-c", diff_cmd],
                    stdout=True,
                    stderr=False,
                    demux=True,
                )
                diff_bytes, _ = exec_result.output
                diff_text = (diff_bytes or b"").decode("utf-8", errors="replace")
                modified[path] = {"before": "", "after": diff_text}

        return FsDiff(created=created, deleted=deleted, modified=modified)
