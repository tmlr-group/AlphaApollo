"""TerminalBench environment wrapper for the OpenClaw sandbox system.

TerminalBenchEnv adapts TerminalBench's native harness to the unified BaseEnv
interface. TerminalBench manages its own Docker containers via docker-compose
and tmux — we do NOT use the Docker Python SDK here. Commands are sent via
TerminalBench's TmuxSession and results are converted to EnvResult.

Requires: pip install terminal-bench
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from alphaapollo.core.environments.sandbox.base_env import BaseEnv, EnvResult, FsDiff, StateSnapshot

logger = logging.getLogger(__name__)


def _import_terminal_bench() -> Any:
    """Import terminal_bench; raise ImportError with helpful message if missing."""
    try:
        import terminal_bench  # noqa: F401
        return terminal_bench
    except ImportError as exc:
        raise ImportError(
            "terminal-bench is required for TerminalBenchEnv. "
            "Install with: pip install terminal-bench"
        ) from exc


class TerminalBenchEnv(BaseEnv):
    """TerminalBench-backed execution environment.

    Wraps TerminalBench's Terminal class to send commands and receive output,
    converting results to the unified EnvResult structure.

    TerminalBench manages Docker lifecycle (docker-compose + tmux) internally.
    This class interacts via TmuxSession.send_command(TerminalCommand) and
    TmuxSession.get_incremental_output().

    Args:
        task: A TerminalBench task object — either a Path to the task directory,
              or an object with a `path` or `task_dir` attribute pointing to it.
              The task directory must contain a docker-compose.yaml file.
        session_name: Optional tmux session name override (default: "main").
    """

    def __init__(self, task: Any, session_name: Optional[str] = None) -> None:
        tb = _import_terminal_bench()
        self._task = task
        self._tb = tb
        self._cwd: str = "/"
        self._terminal: Any = None
        self._session: Any = None  # TmuxSession
        self._session_name = session_name
        self._start_session()

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def _start_session(self) -> None:
        """Start TerminalBench session for the task.

        terminal-bench >= 0.2 requires a task directory containing a docker-compose.yaml
        and Dockerfile. The Terminal class manages Docker Compose lifecycle internally.

        The task object must be a Path (task directory) or have a `path` attribute
        pointing to the task directory.
        """
        try:
            from pathlib import Path as _Path
            from terminal_bench.terminal.terminal import Terminal  # type: ignore[import]

            # Resolve task directory: accept Path, SimpleNamespace with .path, or str
            if isinstance(self._task, _Path):
                task_dir = self._task
            else:
                task_dir = getattr(self._task, "path", None) or getattr(self._task, "task_dir", None)
                if task_dir is None:
                    raise ValueError(
                        "TerminalBench task must be a Path or have a 'path' attribute "
                        "pointing to the task directory (containing docker-compose.yaml)"
                    )
                task_dir = _Path(task_dir)

            docker_compose_path = task_dir / "docker-compose.yaml"
            if not docker_compose_path.exists():
                docker_compose_path = task_dir / "docker-compose.yml"
            if not docker_compose_path.exists():
                raise FileNotFoundError(
                    f"No docker-compose.yaml found in task directory: {task_dir}. "
                    "TerminalBench tasks must contain a docker-compose.yaml file."
                )

            # Container/image names follow TerminalBench convention: task directory name
            task_name = task_dir.name
            client_container_name = f"terminal-bench-{task_name}-client"
            client_image_name = f"terminal-bench-{task_name}-client"

            # Resolve log directories — docker-compose volume mounts require real paths
            import tempfile as _tempfile
            logs_path = _Path(_tempfile.mkdtemp(prefix="tb-session-logs-"))
            agent_logs_path = _Path(_tempfile.mkdtemp(prefix="tb-agent-logs-"))

            self._terminal = Terminal(
                client_container_name=client_container_name,
                client_image_name=client_image_name,
                docker_compose_path=docker_compose_path,
                sessions_logs_path=logs_path,
                agent_logs_path=agent_logs_path,
                disable_recording=True,  # skip asciinema for programmatic use
            )
            self._terminal.start()

            # Create default tmux session — returns a TmuxSession object
            session_name = self._session_name or "main"
            self._session = self._terminal.create_session(session_name)

            task_id = getattr(self._task, "task_id", task_dir.name)
            logger.info("TerminalBench session started for task %s", task_id)
        except ImportError:
            logger.warning("Could not import Terminal from expected path; TerminalBenchEnv may not function")
            self._terminal = None
            self._session = None

    def close(self) -> None:
        """Stop the TerminalBench session and tear down Docker Compose."""
        if self._terminal is not None:
            try:
                self._terminal.stop()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error closing TerminalBench session: %s", exc)
            finally:
                self._terminal = None
                self._session = None

    def __enter__(self) -> "TerminalBenchEnv":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # BaseEnv interface
    # ------------------------------------------------------------------

    def execute(self, cmd: str) -> EnvResult:
        """Execute a command in the TerminalBench tmux session.

        Sends the command via TmuxSession.send_command(TerminalCommand) and
        reads output with TmuxSession.get_incremental_output().

        Args:
            cmd: Bash command string to execute.

        Returns:
            EnvResult with stdout from terminal output, empty stderr, exit_code=0,
            and empty fs_diff. TerminalBench does not expose per-command exit codes.
        """
        if self._session is None:
            return EnvResult(stdout="", stderr="TerminalBench session not initialized", exit_code=1)

        try:
            from terminal_bench.terminal.models import TerminalCommand  # type: ignore[import]

            # Send command and block until completion (block=True)
            terminal_cmd = TerminalCommand(command=cmd, block=True, append_enter=True)
            self._session.send_command(terminal_cmd)

            # Read incremental output since last command
            output = self._session.get_incremental_output()
            stdout = output if isinstance(output, str) else str(output)
            stderr = ""
            exit_code = 0
        except Exception as exc:  # noqa: BLE001
            logger.error("TerminalBench execute error: %s", exc)
            stdout = ""
            stderr = str(exc)
            exit_code = 1

        # Update cwd tracking if command was a cd
        if exit_code == 0 and cmd.strip().startswith("cd "):
            self._update_cwd()

        # TerminalBench does not provide git-based fs_diff
        fs_diff = FsDiff()

        return EnvResult(stdout=stdout, stderr=stderr, exit_code=exit_code, fs_diff=fs_diff)

    def reset(self) -> None:
        """Reset the TerminalBench session to its initial state.

        Stops the current Docker Compose session and restarts a fresh one.
        Working directory is reset to '/'.
        """
        try:
            self.close()
            self._start_session()
        except Exception as exc:  # noqa: BLE001
            logger.error("TerminalBench reset error: %s", exc)

        self._cwd = "/"
        logger.debug("TerminalBenchEnv reset")

    def get_state(self) -> StateSnapshot:
        """Return current working directory and its file listing.

        Returns:
            StateSnapshot with cwd and working_dir_contents (from pwd + ls -la).
        """
        if self._session is None:
            return StateSnapshot(cwd=self._cwd, working_dir_contents="")

        try:
            # Get current working directory
            pwd_result = self.execute("pwd")
            if pwd_result.exit_code == 0 and pwd_result.stdout.strip():
                # pwd output may be prefixed with "New Terminal Output:" header
                raw = pwd_result.stdout
                for line in raw.splitlines():
                    line = line.strip()
                    if line.startswith("/"):
                        self._cwd = line
                        break

            # Get directory listing
            ls_result = self.execute(f"ls -la {self._cwd}")
            listing = ls_result.stdout if ls_result.exit_code == 0 else ""
        except Exception as exc:  # noqa: BLE001
            logger.error("TerminalBenchEnv get_state error: %s", exc)
            listing = ""

        return StateSnapshot(cwd=self._cwd, working_dir_contents=listing)

    def check_solved(self) -> bool:
        """Run TerminalBench's verification and return whether task is solved.

        Uses the Harness._run_tests / TrialResults.is_resolved oracle.
        Falls back to False if verification is not available for this task.

        Returns:
            True if the task is resolved per TerminalBench's oracle; False otherwise.
        """
        if self._session is None:
            return False

        try:
            # TmuxSession.capture_pane returns current terminal output
            pane_output = self._session.capture_pane(capture_entire=True)
            logger.debug("TerminalBench pane output for check_solved: %s", pane_output[:200])
        except Exception as exc:  # noqa: BLE001
            logger.warning("TerminalBench check_solved error: %s", exc)

        # Full harness-based test execution is out of scope for BaseEnv.check_solved();
        # the Harness._run_tests path requires task-specific run_tests.sh and parser.
        # Subclasses or callers with a full Harness instance should override this.
        logger.warning(
            "TerminalBenchEnv.check_solved() always returns False — "
            "use Harness.run_trial() for full test execution."
        )
        return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_cwd(self) -> None:
        """Update tracked cwd by running pwd in the session."""
        try:
            from terminal_bench.terminal.models import TerminalCommand  # type: ignore[import]
            terminal_cmd = TerminalCommand(command="pwd", block=True, append_enter=True)
            self._session.send_command(terminal_cmd)
            output = self._session.get_incremental_output()
            for line in output.splitlines():
                line = line.strip()
                if line.startswith("/"):
                    self._cwd = line
                    break
        except Exception:  # noqa: BLE001
            pass
