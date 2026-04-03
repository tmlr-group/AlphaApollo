"""TerminalBench environment wrapper for the OpenClaw sandbox system.

TerminalBenchEnv adapts TerminalBench's native harness to the unified BaseEnv
interface. TerminalBench manages its own Docker containers via docker-compose
and tmux — we do NOT use the Docker Python SDK here. Commands are sent via
TerminalBench's Terminal class and results are converted to EnvResult.

Requires: pip install terminal-bench
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from alphaapollo.research.sandbox.base_env import BaseEnv, EnvResult, FsDiff, StateSnapshot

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
    This class only interacts with the terminal interface layer.

    Args:
        task: A TerminalBench task object (loaded via terminal_bench.dataset.Dataset).
        session_name: Optional tmux session name override.
    """

    def __init__(self, task: Any, session_name: Optional[str] = None) -> None:
        tb = _import_terminal_bench()
        self._task = task
        self._tb = tb
        self._cwd: str = "/"
        self._terminal: Any = None
        self._session_name = session_name
        self._start_session()

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def _start_session(self) -> None:
        """Start TerminalBench session for the task."""
        try:
            from terminal_bench.terminal.terminal import Terminal  # type: ignore[import]
            task_dir = getattr(self._task, "task_dir", None) or getattr(self._task, "path", None)
            if task_dir is None:
                raise ValueError("TerminalBench task has no task_dir or path attribute")
            self._terminal = Terminal(task_dir=str(task_dir), session_name=self._session_name)
            self._terminal.start()
            logger.info("TerminalBench session started for task %s", getattr(self._task, "task_id", "unknown"))
        except ImportError:
            # Fallback: try alternative import path
            logger.warning("Could not import Terminal from expected path; TerminalBenchEnv may not function")
            self._terminal = None

    def close(self) -> None:
        """Stop the TerminalBench session."""
        if self._terminal is not None:
            try:
                self._terminal.stop()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error closing TerminalBench session: %s", exc)
            finally:
                self._terminal = None

    def __enter__(self) -> "TerminalBenchEnv":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # BaseEnv interface
    # ------------------------------------------------------------------

    def execute(self, cmd: str) -> EnvResult:
        """Execute a command in the TerminalBench tmux session.

        Sends the command to the active terminal session and captures output.
        Converts TerminalBench's result format to EnvResult.

        Args:
            cmd: Bash command string to execute.

        Returns:
            EnvResult with stdout, stderr, exit_code (always 0 for TB — no exit code API), and empty fs_diff.
        """
        if self._terminal is None:
            return EnvResult(stdout="", stderr="TerminalBench terminal not initialized", exit_code=1)

        try:
            # TerminalBench Terminal API: send_command returns output string
            output = self._terminal.send_command(cmd)
            if isinstance(output, str):
                stdout = output
                stderr = ""
                exit_code = 0
            elif isinstance(output, dict):
                stdout = output.get("stdout", "")
                stderr = output.get("stderr", "")
                exit_code = output.get("exit_code", 0)
            else:
                stdout = str(output) if output is not None else ""
                stderr = ""
                exit_code = 0
        except Exception as exc:  # noqa: BLE001
            logger.error("TerminalBench execute error: %s", exc)
            stdout = ""
            stderr = str(exc)
            exit_code = 1

        # Update cwd tracking if command was a cd
        if exit_code == 0 and cmd.strip().startswith("cd "):
            self._update_cwd(cmd)

        # TerminalBench does not provide git-based fs_diff
        fs_diff = FsDiff()

        return EnvResult(stdout=stdout, stderr=stderr, exit_code=exit_code, fs_diff=fs_diff)

    def reset(self) -> None:
        """Reset the TerminalBench session to its initial state.

        Delegates to TerminalBench's own session reset mechanism.
        Working directory is reset to '/'.
        """
        if self._terminal is None:
            return

        try:
            # TerminalBench may provide a reset() method
            if hasattr(self._terminal, "reset"):
                self._terminal.reset()
            else:
                # Fallback: restart the session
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
        if self._terminal is None:
            return StateSnapshot(cwd=self._cwd, working_dir_contents="")

        try:
            # Get current working directory
            pwd_result = self.execute("pwd")
            if pwd_result.exit_code == 0 and pwd_result.stdout.strip():
                self._cwd = pwd_result.stdout.strip().splitlines()[-1]

            # Get directory listing
            ls_result = self.execute(f"ls -la {self._cwd}")
            listing = ls_result.stdout if ls_result.exit_code == 0 else ""
        except Exception as exc:  # noqa: BLE001
            logger.error("TerminalBenchEnv get_state error: %s", exc)
            listing = ""

        return StateSnapshot(cwd=self._cwd, working_dir_contents=listing)

    def check_solved(self) -> bool:
        """Run TerminalBench's verification script and return whether task is solved.

        Returns:
            True if the task is resolved per TerminalBench's oracle; False otherwise.
        """
        if self._terminal is None:
            return False

        try:
            # TrialResults.is_resolved is the pass@1 oracle
            from terminal_bench.harness.models import TrialResults  # type: ignore[import]
            if hasattr(self._terminal, "run_test"):
                trial_result = self._terminal.run_test()
                return bool(trial_result.is_resolved)
        except Exception as exc:  # noqa: BLE001
            logger.warning("TerminalBench check_solved error: %s", exc)

        return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_cwd(self, cmd: str) -> None:
        """Update tracked cwd if command was a cd."""
        try:
            pwd_result = self.execute("pwd")
            if pwd_result.exit_code == 0 and pwd_result.stdout.strip():
                self._cwd = pwd_result.stdout.strip().splitlines()[-1]
        except Exception:  # noqa: BLE001
            pass
