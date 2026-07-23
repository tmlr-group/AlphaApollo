"""Base environment interface for the OpenClaw CLI sandbox system.

This module defines the unified interface contract that all environment
implementations must satisfy. CLISandboxEnv and TerminalBenchEnv both
implement BaseEnv, ensuring agents see no difference between environments.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FsDiff:
    """Filesystem changes produced by executing a command.

    Attributes:
        created: List of file paths that were created.
        deleted: List of file paths that were deleted.
        modified: Map from file path to {"before": str, "after": str} content diff.
    """

    created: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    modified: dict[str, dict[str, str]] = field(default_factory=dict)


@dataclass
class EnvResult:
    """Structured result of executing a bash command in an environment.

    This is the unified return type for BaseEnv.execute(). Both CLISandboxEnv
    and TerminalBenchEnv MUST return this exact structure, with fs_diff computed
    as applicable.
    """

    stdout: str
    stderr: str
    exit_code: int
    fs_diff: FsDiff = field(default_factory=FsDiff)


@dataclass
class StateSnapshot:
    """Snapshot of the current environment state.

    Used as the content for graph nodes in Phase 2. get_state() returns this.

    Attributes:
        cwd: Current working directory path inside the sandbox.
        working_dir_contents: Output of `ls -la {cwd}` or equivalent listing.
    """

    cwd: str
    working_dir_contents: str


@dataclass
class TaskInstance:
    """Minimal task description consumed by CLIAgent.

    This is the unified task representation used by both SWEBenchLoader and
    TerminalBenchLoader. Passed to the agent as a JSON structure.

    Attributes:
        task_id: Unique identifier (e.g., "astropy__astropy-1234" or "tb_task_001").
        task_description: Natural language task description shown to the agent.
        benchmark: Source benchmark — "swebench" or "terminalbench".
        metadata: Benchmark-specific fields (repo, base_commit for SWE-bench; etc.).
    """

    task_id: str
    task_description: str
    benchmark: str  # "swebench" | "terminalbench"
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseEnv(ABC):
    """Abstract base class for all OpenClaw sandbox environments.

    Both CLISandboxEnv (Docker-based) and TerminalBenchEnv (TerminalBench wrapper)
    implement this interface. Agents interact only with BaseEnv methods, making
    them agnostic to the underlying sandbox implementation.
    """

    @abstractmethod
    def execute(self, cmd: str) -> EnvResult:
        """Execute a bash command and return structured results.

        The environment is STATEFUL: working directory and shell state persist
        across multiple execute() calls within the same session.

        Args:
            cmd: Bash command string to execute.

        Returns:
            EnvResult with stdout, stderr, exit_code, and fs_diff.
        """
        ...

    @abstractmethod
    def reset(self) -> None:
        """Reset the environment to its initial state for the current task.

        For CLISandboxEnv: runs `git clean -fd && git checkout -- .` in the container.
        For TerminalBenchEnv: delegates to TerminalBench's session reset API.

        Does NOT restart the container or recreate the session.
        """
        ...

    @abstractmethod
    def get_state(self) -> StateSnapshot:
        """Capture a snapshot of the current environment state.

        Returns a StateSnapshot containing the current working directory and
        its file listing. This output is used as graph node content in Phase 2.

        Returns:
            StateSnapshot with cwd and working_dir_contents.
        """
        ...
