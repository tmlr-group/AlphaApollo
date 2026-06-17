"""TerminalBench task loader for the OpenClaw sandbox system.

Loads TerminalBench task instances and converts them to the unified
TaskInstance format.

Requires: pip install terminal-bench
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from alphaapollo.core.environments.sandbox.base_env import TaskInstance

logger = logging.getLogger(__name__)


class TerminalBenchLoader:
    """Loads TerminalBench task instances.

    Args:
        dataset_name: TerminalBench dataset name or local path.
        version: Dataset version string.
        task_ids: Optional list of specific task IDs to load (subset selection).
        exclude_task_ids: Optional list of task IDs to exclude (for held-out splits).
    """

    def __init__(
        self,
        dataset_name: str = "laude-institute/terminal-bench",
        version: str = "latest",
        task_ids: Optional[list[str]] = None,
        exclude_task_ids: Optional[list[str]] = None,
    ) -> None:
        self._dataset_name = dataset_name
        self._version = version
        self._task_ids = task_ids
        self._exclude_task_ids = set(exclude_task_ids) if exclude_task_ids else set()
        self._raw = None

    def _ensure_loaded(self) -> None:
        if self._raw is None:
            try:
                from terminal_bench.dataset.dataset import Dataset, DatasetConfig  # type: ignore[import]
            except ImportError as exc:
                raise ImportError(
                    "terminal-bench is required for TerminalBenchLoader. "
                    "Install with: pip install terminal-bench"
                ) from exc

            logger.info("Loading TerminalBench dataset %s", self._dataset_name)
            config_kwargs: dict[str, Any] = {}
            if self._task_ids is not None:
                config_kwargs["task_ids"] = self._task_ids
            if self._exclude_task_ids:
                config_kwargs["exclude_task_ids"] = list(self._exclude_task_ids)

            if config_kwargs:
                config = DatasetConfig(**config_kwargs)
                self._raw = Dataset(name=self._dataset_name, version=self._version, config=config)
            else:
                self._raw = Dataset(name=self._dataset_name, version=self._version)

    def load(self) -> list[TaskInstance]:
        """Load all task instances from TerminalBench.

        Returns:
            List of TaskInstance with task_id, task_description, benchmark='terminalbench',
            and metadata containing task_dir and raw task object.
        """
        self._ensure_loaded()
        instances = []
        for task in self._raw:
            task_id = getattr(task, "task_id", None) or getattr(task, "name", str(id(task)))

            # Skip excluded task IDs
            if task_id in self._exclude_task_ids:
                continue

            # Get instruction/description
            instruction = getattr(task, "instruction", None) or getattr(task, "description", "")

            task_dir = str(getattr(task, "task_dir", None) or getattr(task, "path", ""))

            instance = TaskInstance(
                task_id=task_id,
                task_description=instruction,
                benchmark="terminalbench",
                metadata={
                    "task_dir": task_dir,
                    "_raw_task": task,  # Keep reference for TerminalBenchEnv
                },
            )
            instances.append(instance)

        logger.info("Loaded %d TerminalBench instances", len(instances))
        return instances

    def get_task_ids(self) -> list[str]:
        """Return all task IDs without loading full instances."""
        self._ensure_loaded()
        return [
            getattr(t, "task_id", None) or getattr(t, "name", str(id(t)))
            for t in self._raw
        ]
