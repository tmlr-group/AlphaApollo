# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Cross-episode memory contract and benchmark task identity keying."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable


def _episode_task_key(task: Any, backend_metadata: Mapping[str, Any]) -> str:
    """Return the benchmark task identity shared by every rollout of a task.

    Mirrors the evaluator's ``task_uid`` (suite, task index, task name). Falls
    back to the prepared row id when a backend does not carry the fields, which
    scopes evidence to that row rather than silently widening it.
    """

    suite = backend_metadata.get("suite")
    task_index = backend_metadata.get("task_index")
    task_name = backend_metadata.get("task_name")
    if isinstance(suite, str) and suite and isinstance(task_index, int):
        name = task_name if isinstance(task_name, str) and task_name else "task"
        return f"{suite}:{task_index}:{name}"
    return str(task.task_id)


@runtime_checkable
class EpisodeMemory(Protocol):
    """Carry evidence between episodes of one task.

    Implemented in the Workflows layer, which owns the memory session; this
    layer only states what it needs and stays free of Workflow imports.
    ``recall`` returns the agent-facing context block for the episode about to
    run, empty when there is nothing to inject. ``task_key`` is the benchmark
    task the episodes are attempts at -- not the prepared row id, which
    changes with the initial state -- so a later rollout recalls an earlier
    one.

    Writing is two steps, because the runner is not the authority on whether an
    episode happened. ``stage`` offers a finished Agent trajectory and holds
    it; ``settle`` stores it only once the evaluator has accepted the Episode
    as valid and persisted it. An OpenPI outage, a backend protocol violation,
    or any other invalidation is infrastructure noise, not evidence about the
    task, and under ``cross_run`` a single stored one would steer every later
    run. Invalid episodes are also retried, so an unsettled stage is replaced
    rather than accumulated.

    No call may raise: a memory fault must not discard an evaluated episode.
    """

    def recall(self, *, task_key: str, instruction: str, episode_id: str) -> str: ...

    def stage(
        self,
        *,
        task_key: str,
        instruction: str,
        episode_id: str,
        result: object,
    ) -> None: ...

    def settle(self, *, episode_id: str, accepted: bool) -> None: ...
