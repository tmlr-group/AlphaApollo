"""Absent-safe rollout events and an in-memory sequential baseline observer."""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from alphaapollo.learning.on_policy.rollout.execution import FailureScope, RolloutAttempt
from alphaapollo.reasoning.runtime.observability import RuntimeStageEvent


@dataclass(frozen=True, slots=True)
class RolloutEvent:
    job_id: str
    attempt_id: str
    trajectory_id: str
    group_id: str
    sample_id: int
    stage: str
    requested_weights_version: str
    seconds: float | None = None
    observed_weights_version: str | None = None
    failure_scope: FailureScope | None = None
    failure_reason: str | None = None
    retry_count: int = 0
    in_flight: int | None = None
    queue_wait_seconds: float | None = None
    queue_size: int | None = None
    queue_high_watermark: int | None = None
    policy_version_age: int | None = None
    trainer_idle_ratio: float | None = None
    worker_idle_ratio: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "job_id",
            "attempt_id",
            "trajectory_id",
            "group_id",
            "stage",
            "requested_weights_version",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.observed_weights_version is not None and (
            not isinstance(self.observed_weights_version, str)
            or not self.observed_weights_version.strip()
        ):
            raise ValueError("observed_weights_version must be non-empty when provided")
        if (self.failure_scope is None) != (self.failure_reason is None):
            raise ValueError("failure_scope and failure_reason must be supplied together")
        if self.failure_reason is not None and (
            not isinstance(self.failure_reason, str) or not self.failure_reason.strip()
        ):
            raise ValueError("failure_reason must be non-empty when provided")
        if (
            isinstance(self.sample_id, bool)
            or not isinstance(self.sample_id, int)
            or self.sample_id < 0
        ):
            raise ValueError("sample_id must be a non-negative integer")
        if (
            isinstance(self.retry_count, bool)
            or not isinstance(self.retry_count, int)
            or self.retry_count < 0
        ):
            raise ValueError("retry_count must be a non-negative integer")
        for name in ("seconds", "queue_wait_seconds"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite non-negative number when provided")
        for name in ("in_flight", "queue_size", "queue_high_watermark", "policy_version_age"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer when provided")
        for name in ("trainer_idle_ratio", "worker_idle_ratio"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} must be in [0, 1] when provided")


RolloutObserver = Callable[[RolloutEvent], None]


def emit_event(
    observer: RolloutObserver | None,
    event: RolloutEvent,
    *,
    fail_closed: bool = False,
) -> None:
    """Notify an optional observer without changing rollout semantics by default."""

    if observer is None:
        return
    try:
        observer(event)
    except Exception:
        if fail_closed:
            raise


def event_for_attempt(attempt: RolloutAttempt, *, stage: str, **values: Any) -> RolloutEvent:
    job = attempt.job
    return RolloutEvent(
        job_id=job.job_id,
        attempt_id=attempt.attempt_id,
        trajectory_id=job.trajectory_id,
        group_id=job.group_id,
        sample_id=job.sample_id,
        requested_weights_version=job.requested_weights_version,
        retry_count=attempt.retry_count,
        stage=stage,
        **values,
    )


class RuntimeObserverAdapter:
    """Translate Reasoning stage events onto Learning rollout identities."""

    def __init__(self, observer: RolloutObserver | None, *, fail_closed: bool = False) -> None:
        self._observer = observer
        self._fail_closed = fail_closed

    def __call__(self, event: RuntimeStageEvent) -> None:
        for task in event.tasks:
            if None in (
                task.job_id,
                task.attempt_id,
                task.group_id,
                task.requested_weights_version,
            ):
                continue
            emit_event(
                self._observer,
                RolloutEvent(
                    job_id=task.job_id,
                    attempt_id=task.attempt_id,
                    trajectory_id=task.task_id,
                    group_id=task.group_id,
                    sample_id=task.sample_id,
                    stage=event.stage.value,
                    requested_weights_version=task.requested_weights_version,
                    seconds=event.seconds,
                ),
                fail_closed=self._fail_closed,
            )


class RolloutMetricsObserver:
    """Collect raw events and expose only metrics backed by observed values."""

    def __init__(self, *, max_events: int = 10_000) -> None:
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        self._events: deque[RolloutEvent] = deque(maxlen=max_events)
        self._metrics: dict[str, float] = {}
        self._dropped_events = 0

    def __call__(self, event: RolloutEvent) -> None:
        if len(self._events) == self._events.maxlen:
            self._dropped_events += 1
        self._events.append(event)
        for name, value, aggregation in _event_metrics(event):
            if aggregation == "sum":
                self._metrics[name] = self._metrics.get(name, 0.0) + value
            elif aggregation == "max":
                self._metrics[name] = max(self._metrics.get(name, value), value)
            else:
                self._metrics[name] = value

    @property
    def events(self) -> tuple[RolloutEvent, ...]:
        return tuple(self._events)

    def snapshot(self) -> Mapping[str, float]:
        metrics = dict(self._metrics)
        if self._dropped_events:
            metrics["rollout/observer_dropped_events"] = float(self._dropped_events)
        return MappingProxyType(metrics)


def _event_metrics(event: RolloutEvent) -> tuple[tuple[str, float, str], ...]:
    values: list[tuple[str, float, str]] = []
    if event.seconds is not None:
        values.append((f"rollout/stage_seconds/{event.stage}", event.seconds, "latest"))
    if event.queue_wait_seconds is not None:
        values.append(
            (f"rollout/queue_wait_seconds/{event.stage}", event.queue_wait_seconds, "latest")
        )
    if event.in_flight is not None:
        values.append(("rollout/in_flight", float(event.in_flight), "latest"))
    if event.queue_size is not None:
        values.append((f"rollout/queue_size/{event.stage}", float(event.queue_size), "latest"))
    if event.queue_high_watermark is not None:
        values.append(
            (
                f"rollout/queue_high_watermark/{event.stage}",
                float(event.queue_high_watermark),
                "max",
            )
        )
    if event.failure_scope is not None:
        values.append((f"rollout/failure_scope/{event.failure_scope.value}", 1.0, "sum"))
    if event.failure_reason is not None:
        values.append((f"rollout/failure_reason/{event.failure_reason}", 1.0, "sum"))
    values.append(("rollout/retry_count", float(event.retry_count), "latest"))
    for name in ("policy_version_age", "trainer_idle_ratio", "worker_idle_ratio"):
        value = getattr(event, name)
        if value is not None:
            values.append((f"rollout/{name}", float(value), "latest"))
    return tuple(values)


class JsonlRolloutObserver:
    """Persist raw baseline events without requiring a telemetry dependency."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def __call__(self, event: RolloutEvent) -> None:
        record = {
            name: getattr(event, name).value
            if isinstance(getattr(event, name), FailureScope)
            else getattr(event, name)
            for name in event.__dataclass_fields__
            if getattr(event, name) is not None
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def emit_stage_for_attempts(
    observer: RolloutObserver | None,
    attempts: Sequence[RolloutAttempt],
    *,
    stage: str,
    seconds: float,
    fail_closed: bool = False,
) -> None:
    for attempt in attempts:
        emit_event(
            observer,
            event_for_attempt(attempt, stage=stage, seconds=seconds),
            fail_closed=fail_closed,
        )


__all__ = [
    "RolloutEvent",
    "JsonlRolloutObserver",
    "RolloutMetricsObserver",
    "RolloutObserver",
    "RuntimeObserverAdapter",
    "emit_event",
    "emit_stage_for_attempts",
    "event_for_attempt",
]
