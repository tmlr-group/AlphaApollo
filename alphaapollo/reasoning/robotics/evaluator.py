# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Run an ordered robot evaluation schedule without owning persistence.

The evaluator owns the semantics that make a sequence of Episodes one
evaluation run: cache decisions, backend activation, invalid-Episode retries,
run-wide fatal quarantine, and task-environment reset continuity.  Callers own
the storage and resource implementations through the injected callbacks.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from typing import Generic, TypeVar, cast

from alphaapollo.common.execution.robotics.protocol import RobotBackend
from alphaapollo.common.execution.robotics.schemas import EpisodeResetContext, RobotResetResult
from alphaapollo.reasoning.robotics.controller import (
    EpisodeResult,
    EpisodeSpec,
    EpisodeValidity,
    InteractiveRoboticsEvaluationMethod,
    RoboticsEvaluationMethod,
    run_robot_episode,
)

StoredEpisode = TypeVar("StoredEpisode")

_monotonic = time.monotonic


logger = logging.getLogger(__name__)


class FatalRoboticsEvaluationError(RuntimeError):
    """A run-scoped resource was quarantined after its result was persisted."""

    def __init__(self, *, episode_index: int, episode_id: str) -> None:
        self.episode_index = episode_index
        self.episode_id = episode_id
        super().__init__(
            "A robotics resource failed; the run-scoped resource was quarantined and "
            "no Episode retry or later reset was attempted"
        )


class RunScopedVLAAdapter:
    """Quarantine one run-scoped VLA policy after uncertain inference failure."""

    def __init__(self, adapter: object, *, close_policy: Callable[[], None]) -> None:
        if not callable(getattr(adapter, "infer", None)):
            raise TypeError("adapter must expose infer(observation=..., prompt=...)")
        if not callable(close_policy):
            raise TypeError("close_policy must be callable")
        self._adapter = adapter
        self._close_policy = close_policy
        self._fatal_error: BaseException | None = None
        self._fatal_lock = threading.Lock()
        self._close_started = False

    @property
    def fatal_error(self) -> BaseException | None:
        return self._fatal_error

    @property
    def allows_partial_chunks(self) -> bool:
        return getattr(self._adapter, "allows_partial_chunks", False) is True

    @property
    def action_layout(self):
        """Preserve the wrapped adapter's optional contract through run ownership."""
        return getattr(self._adapter, "action_layout", None)

    def infer(self, *, observation: object, prompt: str) -> object:
        if self._fatal_error is not None:
            raise RuntimeError("the run-scoped VLA policy is permanently unavailable") from (
                self._fatal_error
            )
        try:
            return self._adapter.infer(  # type: ignore[attr-defined,no-any-return]
                observation=observation,
                prompt=prompt,
            )
        except Exception as exc:
            from alphaapollo.common.execution.tools.robotics.vla import PolicyPredictionError

            if not isinstance(exc, PolicyPredictionError):
                self.quarantine(exc)
            raise

    def quarantine(self, error: BaseException) -> None:
        """Latch the first fatal error and begin non-blocking transport cleanup."""

        if not isinstance(error, BaseException):
            raise TypeError("fatal error must derive from BaseException")
        with self._fatal_lock:
            if self._fatal_error is None:
                self._fatal_error = error
            if self._close_started:
                return
            self._close_started = True

        def close_policy() -> None:
            try:
                self._close_policy()
            except BaseException:
                pass

        threading.Thread(
            target=close_policy,
            daemon=True,
            name="robotics-vla-fatal-close",
        ).start()


def _seed_numpy(seed: int) -> None:
    """Apply the profile seed when NumPy is available."""

    try:
        import numpy as np
    except ImportError:  # pragma: no cover - NumPy is present in development installs
        return
    np.random.seed(seed)


class RoboticsEvaluator(Generic[StoredEpisode]):
    """Evaluate one already-planned sequence of robot Episodes in order.

    ``load_cached`` and ``persist`` are the only storage boundary.  A cached
    value must be represented by a non-``None`` object because ``None`` means a
    cache miss.  ``persist`` is called exactly once for every fresh Episode,
    including an invalid Episode and the Episode that latched a fatal error.
    Its elapsed-time callback starts before controller execution and is sampled
    by the storage adapter after Episode evidence is durable, preserving the
    established ``wall_seconds`` boundary without giving Workflows the clock.
    """

    def __init__(
        self,
        *,
        method: RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod,
        activate_backend: Callable[[], RobotBackend],
        load_cached: Callable[[int, EpisodeSpec], StoredEpisode | None],
        persist: Callable[
            [int, EpisodeSpec, EpisodeResult, Callable[[], float]],
            StoredEpisode,
        ],
        fatal_error: Callable[[], BaseException | None],
        invalid_episode_retries: int,
        numpy_seed: int | None = None,
        finish_episode: Callable[[EpisodeResult], EpisodeResult] | None = None,
    ) -> None:
        for name, callback in (
            ("activate_backend", activate_backend),
            ("load_cached", load_cached),
            ("persist", persist),
            ("fatal_error", fatal_error),
        ):
            if not callable(callback):
                raise TypeError(f"{name} must be callable")
        if isinstance(invalid_episode_retries, bool) or not isinstance(
            invalid_episode_retries, int
        ):
            raise TypeError("invalid_episode_retries must be an int")
        if invalid_episode_retries < 0:
            raise ValueError("invalid_episode_retries must be non-negative")
        if numpy_seed is not None and (
            isinstance(numpy_seed, bool) or not isinstance(numpy_seed, int)
        ):
            raise TypeError("numpy_seed must be an int or None")
        if numpy_seed is not None and numpy_seed < 0:
            raise ValueError("numpy_seed must be non-negative")

        self._method = method
        self._activate_backend = activate_backend
        self._load_cached = load_cached
        self._persist = persist
        self._fatal_error = fatal_error
        self._invalid_episode_retries = invalid_episode_retries
        self._numpy_seed = numpy_seed
        if finish_episode is not None and not callable(finish_episode):
            raise TypeError("finish_episode must be callable or None")
        self._finish_episode = finish_episode

    def evaluate(self, episodes: Sequence[EpisodeSpec]) -> list[StoredEpisode]:
        """Return persisted or cached records in schedule order."""

        if isinstance(episodes, (str, bytes, bytearray)) or not isinstance(episodes, Sequence):
            raise TypeError("episodes must be a sequence of EpisodeSpec values")
        schedule = tuple(episodes)
        for index, spec in enumerate(schedule):
            if not isinstance(spec, EpisodeSpec):
                raise TypeError(f"episodes[{index}] must be an EpisodeSpec")

        if self._numpy_seed is not None:
            _seed_numpy(self._numpy_seed)

        # Resolve every cache entry before acquiring the Backend.  Besides
        # avoiding an unused simulator for a complete resume, this guarantees
        # a cache validation failure cannot leave a newly created Backend open.
        cached = tuple(self._load_cached(index, spec) for index, spec in enumerate(schedule))
        if all(record is not None for record in cached):
            return [cast(StoredEpisode, record) for record in cached]

        backend = self._activate_backend()
        records: list[StoredEpisode] = []
        for index, spec in enumerate(schedule):
            cached_record = cached[index]
            if cached_record is not None:
                if spec.simulator_seed_scope == "task_environment":
                    self._prime_cached_task_environment(backend, spec)
                records.append(cached_record)
                continue
            records.append(self._evaluate_fresh(index, spec, backend))
        return records

    def _evaluate_fresh(
        self,
        index: int,
        spec: EpisodeSpec,
        backend: RobotBackend,
    ) -> StoredEpisode:
        started = _monotonic()
        result: EpisodeResult | None = None
        fatal: BaseException | None = None
        for _attempt in range(self._invalid_episode_retries + 1):
            result = run_robot_episode(spec, self._method, backend, retry_ordinal=_attempt)
            if result.validity is EpisodeValidity.VALID:
                break
            fatal = self._read_fatal_error()
            if fatal is not None:
                break
        assert result is not None
        if self._finish_episode is not None:
            result = self._finish_episode(result)
            if not isinstance(result, EpisodeResult):
                raise TypeError("finish_episode must return EpisodeResult")

        def elapsed_seconds() -> float:
            """Include persistence work sampled by the storage adapter."""

            return _monotonic() - started

        try:
            stored = self._persist(index, spec, result, elapsed_seconds)
        except BaseException:
            self._settle_episode_memory(result, accepted=False)
            raise

        # Read again after persistence so a concurrently latched fatal error is
        # not published as an ordinary invalid result.  Preserve an error seen
        # after the controller call even if a broken provider later clears it.
        persisted_fatal = self._read_fatal_error()
        if fatal is None:
            fatal = persisted_fatal
        # The method may be holding a trajectory staged for this Episode. Only
        # here is it known whether the Episode happened: the controller has
        # ruled on validity, persistence has run, and any fatal error is in
        # hand. An invalid or fatal Episode is infrastructure noise, so its
        # trajectory is dropped rather than stored as evidence about the task.
        self._settle_episode_memory(
            result,
            accepted=result.validity is EpisodeValidity.VALID and fatal is None,
        )
        if fatal is not None:
            raise FatalRoboticsEvaluationError(
                episode_index=index,
                episode_id=spec.episode_id,
            ) from fatal
        return stored

    def _settle_episode_memory(self, result: EpisodeResult, *, accepted: bool) -> None:
        """Tell a memory-carrying method whether this Episode was accepted.

        Optional by design: only the Agentic method carries episode memory, and
        a settle fault must not discard an Episode the evaluator has already
        persisted.
        """

        try:
            settle_result = getattr(self._method, "settle_episode_result", None)
            if callable(settle_result):
                settle_result(result=result, accepted=accepted)
                return
            settle = getattr(self._method, "settle_episode_memory", None)
            if callable(settle):
                settle(episode_id=result.spec.episode_id, accepted=accepted)
        except Exception:
            logger.exception("robotics episode memory settle failed; episode result preserved")

    def _read_fatal_error(self) -> BaseException | None:
        error = self._fatal_error()
        if error is not None and not isinstance(error, BaseException):
            raise TypeError("fatal_error must return a BaseException or None")
        return error

    @staticmethod
    def _prime_cached_task_environment(backend: RobotBackend, spec: EpisodeSpec) -> None:
        reset = backend.reset(
            spec.task,
            EpisodeResetContext(
                episode_id=spec.episode_id,
                initial_state_index=spec.initial_state_index,
                simulator_seed=spec.reset_seed,
            ),
        )
        if not isinstance(reset, RobotResetResult):
            raise RuntimeError(
                "Backend reset while priming a cached Episode returned invalid evidence"
            )


__all__ = ["FatalRoboticsEvaluationError", "RoboticsEvaluator", "RunScopedVLAAdapter"]
