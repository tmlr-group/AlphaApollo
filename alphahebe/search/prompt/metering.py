"""Prompt-specific metering wrappers for task and reflection calls."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any

from alphahebe.search.compute import (
    ComputeBudgetExceeded,
    ComputeMeter,
    Reservation,
)
from alphahebe.search.prompt.sampling import (
    TaskSample,
    TaskSampler,
)
from alphahebe.search.sampling import (
    MessageLLM,
    MessageLLMResult,
)


class MeteredLLM:
    """Wrap a reflection ``MessageLLM`` so each proposal charges the meter."""

    def __init__(self, llm: MessageLLM, meter: ComputeMeter, kind: str) -> None:
        self._llm = llm
        self._meter = meter
        self._kind = kind
        self._observation_lock = threading.Lock()
        self._last_batch_observations: list[Mapping[str, Any]] = []

    @property
    def capabilities(self):  # noqa: ANN201 - optional backend contract is forwarded
        return getattr(self._llm, "capabilities", None)

    @property
    def total_cost(self) -> float:
        return float(getattr(self._llm, "total_cost", 0.0))

    @property
    def total_tokens_in(self) -> int:
        return int(getattr(self._llm, "total_tokens_in", 0))

    @property
    def total_tokens_out(self) -> int:
        return int(getattr(self._llm, "total_tokens_out", 0))

    def supports_cost_tracking(self) -> bool:
        supported = getattr(self._llm, "supports_cost_tracking", None)
        return callable(supported) and bool(supported())

    def last_batch_observations(self) -> list[Mapping[str, Any]]:
        with self._observation_lock:
            return [dict(observation) for observation in self._last_batch_observations]

    def _set_observations(self, observations: Sequence[Mapping[str, Any]]) -> None:
        with self._observation_lock:
            self._last_batch_observations = [dict(observation) for observation in observations]

    def propose(self, messages: list[dict[str, str]]) -> str:
        reservation = self._meter.reserve(self._kind)
        timeout_s = self._remaining_or_cancel(reservation)
        reservation.commit()
        try:
            result, observation = self._call_one(messages, timeout_s)
        except Exception as exc:
            self._meter.record_failed(
                self._kind,
                unknown=True,
                calls_with_unknown_physical_attempts=1,
            )
            try:
                self._meter.check_wall_time()
            except ComputeBudgetExceeded as budget_exc:
                raise budget_exc from exc
            raise
        known, unknown = _physical_attempts(observation)
        self._set_observations([observation])
        self._meter.record_completed(
            self._kind,
            known_physical_attempts=known,
            calls_with_unknown_physical_attempts=unknown,
        )
        self._meter.check_wall_time()
        return result

    def propose_batch(
        self,
        messages: Sequence[list[dict[str, str]]],
    ) -> list[str]:
        """Charge a complete ordered batch before dispatch, with sequential fallback."""

        batch = list(messages)
        if not batch:
            return []
        reservation = self._meter.reserve(self._kind, len(batch))
        propose_batch_with_timeout = getattr(self._llm, "propose_batch_with_timeout", None)
        propose_batch_observed_with_timeout = getattr(
            self._llm,
            "propose_batch_observed_with_timeout",
            None,
        )
        propose_batch = getattr(self._llm, "propose_batch", None)
        if (
            not callable(propose_batch_observed_with_timeout)
            and not callable(propose_batch_with_timeout)
            and not callable(propose_batch)
        ):
            return self._propose_sequential(batch, reservation)

        timeout_s = self._remaining_or_cancel(reservation)
        reservation.commit()
        try:
            if callable(propose_batch_observed_with_timeout):
                observed = list(propose_batch_observed_with_timeout(batch, timeout_s=timeout_s))
                result = [item.text for item in observed]
                observations = [item.backend_metadata for item in observed]
            else:
                result = list(
                    propose_batch_with_timeout(batch, timeout_s=timeout_s)
                    if callable(propose_batch_with_timeout)
                    else propose_batch(batch)
                )
                observations = [{} for _ in result]
        except Exception as exc:
            self._meter.record_failed(
                self._kind,
                len(batch),
                unknown=True,
                calls_with_unknown_physical_attempts=len(batch),
            )
            try:
                self._meter.check_wall_time()
            except ComputeBudgetExceeded as budget_exc:
                raise budget_exc from exc
            raise
        if len(result) != len(batch):
            self._meter.record_failed(
                self._kind,
                len(batch),
                unknown=True,
                calls_with_unknown_physical_attempts=len(batch),
            )
            raise ValueError(
                f"reflection batch returned {len(result)} results for {len(batch)} requests"
            )
        for observation in observations:
            known, unknown = _physical_attempts(observation)
            self._meter.record_completed(
                self._kind,
                known_physical_attempts=known,
                calls_with_unknown_physical_attempts=unknown,
            )
        self._set_observations(observations)
        self._meter.check_wall_time()
        return result

    def _propose_sequential(
        self,
        batch: list[list[dict[str, str]]],
        reservation: Reservation,
    ) -> list[str]:
        results: list[str] = []
        observations: list[Mapping[str, Any]] = []
        for messages in batch:
            timeout_s = self._remaining_or_cancel(reservation)
            reservation.commit(1)
            try:
                result, observation = self._call_one(messages, timeout_s)
            except Exception as exc:
                self._meter.record_failed(
                    self._kind,
                    unknown=True,
                    calls_with_unknown_physical_attempts=1,
                )
                if reservation._remaining:
                    reservation.cancel()
                try:
                    self._meter.check_wall_time()
                except ComputeBudgetExceeded as budget_exc:
                    raise budget_exc from exc
                raise
            known, unknown = _physical_attempts(observation)
            self._meter.record_completed(
                self._kind,
                known_physical_attempts=known,
                calls_with_unknown_physical_attempts=unknown,
            )
            results.append(result)
            observations.append(observation)
        self._set_observations(observations)
        self._meter.check_wall_time()
        return results

    def _remaining_or_cancel(self, reservation: Reservation) -> float:
        """Release proven-undispatched capacity if the deadline has just expired."""

        try:
            return self._meter.remaining_wall_time_s()
        except ComputeBudgetExceeded:
            if reservation._remaining:
                reservation.cancel()
            raise

    def _call_one(
        self,
        messages: list[dict[str, str]],
        timeout_s: float,
    ) -> tuple[str, Mapping[str, Any]]:
        propose_observed_with_timeout = getattr(
            self._llm,
            "propose_observed_with_timeout",
            None,
        )
        if callable(propose_observed_with_timeout):
            observed = propose_observed_with_timeout(messages, timeout_s=timeout_s)
            if not isinstance(observed, MessageLLMResult):
                raise TypeError("propose_observed_with_timeout must return MessageLLMResult")
            return observed.text, observed.backend_metadata
        propose_with_timeout = getattr(self._llm, "propose_with_timeout", None)
        if callable(propose_with_timeout):
            return propose_with_timeout(messages, timeout_s=timeout_s), {}
        return self._llm.propose(messages), {}


def _physical_attempts(metadata: Mapping[str, Any]) -> tuple[int, int]:
    value = metadata.get("physical_attempts", "UNKNOWN")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value, 0
    return 0, 1


class MeteredTaskSampler:
    """Charge task calls while retaining traceable trajectory locations."""

    def __init__(self, sampler: TaskSampler, meter: ComputeMeter) -> None:
        self._sampler = sampler
        self._meter = meter
        self._trajectory_lock = threading.Lock()
        self._trajectory_locations: list[str] = []

    @property
    def trajectory_locations(self) -> list[str]:
        with self._trajectory_lock:
            return list(self._trajectory_locations)

    def _record_trajectory(self, location: str) -> None:
        with self._trajectory_lock:
            self._trajectory_locations.append(location)

    def sample(self, system_prompt: str, problem: str) -> TaskSample:
        reservation = self._meter.reserve("task")
        try:
            timeout_s = self._meter.remaining_wall_time_s()
        except ComputeBudgetExceeded:
            reservation.cancel()
            raise
        reservation.commit()
        sample_with_timeout = getattr(self._sampler, "sample_with_timeout", None)
        try:
            if callable(sample_with_timeout):
                sample = sample_with_timeout(system_prompt, problem, timeout_s=timeout_s)
            else:
                sample = self._sampler.sample(system_prompt, problem)
        except Exception as exc:
            location = getattr(exc, "trajectory_location", None)
            if isinstance(location, str):
                self._record_trajectory(location)
            self._meter.record_failed(
                "task",
                unknown=True,
                calls_with_unknown_physical_attempts=1,
            )
            self._meter.check_wall_time()
            raise
        if sample.trajectory_location is not None:
            self._record_trajectory(sample.trajectory_location)
        self._meter.record_completed("task", calls_with_unknown_physical_attempts=1)
        self._meter.check_wall_time()
        return sample


__all__ = ["MeteredLLM", "MeteredTaskSampler"]
