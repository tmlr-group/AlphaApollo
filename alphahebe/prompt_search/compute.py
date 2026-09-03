# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Executable compute budget for prompt_search (F3, Xiao review #111.3).

"No budget cap" is replaced by an explicit, enforced budget so that a
seed-vs-optimized comparison is genuinely matched. The knobs live under
``alphahebe.prompt_search.budget.*``:

  - ``task_calls``       task-model completions
  - ``reflection_calls`` reflection-model (textual-gradient) completions
  - ``verify_calls``     fitness evaluations
  - ``max_tokens``       per-completion token cap (passed to the endpoint)
  - ``wall_time_s``      wall-clock deadline for the whole run
  - ``seed``             client-side optimizer RNG seed (not a provider seed)

The meter charges each unit and raises ``ComputeBudgetExceeded`` the moment a cap is
crossed, so a run cannot silently exceed its budget. Wrap task sampling with
``MeteredTaskSampler``, reflection with ``MeteredLLM``, and charge ``verify``
around each ``score_fn`` call.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from alphahebe.prompt_search.sampling import (
    MessageLLM,
    MessageLLMResult,
    TaskSample,
    TaskSampler,
)


class ComputeBudgetExceeded(RuntimeError):
    """Raised when a metered resource crosses its configured cap."""


@dataclass(frozen=True)
class ComputeBudget:
    """Enforced compute budget for one optimization run."""

    task_calls: int = 200
    reflection_calls: int = 40
    verify_calls: int = 400
    max_tokens: int = 2048
    wall_time_s: float = 1800.0
    seed: int = 0

    def __post_init__(self) -> None:
        for field in ("task_calls", "reflection_calls", "verify_calls"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an integer")
            if value < 0:
                raise ValueError(f"{field} must be non-negative")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int):
            raise TypeError("max_tokens must be an integer")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if isinstance(self.wall_time_s, bool) or not isinstance(self.wall_time_s, (int, float)):
            raise TypeError("wall_time_s must be a number")
        if not math.isfinite(self.wall_time_s) or self.wall_time_s <= 0:
            raise ValueError("wall_time_s must be finite and positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> ComputeBudget:
        if cfg is None:
            return cls()
        if not isinstance(cfg, dict):
            raise TypeError("budget config must be a mapping")
        unknown = set(cfg) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown budget fields: {sorted(unknown)}")
        return cls(**cfg)


class Reservation:
    """Capacity held atomically until work is dispatched or cancelled."""

    def __init__(self, meter: ComputeMeter, kind: str, n: int) -> None:
        self._meter = meter
        self.kind = kind
        self.n = n
        self._remaining = n
        self._state = "reserved"

    def commit(self, n: int | None = None) -> None:
        """Mark all or ``n`` reserved calls as logically dispatched."""

        count = self._remaining if n is None else n
        self._meter._resolve_reservation(self, commit=True, n=count)

    def cancel(self) -> None:
        """Release work proven not to have been dispatched, retaining audit counts."""

        self._meter._resolve_reservation(self, commit=False, n=self._remaining)


class ComputeMeter:
    """Atomic call reservations and outcome accounting against one hard budget."""

    def __init__(self, budget: ComputeBudget, *, now: Any = time.monotonic) -> None:
        self._budget = budget
        self._now = now
        self._deadline = now() + budget.wall_time_s
        self._lock = threading.RLock()
        self._counts: dict[str, int] = {"task": 0, "reflection": 0, "verify": 0}
        self._reserved: dict[str, int] = {"task": 0, "reflection": 0, "verify": 0}
        self._outcomes: dict[str, dict[str, int]] = {
            kind: {
                "completed": 0,
                "failed": 0,
                "unknown": 0,
                "undispatched": 0,
                "known_physical_attempts": 0,
                "calls_with_unknown_physical_attempts": 0,
            }
            for kind in self._CAP
        }

    _CAP = {
        "task": "task_calls",
        "reflection": "reflection_calls",
        "verify": "verify_calls",
    }

    def remaining_wall_time_s(self) -> float:
        """Return remaining wall time, failing once the run deadline is reached."""
        with self._lock:
            remaining = self._deadline - self._now()
            if remaining <= 0:
                raise ComputeBudgetExceeded(
                    f"wall-time budget exceeded ({self._budget.wall_time_s}s)"
                )
            return remaining

    def check_wall_time(self) -> None:
        """Fail if work completed after the run-level deadline."""
        self.remaining_wall_time_s()

    def check(self, kind: str, n: int = 1) -> None:
        """Raise before work starts when charging ``n`` would exceed a cap."""
        self._validate_request(kind, n)
        with self._lock:
            self.check_wall_time()
            cap = getattr(self._budget, self._CAP[kind])
            if self._counts[kind] + self._reserved[kind] + n > cap:
                raise ComputeBudgetExceeded(f"{kind} budget exceeded ({cap})")

    def reserve(self, kind: str, n: int = 1) -> Reservation:
        """Atomically hold ``n`` call slots before any concurrent dispatch."""

        self._validate_request(kind, n)
        with self._lock:
            self.check(kind, n)
            self._reserved[kind] += n
        return Reservation(self, kind, n)

    def charge(self, kind: str, n: int = 1) -> None:
        reservation = self.reserve(kind, n)
        reservation.commit()

    @property
    def counts(self) -> dict[str, int]:
        """Snapshot of logical calls dispatched, retained for compatibility."""

        with self._lock:
            return dict(self._counts)

    def audit(self) -> dict[str, Any]:
        """Return a consistent logical/physical accounting snapshot."""

        with self._lock:
            return {
                "logical_calls": dict(self._counts),
                "active_reservations": dict(self._reserved),
                "outcomes": {kind: dict(values) for kind, values in self._outcomes.items()},
            }

    def remaining_calls(self, kind: str) -> int:
        """Return unreserved logical capacity for one resource."""

        self._validate_request(kind, 0)
        with self._lock:
            cap = getattr(self._budget, self._CAP[kind])
            return cap - self._counts[kind] - self._reserved[kind]

    def record_completed(
        self,
        kind: str,
        n: int = 1,
        *,
        known_physical_attempts: int = 0,
        calls_with_unknown_physical_attempts: int = 0,
    ) -> None:
        self._record_outcome(
            kind,
            completed=n,
            known_physical_attempts=known_physical_attempts,
            calls_with_unknown_physical_attempts=calls_with_unknown_physical_attempts,
        )

    def record_failed(
        self,
        kind: str,
        n: int = 1,
        *,
        unknown: bool = False,
        known_physical_attempts: int = 0,
        calls_with_unknown_physical_attempts: int = 0,
    ) -> None:
        self._record_outcome(
            kind,
            unknown=n if unknown else 0,
            failed=0 if unknown else n,
            known_physical_attempts=known_physical_attempts,
            calls_with_unknown_physical_attempts=calls_with_unknown_physical_attempts,
        )

    def _record_outcome(self, kind: str, **updates: int) -> None:
        if kind not in self._CAP:
            raise ValueError(f"unknown budget kind {kind!r}")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in updates.values()
        ):
            raise ValueError("outcome counts must be non-negative integers")
        with self._lock:
            target = self._outcomes[kind]
            for name, value in updates.items():
                target[name] += value

    def _resolve_reservation(
        self,
        reservation: Reservation,
        *,
        commit: bool,
        n: int,
    ) -> None:
        with self._lock:
            if reservation._state != "reserved":
                raise RuntimeError(f"reservation is already {reservation._state}")
            if isinstance(n, bool) or not isinstance(n, int) or n < 0 or n > reservation._remaining:
                raise ValueError("reservation resolution exceeds the remaining capacity")
            self._reserved[reservation.kind] -= n
            reservation._remaining -= n
            if commit:
                self._counts[reservation.kind] += n
            else:
                self._outcomes[reservation.kind]["undispatched"] += n
            if reservation._remaining == 0:
                reservation._state = "committed" if commit else "cancelled"

    def _validate_request(self, kind: str, n: int) -> None:
        if kind not in self._CAP:
            raise ValueError(f"unknown budget kind {kind!r}")
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("budget reservation size must be a non-negative integer")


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
