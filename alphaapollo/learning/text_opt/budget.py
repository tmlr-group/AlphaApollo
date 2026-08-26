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

"""Executable compute budget for text_opt (F3, Xiao review #111.3).

"No budget cap" is replaced by an explicit, enforced budget so that a
seed-vs-optimized comparison is genuinely matched. The knobs live under
``alphaapollo.learning.text_opt.budget.*``:

  - ``task_calls``       task-model completions
  - ``reflection_calls`` reflection-model (textual-gradient) completions
  - ``verify_calls``     fitness evaluations
  - ``max_tokens``       per-completion token cap (passed to the endpoint)
  - ``wall_time_s``      wall-clock deadline for the whole run
  - ``seed``             client-side optimizer RNG seed (not a provider seed)

The meter charges each unit and raises ``BudgetExceeded`` the moment a cap is
crossed, so a run cannot silently exceed its budget. Wrap task sampling with
``MeteredTaskSampler``, reflection with ``MeteredLLM``, and charge ``verify``
around each ``score_fn`` call.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from alphaapollo.learning.text_opt.sampling import MessageLLM, TaskSample, TaskSampler


class BudgetExceeded(RuntimeError):
    """Raised when a metered resource crosses its configured cap."""


@dataclass(frozen=True)
class Budget:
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
    def from_config(cls, cfg: dict[str, Any] | None) -> Budget:
        if cfg is None:
            return cls()
        if not isinstance(cfg, dict):
            raise TypeError("budget config must be a mapping")
        unknown = set(cfg) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown budget fields: {sorted(unknown)}")
        return cls(**cfg)


class Meter:
    """Charges call counts against a ``Budget`` and enforces the wall clock."""

    def __init__(self, budget: Budget, *, now: Any = time.monotonic) -> None:
        self._budget = budget
        self._now = now
        self._deadline = now() + budget.wall_time_s
        self.counts: dict[str, int] = {"task": 0, "reflection": 0, "verify": 0}

    _CAP = {
        "task": "task_calls",
        "reflection": "reflection_calls",
        "verify": "verify_calls",
    }

    def remaining_wall_time_s(self) -> float:
        """Return remaining wall time, failing once the run deadline is reached."""
        remaining = self._deadline - self._now()
        if remaining <= 0:
            raise BudgetExceeded(f"wall-time budget exceeded ({self._budget.wall_time_s}s)")
        return remaining

    def check_wall_time(self) -> None:
        """Fail if work completed after the run-level deadline."""
        self.remaining_wall_time_s()

    def check(self, kind: str, n: int = 1) -> None:
        """Raise before work starts when charging ``n`` would exceed a cap."""
        self.check_wall_time()
        cap = getattr(self._budget, self._CAP[kind])
        if self.counts[kind] + n > cap:
            raise BudgetExceeded(f"{kind} budget exceeded ({cap})")

    def charge(self, kind: str, n: int = 1) -> None:
        self.check(kind, n)
        self.counts[kind] += n


class MeteredLLM:
    """Wrap a reflection ``MessageLLM`` so each proposal charges the meter."""

    def __init__(self, llm: MessageLLM, meter: Meter, kind: str) -> None:
        self._llm = llm
        self._meter = meter
        self._kind = kind

    def propose(self, messages: list[dict[str, str]]) -> str:
        self._meter.charge(self._kind)
        timeout_s = self._meter.remaining_wall_time_s()
        propose_with_timeout = getattr(self._llm, "propose_with_timeout", None)
        try:
            if callable(propose_with_timeout):
                result = propose_with_timeout(messages, timeout_s=timeout_s)
            else:
                result = self._llm.propose(messages)
        except Exception as exc:
            try:
                self._meter.check_wall_time()
            except BudgetExceeded as budget_exc:
                raise budget_exc from exc
            raise
        self._meter.check_wall_time()
        return result

    def propose_batch(
        self,
        messages: Sequence[list[dict[str, str]]],
    ) -> list[str]:
        """Charge a complete ordered batch before dispatch, with sequential fallback."""

        batch = list(messages)
        self._meter.check(self._kind, len(batch))
        if not batch:
            return []
        propose_batch_with_timeout = getattr(self._llm, "propose_batch_with_timeout", None)
        propose_batch = getattr(self._llm, "propose_batch", None)
        if not callable(propose_batch_with_timeout) and not callable(propose_batch):
            return [self.propose(item) for item in batch]

        self._meter.charge(self._kind, len(batch))
        timeout_s = self._meter.remaining_wall_time_s()
        try:
            result = (
                propose_batch_with_timeout(batch, timeout_s=timeout_s)
                if callable(propose_batch_with_timeout)
                else propose_batch(batch)
            )
        except Exception as exc:
            try:
                self._meter.check_wall_time()
            except BudgetExceeded as budget_exc:
                raise budget_exc from exc
            raise
        result = list(result)
        if len(result) != len(batch):
            raise ValueError(
                f"reflection batch returned {len(result)} results for {len(batch)} requests"
            )
        self._meter.check_wall_time()
        return result


class MeteredTaskSampler:
    """Charge task calls while retaining traceable trajectory locations."""

    def __init__(self, sampler: TaskSampler, meter: Meter) -> None:
        self._sampler = sampler
        self._meter = meter
        self.trajectory_locations: list[str] = []

    def sample(self, system_prompt: str, problem: str) -> TaskSample:
        self._meter.charge("task")
        timeout_s = self._meter.remaining_wall_time_s()
        sample_with_timeout = getattr(self._sampler, "sample_with_timeout", None)
        try:
            if callable(sample_with_timeout):
                sample = sample_with_timeout(system_prompt, problem, timeout_s=timeout_s)
            else:
                sample = self._sampler.sample(system_prompt, problem)
        except Exception as exc:
            location = getattr(exc, "trajectory_location", None)
            if isinstance(location, str):
                self.trajectory_locations.append(location)
            self._meter.check_wall_time()
            raise
        if sample.trajectory_location is not None:
            self.trajectory_locations.append(sample.trajectory_location)
        self._meter.check_wall_time()
        return sample
