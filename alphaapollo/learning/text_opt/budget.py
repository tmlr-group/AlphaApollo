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
crossed, so a run cannot silently exceed its budget. Wrap the two ``SessionLLM``
seams with ``MeteredLLM`` and charge ``verify`` around each ``score_fn`` call.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from alphaapollo.reasoning.session_llm import SessionLLM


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

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> Budget:
        cfg = dict(cfg or {})
        fields = {f: cfg[f] for f in cls.__dataclass_fields__ if f in cfg}
        return cls(**fields)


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
            raise BudgetExceeded(
                f"wall-time budget exceeded ({self._budget.wall_time_s}s)"
            )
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
    """Wraps a ``SessionLLM`` so each ``propose`` charges the meter."""

    def __init__(self, llm: SessionLLM, meter: Meter, kind: str) -> None:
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
