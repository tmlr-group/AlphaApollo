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

"""F3 budget: the run actually stops at its cap, never silently exceeds it."""

from __future__ import annotations

import pytest

from alphaapollo.learning.text_opt.budget import (
    Budget,
    BudgetExceeded,
    Meter,
    MeteredLLM,
)


class _EchoLLM:
    def propose(self, messages: list[dict[str, str]]) -> str:  # noqa: ARG002
        return "ok"


class _DeadlineAwareLLM:
    def __init__(self) -> None:
        self.timeout_s: float | None = None

    def propose_with_timeout(
        self,
        messages: list[dict[str, str]],  # noqa: ARG002
        *,
        timeout_s: float,
    ) -> str:
        self.timeout_s = timeout_s
        return "ok"


def test_from_config_overrides_only_named_fields() -> None:
    b = Budget.from_config({"task_calls": 7, "unknown": 99})
    assert b.task_calls == 7
    assert b.reflection_calls == Budget().reflection_calls  # default untouched


def test_meter_raises_when_task_cap_crossed() -> None:
    meter = Meter(Budget(task_calls=2, wall_time_s=1e9))
    meter.charge("task")
    meter.charge("task")
    with pytest.raises(BudgetExceeded, match="task"):
        meter.charge("task")
    assert meter.counts["task"] == 2


def test_check_rejects_exhausted_budget_without_charging() -> None:
    meter = Meter(Budget(verify_calls=0, wall_time_s=1e9))
    with pytest.raises(BudgetExceeded, match="verify"):
        meter.check("verify")
    assert meter.counts["verify"] == 0


def test_metered_llm_counts_each_propose() -> None:
    meter = Meter(Budget(task_calls=3, wall_time_s=1e9))
    llm = MeteredLLM(_EchoLLM(), meter, "task")
    llm.propose([])
    llm.propose([])
    assert meter.counts["task"] == 2


def test_wall_time_deadline_enforced() -> None:
    clock = {"t": 0.0}
    meter = Meter(Budget(wall_time_s=10.0), now=lambda: clock["t"])
    meter.charge("task")  # t=0, fine
    clock["t"] = 11.0
    with pytest.raises(BudgetExceeded, match="wall-time"):
        meter.charge("task")


def test_metered_llm_forwards_remaining_wall_time() -> None:
    clock = {"t": 3.0}
    meter = Meter(Budget(task_calls=1, wall_time_s=10.0), now=lambda: clock["t"])
    inner = _DeadlineAwareLLM()

    assert MeteredLLM(inner, meter, "task").propose([]) == "ok"
    assert inner.timeout_s == pytest.approx(10.0)


def test_metered_llm_rejects_result_completed_after_deadline() -> None:
    clock = {"t": 0.0}
    meter = Meter(Budget(task_calls=1, wall_time_s=10.0), now=lambda: clock["t"])

    class SlowLLM:
        def propose(self, messages: list[dict[str, str]]) -> str:  # noqa: ARG002
            clock["t"] = 11.0
            return "late"

    with pytest.raises(BudgetExceeded, match="wall-time"):
        MeteredLLM(SlowLLM(), meter, "task").propose([])
