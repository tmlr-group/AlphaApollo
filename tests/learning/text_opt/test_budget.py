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

"""F3 budget: invalid configuration fails loud and caps are enforced."""

from __future__ import annotations

import pytest

from alphaapollo.learning.text_opt.budget import (
    Budget,
    BudgetExceeded,
    Meter,
    MeteredLLM,
    MeteredTaskSampler,
)
from alphaapollo.learning.text_opt.sampling import GenerationMessageLLM, TaskSample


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


class _DeadlineAwareTaskSampler:
    def __init__(self) -> None:
        self.timeout_s: float | None = None

    def sample(self, system_prompt: str, problem: str) -> TaskSample:  # pragma: no cover
        raise AssertionError("deadline-aware path was not used")

    def sample_with_timeout(
        self,
        system_prompt: str,  # noqa: ARG002
        problem: str,  # noqa: ARG002
        *,
        timeout_s: float,
    ) -> TaskSample:
        self.timeout_s = timeout_s
        return TaskSample(completion="ok")


def test_from_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="unknown budget fields"):
        Budget.from_config({"task_calls": 7, "unknown": 99})


@pytest.mark.parametrize(
    "field,value",
    [
        ("task_calls", -1),
        ("reflection_calls", True),
        ("verify_calls", 1.5),
        ("max_tokens", 0),
        ("max_tokens", False),
        ("wall_time_s", 0),
        ("wall_time_s", float("inf")),
        ("wall_time_s", float("nan")),
    ],
)
def test_from_config_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        Budget.from_config({field: value})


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


def test_metered_task_sampler_forwards_remaining_wall_time() -> None:
    meter = Meter(Budget(task_calls=1, wall_time_s=9.0), now=lambda: 4.0)
    inner = _DeadlineAwareTaskSampler()

    assert MeteredTaskSampler(inner, meter).sample("system", "problem").completion == "ok"
    assert inner.timeout_s == pytest.approx(9.0)


def test_timed_out_task_retains_failure_trajectory_location() -> None:
    clock = {"t": 0.0}
    meter = Meter(Budget(task_calls=1, wall_time_s=10.0), now=lambda: clock["t"])

    class TimedOutSampler:
        def sample_with_timeout(self, system_prompt, problem, *, timeout_s):  # noqa: ARG002
            clock["t"] = 11.0
            error = RuntimeError("endpoint timeout")
            error.trajectory_location = "/tmp/failed-traj.jsonl"
            raise error

    sampler = MeteredTaskSampler(TimedOutSampler(), meter)

    with pytest.raises(BudgetExceeded, match="wall-time"):
        sampler.sample("system", "problem")
    assert sampler.trajectory_locations == ["/tmp/failed-traj.jsonl"]


def test_generation_message_llm_caps_per_request_timeout() -> None:
    class Backend:
        def __init__(self) -> None:
            self.timeout_s: float | None = None

        def generate(self, request):
            self.timeout_s = request.provider_options["timeout"]
            from alphaapollo.common.generation import GenerationResponse

            return GenerationResponse(
                request_id=request.request_id,
                content="ok",
                finish_reason="stop",
            )

    backend = Backend()
    llm = GenerationMessageLLM(
        backend,
        model="reflection-model",
        temperature=0.0,
        max_tokens=100,
        request_timeout_s=30.0,
    )

    assert (
        llm.propose_with_timeout(
            [{"role": "user", "content": "reflect"}],
            timeout_s=7.5,
        )
        == "ok"
    )
    assert backend.timeout_s == pytest.approx(7.5)
