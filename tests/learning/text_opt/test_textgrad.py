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

"""F2 TextGrad adapter (fake task/reflection seams): keep-best/rollback, budget stop, and
that fitness feedback actually reaches the reflection prompt (Xiao review #111.6
Stage-1 acceptance). No network, no GPU, no API key."""

from __future__ import annotations

import pytest

from alphaapollo.learning.text_opt.budget import Budget, BudgetExceeded, Meter
from alphaapollo.learning.text_opt.fitness import DataInst

pytest.importorskip("textgrad")

TRAINSET: list[DataInst] = [
    {"problem": "Compute 7 * 8 + 4.", "gold": 60},
    {"problem": "What is 15^2 - 25?", "gold": 200},
]
VALSET: list[DataInst] = [
    {"problem": "Compute 31 * 4.", "gold": 124},
    {"problem": "What is 2^9?", "gold": 512},
]
_GOLD = {d["problem"]: d["gold"] for d in TRAINSET + VALSET}
_SEED = "You are a helpful math assistant."
_IMPROVED = (
    "Solve the problem, then end your reply with the final integer answer as "
    "\\boxed{N}, N in [0, 999], with nothing after the box."
)


def aime_score_fn(inst: DataInst, completion: str) -> tuple[float, str]:
    """Small gold-free AIME-style scorer used only by this adapter test."""

    expected = f"\\boxed{{{inst['gold']}}}"
    if expected in completion:
        return 1.0, "CORRECT: the boxed answer matches the reference."
    if "\\boxed{" in completion:
        return 0.0, "WRONG: the boxed answer does not match the reference."
    return 0.0, "FORMAT-INVALID: no boxed integer answer was found."


class ScriptedTaskLLM:
    """Format discipline tracks the prompt: only boxes when told to."""

    def propose(self, messages: list[dict[str, str]]) -> str:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        problem = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        answer = _GOLD[problem]
        if "boxed" in system.lower():
            return f"The answer is \\boxed{{{answer}}}."
        return f"I think it is around {answer}, roughly."


class CountingTaskLLM(ScriptedTaskLLM):
    def __init__(self) -> None:
        self.calls = 0

    def propose(self, messages: list[dict[str, str]]) -> str:
        self.calls += 1
        return super().propose(messages)


class RecordingReflectionLLM:
    """Always emits the improved prompt; records every prompt it is shown."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def propose(self, messages: list[dict[str, str]]) -> str:
        self.seen.append(" ".join(m["content"] for m in messages))
        return f"<IMPROVED_VARIABLE>{_IMPROVED}</IMPROVED_VARIABLE>"


def test_score_completed_after_deadline_raises_budget_error() -> None:
    from alphaapollo.learning.text_opt.optimizers.textgrad import _score_completion

    clock = {"now": 0.0}
    meter = Meter(Budget(verify_calls=1, wall_time_s=1.0), now=lambda: clock["now"])

    def late_score(inst, completion):  # noqa: ARG001
        clock["now"] = 2.0
        return 1.0, "feedback"

    with pytest.raises(BudgetExceeded, match="wall-time"):
        _score_completion(late_score, meter, {"problem": "p", "gold": "g"}, "c")


def test_rejects_coerced_role_description() -> None:
    from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text

    with pytest.raises(TypeError, match="role_description"):
        optimize_text(
            seed_text="seed",
            trainset=[{"problem": "question", "gold": "answer"}],
            valset=[],
            task_llm=ScriptedTaskLLM(),
            reflection_llm=RecordingReflectionLLM(),
            score_fn=aime_score_fn,
            steps=1,
            batch_size=1,
            optimizer_config={"role_description": 1},
        )


def _val_sum(prompt: str) -> float:
    llm = ScriptedTaskLLM()
    return sum(
        aime_score_fn(
            inst,
            llm.propose(
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": str(inst["problem"])},
                ]
            ),
        )[0]
        for inst in VALSET
    )


def test_keep_best_lifts_a_failing_seed() -> None:
    from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text

    assert _val_sum(_SEED) == 0.0, "seed must fail before optimization"
    best_text, extras = optimize_text(
        seed_text=_SEED,
        trainset=TRAINSET,
        valset=VALSET,
        task_llm=ScriptedTaskLLM(),
        reflection_llm=RecordingReflectionLLM(),
        score_fn=aime_score_fn,
        steps=3,
    )
    assert extras["val_history"][0] == 0.0
    assert _val_sum(best_text) == float(len(VALSET)), "optimized prompt must pass val"
    assert extras["calls"]["task"] > 0


def test_equal_validation_score_keeps_candidate_like_upstream_textgrad() -> None:
    """The official validation gate reverts only regressions, not score ties."""
    from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text

    class AlwaysWrongTaskLLM:
        def propose(self, messages: list[dict[str, str]]) -> str:  # noqa: ARG002
            return "No boxed answer."

    best_text, extras = optimize_text(
        seed_text=_SEED,
        trainset=TRAINSET,
        valset=VALSET,
        task_llm=AlwaysWrongTaskLLM(),
        reflection_llm=RecordingReflectionLLM(),
        score_fn=aime_score_fn,
        steps=1,
    )

    assert extras["val_history"] == [0.0, 0.0]
    assert best_text == _IMPROVED


def test_validation_regression_rolls_back_and_records_retained_score() -> None:
    from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text

    class RegressingReflectionLLM:
        def propose(self, messages: list[dict[str, str]]) -> str:  # noqa: ARG002
            return f"<IMPROVED_VARIABLE>{_SEED}</IMPROVED_VARIABLE>"

    best_text, extras = optimize_text(
        seed_text=_IMPROVED,
        trainset=TRAINSET,
        valset=VALSET,
        task_llm=ScriptedTaskLLM(),
        reflection_llm=RegressingReflectionLLM(),
        score_fn=aime_score_fn,
        steps=1,
    )

    assert best_text == _IMPROVED
    assert extras["val_history"] == [1.0, 1.0]


def test_score_scale_does_not_trigger_an_unconfigured_early_stop() -> None:
    """TextGrad runs the requested steps; ScoreFn has no universal 1.0 ceiling."""
    from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text

    trainset: list[DataInst] = [{"problem": "train", "gold": "unused"}]
    valset: list[DataInst] = [{"problem": "val", "gold": "unused"}]

    class FixedTaskLLM:
        def propose(self, messages: list[dict[str, str]]) -> str:  # noqa: ARG002
            return "candidate"

    def score_fn(inst: DataInst, candidate: str) -> tuple[float, str]:  # noqa: ARG001
        return 2.0, "Valid gold-free feedback."

    _, extras = optimize_text(
        seed_text=_SEED,
        trainset=trainset,
        valset=valset,
        task_llm=FixedTaskLLM(),
        reflection_llm=RecordingReflectionLLM(),
        score_fn=score_fn,
        batch_size=1,
        steps=2,
    )

    assert extras["stop_reason"] == "steps_exhausted"
    assert extras["val_history"] == [2.0, 2.0, 2.0]
    assert extras["calls"]["task"] == 5


def test_feedback_reaches_the_reflection_prompt() -> None:
    from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text

    reflection = RecordingReflectionLLM()
    optimize_text(
        seed_text=_SEED,
        trainset=TRAINSET,
        valset=VALSET,
        task_llm=ScriptedTaskLLM(),
        reflection_llm=reflection,
        score_fn=aime_score_fn,
        steps=1,
    )
    blob = "\n".join(reflection.seen)
    assert "score=" in blob, "the fitness signal must reach the reflection model"


def test_qa_graph_exposes_question_and_completion_but_not_gold_source() -> None:
    """Match TextGrad's question -> response -> loss graph without GT leakage."""
    from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text

    problem = "TRAIN-QUESTION-SENTINEL: explain why the candidate is invalid."
    completion = "MODEL-COMPLETION-SENTINEL: candidate 999 is unsupported."
    gold = "GROUND-TRUTH-SOURCE-SENTINEL"

    class FixedTaskLLM:
        def propose(self, messages: list[dict[str, str]]) -> str:
            assert messages[-1]["content"] == problem
            return completion

    def score_fn(inst: DataInst, candidate: str) -> tuple[float, str]:
        assert inst["gold"] == gold
        assert candidate == completion
        return 0.0, "WRONG: the candidate does not satisfy the reference."

    reflection = RecordingReflectionLLM()
    optimize_text(
        seed_text=_SEED,
        trainset=[{"problem": problem, "gold": gold}],
        valset=[],
        task_llm=FixedTaskLLM(),
        reflection_llm=reflection,
        score_fn=score_fn,
        batch_size=1,
        steps=1,
    )

    blob = "\n".join(reflection.seen)
    assert problem in blob, "TextGrad backward context must contain the QA question"
    assert completion in blob, "TextGrad backward context must contain the task-model response"
    assert "score=0.0" in blob, "the per-example evaluation must reach backward"
    assert gold not in blob, "ground truth is scorer-only and must not become a graph input"


def test_one_step_uses_a_textgrad_minibatch_not_the_whole_trainset() -> None:
    from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text

    trainset: list[DataInst] = [
        {"problem": f"MINIBATCH-QUESTION-{index}", "gold": f"gold-{index}"} for index in range(5)
    ]

    class FixedTaskLLM:
        def propose(self, messages: list[dict[str, str]]) -> str:
            return f"completion for {messages[-1]['content']}"

    def score_fn(inst: DataInst, candidate: str) -> tuple[float, str]:
        assert candidate == f"completion for {inst['problem']}"
        return 0.0, "WRONG: generic gold-free feedback."

    _, extras = optimize_text(
        seed_text=_SEED,
        trainset=trainset,
        valset=[],
        task_llm=FixedTaskLLM(),
        reflection_llm=RecordingReflectionLLM(),
        score_fn=score_fn,
        batch_size=2,
        steps=1,
    )

    assert extras["calls"]["task"] == 2
    assert extras["calls"]["verify"] == 2
    # Per upstream TextGrad: loss backward + LLMCall backward for each example,
    # followed by one TGD optimizer call for the shared system prompt.
    assert extras["calls"]["reflection"] == 2 * 2 + 1


def test_budget_stops_the_run() -> None:
    from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text

    _, extras = optimize_text(
        seed_text=_SEED,
        trainset=TRAINSET,
        valset=VALSET,
        task_llm=ScriptedTaskLLM(),
        reflection_llm=RecordingReflectionLLM(),
        score_fn=aime_score_fn,
        budget=Budget(reflection_calls=1, wall_time_s=1e9),
        steps=5,
    )
    assert extras["stop_reason"].startswith("budget_exceeded")


def test_initial_validation_budget_exhaustion_returns_stop_reason() -> None:
    from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text

    _, extras = optimize_text(
        seed_text=_SEED,
        trainset=TRAINSET,
        valset=VALSET,
        task_llm=ScriptedTaskLLM(),
        reflection_llm=RecordingReflectionLLM(),
        score_fn=aime_score_fn,
        budget=Budget(task_calls=0, wall_time_s=1e9),
        steps=1,
    )

    assert extras["stop_reason"].startswith("budget_exceeded")
    assert extras["calls"]["task"] == 0
    assert extras["val_history"] == []


def test_exhausted_verify_budget_does_not_spend_task_call() -> None:
    from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text

    task = CountingTaskLLM()
    _, extras = optimize_text(
        seed_text=_SEED,
        trainset=TRAINSET,
        valset=VALSET,
        task_llm=task,
        reflection_llm=RecordingReflectionLLM(),
        score_fn=aime_score_fn,
        budget=Budget(verify_calls=0, wall_time_s=1e9),
        steps=1,
    )

    assert task.calls == 0
    assert extras["calls"]["verify"] == 0


def test_backward_engine_is_restored_after_run() -> None:
    import textgrad as tg

    from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text

    previous = tg.SingletonBackwardEngine().get_engine()
    optimize_text(
        seed_text=_SEED,
        trainset=TRAINSET,
        valset=[],
        task_llm=ScriptedTaskLLM(),
        reflection_llm=RecordingReflectionLLM(),
        score_fn=aime_score_fn,
        steps=1,
    )

    assert tg.SingletonBackwardEngine().get_engine() is previous
