"""Deterministic tests for AlphaApollo's GEPA ReflectionLM strategy."""

from __future__ import annotations

import pytest

from alphaapollo.learning.text_opt.budget import Budget
from alphaapollo.learning.text_opt.optimizers.combee import (
    AlphaApolloComBEEReflectionLM,
    build_reflection_template,
)


class _RecordingLM:
    def __init__(self) -> None:
        self.calls: list[object] = []
        self.batches: list[list[list[dict[str, object]]]] = []
        self._outputs = iter(
            [
                "```map-0```",
                "```map-1```",
                "```map-2```",
                "```final```",
            ]
        )

    def __call__(self, prompt):  # noqa: ANN001, ANN204
        self.calls.append(prompt)
        return next(self._outputs)

    def batch_complete(self, messages):  # noqa: ANN001, ANN201
        batch = list(messages)
        self.batches.append(batch)
        return [next(self._outputs) for _ in batch]


class _CandidateAwareTaskLLM:
    def propose(self, messages):  # noqa: ANN001, ANN201
        return "good" if "improved" in messages[0]["content"] else "bad"


class _ImprovingReflectionLLM:
    def propose(self, messages):  # noqa: ANN001, ANN201
        return "```improved prompt```"

    def propose_batch(self, messages):  # noqa: ANN001, ANN201
        return ["```improved prompt```" for _ in messages]


def _records() -> list[dict[str, object]]:
    return [{"id": index, "Feedback": f"feedback-{index}"} for index in range(9)]


def _strategy(lm, *, seed: int = 7, batch: bool = True):  # noqa: ANN001, ANN202
    return AlphaApolloComBEEReflectionLM(
        lm,
        reflection_prompt_template=build_reflection_template(
            objective="improve",
            background="preserve constraints",
        ),
        duplication_factor=2,
        seed=seed,
        batch_reflection=batch,
    )


def test_combee_batches_map_calls_and_reduces_to_one_candidate() -> None:
    lm = _RecordingLM()
    strategy = _strategy(lm)

    proposal, next_strategy = strategy.reflect(
        {"component": "seed"},
        {"component": _records()},
        ["component"],
    )

    assert next_strategy is strategy
    assert proposal.new_texts == {"component": "final"}
    assert len(lm.batches) == 1
    assert len(lm.batches[0]) == 3
    assert len(lm.calls) == 1
    assert proposal.metadata["combee:component:mode"] == "map_reduce"
    assert proposal.metadata["combee:component:shard_sizes"] == [6, 6, 6]
    assert proposal.metadata["combee:component:map_call_count"] == 3
    assert proposal.metadata["combee:component:reduce_call_count"] == 1
    assert proposal.metadata["combee:total_lm_calls"] == 4
    assert len(proposal.metadata["combee:component:intermediate_proposal_digests"]) == 3


def test_same_seed_reproduces_augmented_shards() -> None:
    class ContentLM:
        def __init__(self) -> None:
            self.prompts = []

        def __call__(self, prompt):  # noqa: ANN001, ANN204
            self.prompts.append(prompt)
            return "```result```"

    first = ContentLM()
    second = ContentLM()
    _strategy(first, seed=19, batch=False).reflect(
        {"component": "seed"}, {"component": _records()}, ["component"]
    )
    _strategy(second, seed=19, batch=False).reflect(
        {"component": "seed"}, {"component": _records()}, ["component"]
    )

    assert first.prompts == second.prompts


def test_actual_map_prompts_preserve_configured_record_coverage() -> None:
    class ContentLM:
        def __init__(self) -> None:
            self.prompts = []

        def __call__(self, prompt):  # noqa: ANN001, ANN204
            self.prompts.append(prompt)
            return "```result```"

    lm = ContentLM()
    _strategy(lm, batch=False).reflect(
        {"component": "seed"}, {"component": _records()}, ["component"]
    )

    map_prompts = "\n".join(str(prompt) for prompt in lm.prompts[:3])
    for index in range(9):
        assert map_prompts.count(f"feedback-{index}") == 2


def test_batch_and_sequential_modes_return_the_same_logical_candidate() -> None:
    batch_lm = _RecordingLM()
    sequential_lm = _RecordingLM()

    batch, _ = _strategy(batch_lm, batch=True).reflect(
        {"component": "seed"}, {"component": _records()}, ["component"]
    )
    sequential, _ = _strategy(sequential_lm, batch=False).reflect(
        {"component": "seed"}, {"component": _records()}, ["component"]
    )

    assert batch.new_texts == sequential.new_texts == {"component": "final"}
    assert batch.metadata["combee:component:num_lm_calls"] == 4
    assert sequential.metadata["combee:component:num_lm_calls"] == 4


def test_small_minibatch_uses_one_standard_reflection_call() -> None:
    class SingleLM:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, prompt):  # noqa: ANN001, ANN204
            self.calls += 1
            return "```single```"

    lm = SingleLM()
    proposal, _ = _strategy(lm).reflect(
        {"component": "seed"},
        {"component": _records()[:3]},
        ["component"],
    )

    assert proposal.new_texts == {"component": "single"}
    assert proposal.metadata["combee:component:mode"] == "fallback_single_call"
    assert proposal.metadata["combee:total_lm_calls"] == 1
    assert lm.calls == 1


@pytest.mark.parametrize("failed_phase", ["map", "reduce"])
def test_failed_phase_never_publishes_a_partial_candidate(failed_phase: str) -> None:
    class FailingLM:
        def __call__(self, prompt):  # noqa: ANN001, ANN204
            if failed_phase == "reduce":
                raise RuntimeError("reduce failed")
            raise AssertionError("reduce must not run after a failed map")

        def batch_complete(self, messages):  # noqa: ANN001, ANN201
            if failed_phase == "map":
                raise RuntimeError("map failed")
            return ["```map```" for _ in messages]

    with pytest.raises(RuntimeError, match=failed_phase):
        _strategy(FailingLM(), batch=True).reflect(
            {"component": "seed"}, {"component": _records()}, ["component"]
        )


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"duplication_factor": 0}, ValueError),
        ({"duplication_factor": True}, ValueError),
        ({"batch_reflection": 1}, TypeError),
        ({"seed": True}, TypeError),
    ],
)
def test_combee_rejects_coerced_configuration(kwargs, error) -> None:
    options = {
        "reflection_prompt_template": build_reflection_template(
            objective="improve", background=None
        ),
        "duplication_factor": 2,
        "seed": 0,
        "batch_reflection": True,
    }
    options.update(kwargs)
    with pytest.raises(error):
        AlphaApolloComBEEReflectionLM(lambda prompt: "```ok```", **options)


def test_official_gepa_engine_uses_combee_map_reduce() -> None:
    from alphaapollo.learning.text_opt.optimizers.gepa import optimize_text

    best, extras = optimize_text(
        seed_text="seed prompt",
        trainset=[{"problem": f"train-{index}", "gold": "hidden"} for index in range(4)],
        valset=[{"problem": "val", "gold": "hidden"}],
        task_llm=_CandidateAwareTaskLLM(),
        reflection_llm=_ImprovingReflectionLLM(),
        score_fn=lambda inst, completion: (
            float(completion == "good"),
            "gold-free feedback",
        ),
        budget=Budget(
            task_calls=20,
            reflection_calls=3,
            verify_calls=20,
            wall_time_s=60,
            seed=11,
        ),
        steps=1,
        batch_size=4,
        optimizer_config={
            "reflection_strategy": "combee",
            "reflection_minibatch_size": 4,
            "combee": {"duplication_factor": 2, "batch_reflection": True},
        },
    )

    assert best == "improved prompt"
    assert extras["reflection_strategy"] == "combee"
    assert extras["calls"]["reflection"] == 3


def test_official_gepa_combee_budget_exhaustion_keeps_last_known_best() -> None:
    from alphaapollo.learning.text_opt.optimizers.gepa import optimize_text

    best, extras = optimize_text(
        seed_text="seed prompt",
        trainset=[{"problem": f"train-{index}", "gold": "hidden"} for index in range(4)],
        valset=[{"problem": "val", "gold": "hidden"}],
        task_llm=_CandidateAwareTaskLLM(),
        reflection_llm=_ImprovingReflectionLLM(),
        score_fn=lambda inst, completion: (
            float(completion == "good"),
            "gold-free feedback",
        ),
        budget=Budget(
            task_calls=20,
            reflection_calls=2,
            verify_calls=20,
            wall_time_s=60,
            seed=11,
        ),
        steps=1,
        batch_size=4,
        optimizer_config={
            "reflection_strategy": "combee",
            "reflection_minibatch_size": 4,
            "combee": {"duplication_factor": 2, "batch_reflection": True},
        },
    )

    assert best == "seed prompt"
    assert extras["stop_reason"].startswith("budget_exceeded")
    assert extras["calls"]["reflection"] == 2
