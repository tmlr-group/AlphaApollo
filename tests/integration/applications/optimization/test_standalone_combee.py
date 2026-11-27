"""Deterministic tests for AlphaHebe's GEPA ReflectionLM strategy."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("gepa")

from alphahebe.optimization.lifecycle.budget import ComputeBudget
from alphahebe.optimization.lifecycle.contracts.prompt import TaskSample
from alphahebe.optimization.methods.text.gepa.reflection.combee import (
    AlphaHebeComBEEReflectionLM,
    build_reflection_template,
    contextualize_reflection_template,
)

from alphaapollo.integrations.hebe.generation_sampling import GenerationMessageLLM
from alphaapollo.reasoning.agents.model import (
    BATCH_EXECUTION_CLIENT_CONCURRENT,
    POLICY_SOURCE_REMOTE_ENGINE,
    BackendCapabilities,
    OpenAICompatibleGenerationBackend,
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
    return AlphaHebeComBEEReflectionLM(
        lm,
        reflection_prompt_template=build_reflection_template(
            objective="improve",
            background="preserve constraints",
        ),
        duplication_factor=2,
        seed=seed,
        batch_reflection=batch,
    )


def test_custom_map_templates_retain_objective_and_background() -> None:
    template = contextualize_reflection_template(
        {
            "solver": "Current: <curr_param>\nFeedback: <side_info>",
            "judge": "Judge: <curr_param>\nEvidence: <side_info>",
        },
        objective="maximize verified quality",
        background="do not expose gold",
    )

    assert isinstance(template, dict)
    assert set(template) == {"solver", "judge"}
    for body in template.values():
        assert "maximize verified quality" in body
        assert "do not expose gold" in body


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
    assert len(proposal.metadata["combee:component:map_prompt_digests"]) == 3
    assert len(proposal.metadata["combee:component:map_output_digests"]) == 3
    assert "level1_prompts" not in repr(proposal.metadata)
    assert "level1_outputs" not in repr(proposal.metadata)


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


def test_failed_adaptive_trial_is_reported_to_controller() -> None:
    class FailingLM:
        def batch_complete(self, messages):  # noqa: ANN001, ANN201, ARG002
            raise TimeoutError("map timed out")

        def __call__(self, prompt):  # noqa: ANN001, ANN204, ARG002
            raise AssertionError("Map should use the batch transport")

    class Controller:
        config = SimpleNamespace(mode="adaptive")

        def __init__(self) -> None:
            self.failures: list[dict[str, object]] = []

        def record_failure(self, **failure):  # noqa: ANN003, ANN201
            self.failures.append(failure)

    controller = Controller()
    strategy = AlphaHebeComBEEReflectionLM(
        FailingLM(),
        reflection_prompt_template=build_reflection_template(
            objective="improve",
            background=None,
        ),
        duplication_factor=2,
        seed=7,
        batch_reflection=True,
        batch_controller=controller,
        trainset_size=9,
    )

    with pytest.raises(TimeoutError, match="map timed out"):
        strategy.reflect(
            {"component": "seed"},
            {"component": _records()},
            ["component"],
        )

    assert controller.failures == [
        {
            "batch_size": 9,
            "trainset_size": 9,
            "phase": "map",
            "transport_mode": "sequential",
            "error_type": "TimeoutError",
        }
    ]


def test_reflect_many_uses_two_waves_across_jobs() -> None:
    class WaveLM:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def __call__(self, prompt):  # noqa: ANN001, ANN204, ARG002
            return "```single```"

        def batch_complete(self, messages):  # noqa: ANN001, ANN201
            batch = list(messages)
            self.batch_sizes.append(len(batch))
            wave = len(self.batch_sizes)
            return [f"```wave-{wave}-{index}```" for index in range(len(batch))]

    lm = WaveLM()
    results = _strategy(lm).reflect_many(
        [
            ({"component": "seed-a"}, {"component": _records()[:4]}, ["component"]),
            ({"component": "seed-b"}, {"component": _records()[:4]}, ["component"]),
        ]
    )

    assert lm.batch_sizes == [4, 2]
    assert [proposal.metadata["combee:total_lm_calls"] for proposal, _ in results] == [3, 3]
    assert [proposal.new_texts["component"] for proposal, _ in results] == [
        "wave-2-0",
        "wave-2-1",
    ]


def test_reduce_retry_reuses_completed_map_calls_and_restores_rng() -> None:
    class FailsFirstReduce:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []
            self.map_messages: list[list[dict[str, object]]] | None = None

        def __call__(self, prompt):  # noqa: ANN001, ANN204, ARG002
            return "```single```"

        def batch_complete(self, messages):  # noqa: ANN001, ANN201
            batch = list(messages)
            self.batch_sizes.append(len(batch))
            if len(batch) == 4:
                self.map_messages = batch
                return [f"```map-{index}```" for index in range(4)]
            if self.batch_sizes == [4, 2]:
                raise RuntimeError("reduce failed")
            return [f"```final-{index}```" for index in range(len(batch))]

    jobs = [
        ({"component": "seed-a"}, {"component": _records()[:4]}, ["component"]),
        ({"component": "seed-b"}, {"component": _records()[:4]}, ["component"]),
    ]
    lm = FailsFirstReduce()
    strategy = _strategy(lm)

    with pytest.raises(RuntimeError, match="reduce failed"):
        strategy.reflect_many(jobs)
    results = strategy.reflect_many(jobs)

    assert lm.batch_sizes == [4, 2, 2]
    assert all(proposal.metadata["combee:cache_hits"] == 4 for proposal, _ in results)
    assert [proposal.new_texts["component"] for proposal, _ in results] == [
        "final-0",
        "final-1",
    ]


def test_failed_retry_leaves_rng_at_same_state_as_one_successful_attempt() -> None:
    class LM:
        def __init__(self, *, fail_once: bool) -> None:
            self.fail_once = fail_once
            self.map_batches: list[list[list[dict[str, object]]]] = []

        def __call__(self, prompt):  # noqa: ANN001, ANN204, ARG002
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("reduce failed")
            return "```final```"

        def batch_complete(self, messages):  # noqa: ANN001, ANN201
            batch = list(messages)
            self.map_batches.append(batch)
            return ["```map```" for _ in batch]

    first_job = ({"component": "seed-a"}, {"component": _records()}, ["component"])
    second_job = ({"component": "seed-b"}, {"component": _records()}, ["component"])
    retry_lm = LM(fail_once=True)
    retry_strategy = _strategy(retry_lm)
    with pytest.raises(RuntimeError, match="reduce failed"):
        retry_strategy.reflect_many([first_job])
    retry_strategy.reflect_many([first_job])
    retry_strategy.reflect_many([second_job])

    control_lm = LM(fail_once=False)
    control_strategy = _strategy(control_lm)
    control_strategy.reflect_many([first_job])
    control_strategy.reflect_many([second_job])

    assert len(retry_lm.map_batches) == len(control_lm.map_batches) == 2
    assert retry_lm.map_batches == control_lm.map_batches


def test_prompt_fingerprint_prevents_reuse_after_template_change() -> None:
    class FailsReduce:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def __call__(self, prompt):  # noqa: ANN001, ANN204, ARG002
            raise RuntimeError("reduce failed")

        def batch_complete(self, messages):  # noqa: ANN001, ANN201
            batch = list(messages)
            self.batch_sizes.append(len(batch))
            return [f"```map-{index}```" for index in range(len(batch))]

    lm = FailsReduce()
    strategy = _strategy(lm)
    job = ({"component": "seed"}, {"component": _records()}, ["component"])
    with pytest.raises(RuntimeError, match="reduce failed"):
        strategy.reflect_many([job])

    strategy._reflection_prompt_template = build_reflection_template(  # noqa: SLF001
        objective="different objective",
        background="preserve constraints",
    )
    with pytest.raises(RuntimeError, match="reduce failed"):
        strategy.reflect_many([job])

    assert lm.batch_sizes == [3, 3]


def test_require_concurrent_transport_fails_closed() -> None:
    strategy = AlphaHebeComBEEReflectionLM(
        _RecordingLM(),
        reflection_prompt_template=build_reflection_template(
            objective="improve",
            background=None,
        ),
        duplication_factor=2,
        seed=0,
        batch_reflection=True,
        require_concurrent_transport=True,
    )
    with pytest.raises(RuntimeError, match="declares sequential"):
        strategy.reflect(
            {"component": "seed"},
            {"component": _records()},
            ["component"],
        )


def test_require_concurrent_transport_accepts_truthful_capability() -> None:
    lm = _RecordingLM()
    lm.capabilities = BackendCapabilities(
        token_native=False,
        logprobs=False,
        tool_calls=False,
        policy_source=POLICY_SOURCE_REMOTE_ENGINE,
        batch_execution=BATCH_EXECUTION_CLIENT_CONCURRENT,
        max_concurrency=2,
    )
    proposal, _ = AlphaHebeComBEEReflectionLM(
        lm,
        reflection_prompt_template=build_reflection_template(
            objective="improve",
            background=None,
        ),
        duplication_factor=2,
        seed=0,
        batch_reflection=True,
        require_concurrent_transport=True,
    ).reflect(
        {"component": "seed"},
        {"component": _records()},
        ["component"],
    )
    assert proposal.metadata["combee:transport"] == BATCH_EXECUTION_CLIENT_CONCURRENT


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
        AlphaHebeComBEEReflectionLM(lambda prompt: "```ok```", **options)


def test_official_gepa_engine_uses_combee_map_reduce() -> None:
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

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
        budget=ComputeBudget(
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
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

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
        budget=ComputeBudget(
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


def test_end_to_end_n16_has_real_map_overlap_budget_and_reloadable_state(tmp_path) -> None:
    response = SimpleNamespace(
        id="fake-response",
        model="reflection-model",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="```improved prompt```",
                    reasoning_content=None,
                    tool_calls=None,
                ),
                finish_reason="stop",
            )
        ],
        usage=None,
    )

    class DelayedCompletions:
        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.map_barrier = threading.Barrier(4)
            self.call_count = 0
            self.active = 0
            self.max_active = 0

        def create(self, **kwargs):  # noqa: ANN003, ANN201, ARG002
            with self.lock:
                call_index = self.call_count
                self.call_count += 1
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            try:
                # The first four calls are the Map wave. Synchronizing them
                # proves actual four-way overlap without scheduler-dependent
                # sleep races; the fifth Reduce call does not enter the barrier.
                if call_index < 4:
                    self.map_barrier.wait(timeout=2)
                time.sleep(0.02)
                return response
            finally:
                with self.lock:
                    self.active -= 1

    completions = DelayedCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    backend = OpenAICompatibleGenerationBackend(
        base_url="http://fake/v1",
        client_factory=lambda **_: client,
        max_concurrency=4,
    )
    reflection = GenerationMessageLLM(
        backend,
        model="reflection-model",
        temperature=0.0,
        max_tokens=128,
    )

    class RecordingTaskSampler:
        def __init__(self) -> None:
            self.problems: list[str] = []

        def sample(self, system_prompt: str, problem: str) -> TaskSample:  # noqa: ARG002
            self.problems.append(problem)
            return TaskSample(completion="valid")

    task = RecordingTaskSampler()
    run_dir = tmp_path / "run"
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    _, extras = optimize_text(
        seed_text="seed",
        trainset=[{"problem": f"independent-{index}", "gold": "hidden"} for index in range(16)],
        valset=[{"problem": "validation", "gold": "hidden"}],
        task_llm=task,
        reflection_llm=reflection,
        score_fn=lambda inst, completion: (1.0, "deterministic feedback"),
        budget=ComputeBudget(
            task_calls=80,
            reflection_calls=5,
            verify_calls=80,
            wall_time_s=60,
            seed=23,
        ),
        steps=1,
        batch_size=16,
        optimizer_config={
            "reflection_strategy": "combee",
            "reflection_minibatch_size": 16,
            "run_dir": run_dir,
            "combee": {
                "duplication_factor": 2,
                "batch_reflection": True,
                "require_concurrent_transport": True,
                "batch_controller": {
                    "mode": "adaptive",
                    "candidate_sizes": [16],
                },
            },
        },
        run_identity={"test": "n16-concurrent-combee"},
    )

    diagnostics = extras["combee"]["last_reflection_diagnostics"][0]
    controller = extras["combee"]["batch_controller"]
    assert diagnostics["combee:current_candidate:k"] == 4
    assert diagnostics["combee:current_candidate:map_call_count"] == 4
    assert diagnostics["combee:current_candidate:reduce_call_count"] == 1
    assert diagnostics["combee:current_candidate:original_example_count"] == 16
    assert len(diagnostics["combee:current_candidate:original_record_digests"]) == 16
    assert diagnostics["combee:transport"] == BATCH_EXECUTION_CLIENT_CONCURRENT
    assert completions.max_active == 4
    assert controller["observations"][0]["observed_concurrency"] == 4
    assert controller["selected_size"] == 16
    assert extras["calls"]["reflection"] == 5
    assert extras["call_accounting"]["outcomes"]["reflection"]["completed"] == 5
    assert len({problem for problem in task.problems if problem.startswith("independent-")}) == 16
    persisted = json.loads(
        (run_dir / "alphahebe_combee_controller.json").read_text(encoding="utf-8")
    )
    assert persisted["selected_size"] == 16
