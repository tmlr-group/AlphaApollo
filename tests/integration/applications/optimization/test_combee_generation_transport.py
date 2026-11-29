"""Apollo generation transports satisfy ComBEE concurrency and persisted budget contracts."""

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


def _records() -> list[dict[str, object]]:
    return [{"id": index, "Feedback": f"feedback-{index}"} for index in range(9)]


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
