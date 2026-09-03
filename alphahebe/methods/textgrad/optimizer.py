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

"""TextGrad text optimizer (F2) — adapter over the pip ``textgrad`` library (==0.1.8).

Zero textgrad edits: the reflective gradient machinery (textual backward pass +
TGD mutation) is owned by the library. This module contributes exactly the two
pieces textgrad leaves open, wired to AlphaHebe ports, plus the outer loop and
budget enforcement that TextGrad does not provide.

Locked adapter contract (Xiao review #111.5):
  - prompt/messages : each problem is a non-trainable TextGrad variable and the
                      harness is the trainable system-prompt variable of a
                      ``BlackboxLLM``. The raw completion therefore retains the
                      upstream prompt -> question -> response graph.
  - fitness feedback: ``PromptScorer -> (score, feedback)``; ``feedback`` is already
                      gold-free (fitness.redact) and re-checked with
                      ``assert_no_ground_truth`` before it enters the loss text a
                      reflection prompt reads.
  - batch/backward  : build one loss per QA example, aggregate with ``tg.sum``,
                      then backpropagate through response to the shared harness,
                      matching TextGrad's prompt-optimization implementation.
  - per-example fail: a scoring error marks that item 0.0 and continues; one
                      item never aborts the batch.
  - keep-best/roll  : TGD is greedy with no validation gate, so ``optimize_text``
                      re-scores each step on ``valset`` and reverts regressions.

ComputeBudget (fitness.budget): the two seams are metered, so a run stops at its
``task_calls`` / ``reflection_calls`` / ``verify_calls`` / wall-time cap rather
than running unbounded (Xiao review #111.3).
"""

from __future__ import annotations

import random
import statistics
import threading
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import textgrad as tg
from textgrad.autograd import StringBasedFunction
from textgrad.engine.base import EngineLM
from textgrad.optimizer import TextualGradientDescent

from alphahebe.search.compute import (
    ComputeBudget,
    ComputeBudgetExceeded,
    ComputeMeter,
)
from alphahebe.search.prompt.metering import MeteredLLM, MeteredTaskSampler
from alphahebe.search.prompt.sampling import (
    TaskSampler,
    UnscorableTaskSample,
    as_task_sampler,
)
from alphahebe.search.prompt.scoring import PromptExample, PromptScorer, validate_score_result
from alphahebe.search.sampling import MessageLLM

_BACKWARD_ENGINE_LOCK = threading.Lock()


class _ReflectionEngine(EngineLM):
    """EngineLM shim over the lightweight reflection model seam."""

    def __init__(self, llm: MessageLLM) -> None:
        self._llm = llm
        self.model_string = "alphahebe-reflection-llm"

    def generate(self, prompt: str, system_prompt: str | None = None, **kwargs: Any) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": str(prompt)})
        return self._llm.propose(messages)

    def __call__(self, prompt: str, **kwargs: Any) -> str:
        return self.generate(prompt, **kwargs)


class _TaskSamplerEngine(EngineLM):
    """TextGrad engine that evaluates candidates through the injected sampler."""

    def __init__(self, sampler: MeteredTaskSampler, *, before_generate: Callable[[], None]) -> None:
        self._sampler = sampler
        self._before_generate = before_generate
        self.model_string = "alphahebe-agent-runtime"

    def generate(self, prompt: str, system_prompt: str | None = None, **kwargs: Any) -> str:
        del kwargs
        self._before_generate()
        return self._sampler.sample(system_prompt or "", str(prompt)).completion

    def __call__(self, prompt: str, **kwargs: Any) -> str:
        return self.generate(prompt, **kwargs)


def _score_completion(
    score_fn: PromptScorer, meter: ComputeMeter, inst: PromptExample, completion: str
) -> tuple[float, str]:
    """Score an existing completion with isolation and gold-free feedback."""
    meter.charge("verify")
    try:
        score, feedback = score_fn(inst, completion)
    except Exception as exc:  # noqa: BLE001 - per-example isolation by design
        score = 0.0
        feedback = f"SCORING-ERROR: {type(exc).__name__} (item skipped)"
    meter.check_wall_time()
    return validate_score_result(score, feedback, inst)


def _score_one(
    task: MeteredTaskSampler,
    score_fn: PromptScorer,
    meter: ComputeMeter,
    prompt_text: str,
    inst: PromptExample,
) -> tuple[float, str]:
    """One (completion, score) with per-example isolation; charges verify."""
    # Preflight the verify budget before spending a task-model completion. The
    # actual charge remains adjacent to score_fn so counts reflect evaluations.
    meter.check("verify")
    try:
        completion = task.sample(prompt_text, str(inst["problem"])).completion
    except UnscorableTaskSample as exc:
        return 0.0, f"SAMPLE-INVALID: {exc.reason} (item not scored)"
    return _score_completion(score_fn, meter, inst, completion)


def _mean_val(
    task: MeteredTaskSampler,
    score_fn: PromptScorer,
    meter: ComputeMeter,
    prompt_text: str,
    valset: list[PromptExample],
) -> float:
    scores = [_score_one(task, score_fn, meter, prompt_text, inst)[0] for inst in valset]
    return statistics.fmean(scores) if scores else 0.0


def _iter_minibatches(
    trainset: list[PromptExample], batch_size: int, rng: random.Random
) -> Iterator[list[PromptExample]]:
    """Yield shuffled TextGrad minibatches, reshuffling at each epoch."""
    order = list(range(len(trainset)))
    while True:
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            yield [trainset[index] for index in order[start : start + batch_size]]


def optimize_text(
    *,
    seed_text: str,
    trainset: list[PromptExample],
    valset: list[PromptExample],
    task_llm: TaskSampler | MessageLLM,
    reflection_llm: MessageLLM,
    score_fn: PromptScorer,
    budget: ComputeBudget | None = None,
    steps: int = 4,
    batch_size: int = 3,
    role_description: str = "agent harness system prompt",
    optimizer_config: dict[str, Any] | None = None,
    run_identity: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Greedy TGD with our keep-best outer loop under an enforced budget.

    Returns ``(best_text, extras)`` where ``extras`` carries the val history, the
    stop reason, and the metered call counts.
    """
    del run_identity
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError("steps must be an integer")
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if steps and not trainset:
        raise ValueError("trainset must not be empty when steps are requested")
    if optimizer_config is not None and not isinstance(optimizer_config, Mapping):
        raise TypeError("TextGrad optimizer_config must be a mapping")
    options = dict(optimizer_config or {})
    unknown = set(options) - {"role_description"}
    if unknown:
        raise ValueError(f"unknown TextGrad optimizer_config fields: {sorted(unknown)}")
    role_description = options.get("role_description", role_description)
    if not isinstance(role_description, str) or not role_description.strip():
        raise TypeError("TextGrad role_description must be a non-empty string")

    budget = budget or ComputeBudget()
    rng = random.Random(budget.seed)
    meter = ComputeMeter(budget)
    task = MeteredTaskSampler(as_task_sampler(task_llm), meter)
    reflect = MeteredLLM(reflection_llm, meter, "reflection")

    reflect_engine = _ReflectionEngine(reflect)
    # Preserve the existing guarantee that an exhausted verify budget prevents
    # spending the corresponding task-model call.
    task_engine = _TaskSamplerEngine(task, before_generate=lambda: meter.check("verify"))
    harness = tg.Variable(seed_text, requires_grad=True, role_description=role_description)
    model = tg.BlackboxLLM(engine=task_engine, system_prompt=harness)
    optimizer = TextualGradientDescent(parameters=[harness], engine=reflect_engine)
    batches = _iter_minibatches(trainset, batch_size, rng) if steps else None

    best_text = seed_text
    best_val = 0.0
    history: list[float] = []
    stop = "steps_exhausted"
    _BACKWARD_ENGINE_LOCK.acquire()
    singleton = tg.SingletonBackwardEngine()
    previous_engine = singleton.get_engine()
    try:
        tg.set_backward_engine(reflect_engine, override=True)
        best_val = _mean_val(task, score_fn, meter, seed_text, valset)
        history.append(best_val)
        for _ in range(steps):
            optimizer.zero_grad()
            losses = []
            assert batches is not None
            for inst in next(batches):
                question = tg.Variable(
                    str(inst["problem"]),
                    requires_grad=False,
                    role_description="question to the task language model",
                )
                try:
                    response = model(question)
                except UnscorableTaskSample:
                    continue

                def run_and_score(
                    question: Any,
                    prediction: Any,
                    *,
                    _inst: PromptExample = inst,
                ) -> str:
                    # ``question`` is intentionally an input even though the
                    # scorer already has ``_inst``: StringBasedFunction includes
                    # every input in its backward context, so the critic sees the
                    # same question and response pair that the task model saw.
                    del question
                    completion = (
                        prediction.value if hasattr(prediction, "value") else str(prediction)
                    )
                    score, feedback = _score_completion(score_fn, meter, _inst, completion)
                    return f"score={score}: {feedback}"

                loss_fn = StringBasedFunction(
                    fn=run_and_score,
                    function_purpose=(
                        "evaluate one QA response and report a higher-is-better "
                        "score with gold-free feedback"
                    ),
                )
                losses.append(loss_fn(inputs={"question": question, "prediction": response}))

            if losses:
                total_loss = tg.sum(losses)
                total_loss.backward()
                optimizer.step()
            val = _mean_val(task, score_fn, meter, harness.value, valset)
            if val >= best_val:
                best_val, best_text = val, harness.value
            else:
                harness.set_value(best_text)  # revert: TGD has no rollback of its own
                val = best_val
            history.append(val)
    except ComputeBudgetExceeded as exc:
        stop = f"budget_exceeded: {exc}"
    finally:
        try:
            singleton.set_engine(previous_engine, override=True)
        finally:
            _BACKWARD_ENGINE_LOCK.release()

    extras = {
        "val_history": history,
        "best_val": best_val,
        "batch_size": batch_size,
        "stop_reason": stop,
        "calls": dict(meter.counts),
        "call_accounting": meter.audit(),
        "trajectory_locations": list(task.trajectory_locations),
    }
    return best_text, extras
