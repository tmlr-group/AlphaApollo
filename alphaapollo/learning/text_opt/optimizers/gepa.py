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

"""GEPA adapter over the official :func:`gepa.optimize_anything` API.

GEPA owns candidate selection, reflection, and Pareto search. AlphaApollo owns
the task-model seam, fitness, ground-truth boundary, and hard compute budget.
Only gold-free example references are handed to GEPA; the scorer resolves the
private source row inside this adapter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from alphaapollo.learning.text_opt.budget import (
    Budget,
    BudgetExceeded,
    Meter,
    MeteredLLM,
    MeteredTaskSampler,
)
from alphaapollo.learning.text_opt.fitness import (
    DataInst,
    ScoreFn,
    assert_no_ground_truth,
)
from alphaapollo.learning.text_opt.sampling import (
    MessageLLM,
    TaskSampler,
    UnscorableTaskSample,
    as_task_sampler,
)

_DEFAULT_OBJECTIVE = (
    "Improve the system prompt so the task model maximizes the provided "
    "per-example score on unseen questions."
)


class _GEPABudgetAbort(BaseException):
    """Escape GEPA's proposal-level ``except Exception`` budget swallowing."""

    def __init__(self, error: BudgetExceeded) -> None:
        super().__init__(str(error))
        self.error = error


def _candidate_text(candidate: str | dict[str, str]) -> str:
    if isinstance(candidate, str):
        return candidate
    if "current_candidate" in candidate:
        return str(candidate["current_candidate"])
    if len(candidate) == 1:
        return str(next(iter(candidate.values())))
    raise ValueError(f"GEPA returned an unsupported multi-parameter candidate: {sorted(candidate)}")


def _messages(prompt: str | list[dict[str, Any]]) -> list[dict[str, str]]:
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    messages: list[dict[str, str]] = []
    for message in prompt:
        messages.append(
            {
                "role": str(message.get("role", "user")),
                "content": str(message.get("content", "")),
            }
        )
    return messages


class _BestObserver:
    """Retain the last completed GEPA best if a hard AlphaApollo cap fires."""

    def __init__(self, seed_text: str) -> None:
        self.best_text = seed_text
        self.val_history: list[float] = []

    def on_valset_evaluated(self, event: dict[str, Any]) -> None:
        self.val_history.append(float(event["average_score"]))
        if event.get("is_best_program"):
            self.best_text = _candidate_text(event["candidate"])


def _score_one(
    *,
    candidate: str,
    inst: DataInst,
    task: MeteredTaskSampler,
    score_fn: ScoreFn,
    meter: Meter,
) -> tuple[float, dict[str, Any]]:
    # Do not spend a task completion that cannot be scored.
    meter.check("verify")
    try:
        completion = task.sample(candidate, str(inst["problem"])).completion
    except UnscorableTaskSample as exc:
        feedback = f"SAMPLE-INVALID: {exc.reason} (item not scored)"
        return 0.0, {
            "scores": {"fitness": 0.0},
            "Input": str(inst["problem"]),
            "Output": "",
            "Feedback": feedback,
            "trajectory_location": exc.trajectory_location,
        }
    meter.charge("verify")
    try:
        score, feedback = score_fn(inst, completion)
    except Exception as exc:  # noqa: BLE001 - isolate one bad example
        score = 0.0
        feedback = f"SCORING-ERROR: {type(exc).__name__} (item skipped)"
    assert_no_ground_truth(feedback, inst)
    meter.check_wall_time()
    return float(score), {
        "scores": {"fitness": float(score)},
        "Input": str(inst["problem"]),
        "Output": completion,
        "Feedback": feedback,
    }


def optimize_text(
    *,
    seed_text: str,
    trainset: list[DataInst],
    valset: list[DataInst],
    task_llm: TaskSampler | MessageLLM,
    reflection_llm: MessageLLM,
    score_fn: ScoreFn,
    budget: Budget | None = None,
    steps: int = 4,
    batch_size: int = 3,
    optimizer_config: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Optimize one system prompt with official GEPA under AlphaApollo caps."""
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if steps and not trainset:
        raise ValueError("trainset must not be empty when steps are requested")

    options = dict(optimizer_config or {})
    allowed = {
        "background",
        "cache_evaluation",
        "candidate_selection_strategy",
        "objective",
        "reflection_minibatch_size",
        "resume",
        "run_dir",
    }
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"unknown GEPA optimizer_config fields: {sorted(unknown)}")

    try:
        from gepa.optimize_anything import (
            EngineConfig,
            GEPAConfig,
            ReflectionConfig,
            optimize_anything,
        )
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".", 1)[0] == "gepa":
            raise ImportError(
                "GEPA optimizer requires the text-opt-gepa extra: pip install -e '.[text-opt-gepa]'"
            ) from exc
        raise

    budget = budget or Budget()
    run_dir: str | None = None
    if options.get("run_dir") is not None:
        raw_run_dir = str(options["run_dir"]).strip()
        if not raw_run_dir:
            raise ValueError("GEPA optimizer_config.run_dir must not be empty")
        run_path = Path(raw_run_dir).expanduser().resolve()
        if run_path.exists() and not run_path.is_dir():
            raise ValueError(f"GEPA optimizer_config.run_dir is not a directory: {run_path}")
        has_existing_artifacts = run_path.is_dir() and any(run_path.iterdir())
        if has_existing_artifacts and not bool(options.get("resume", False)):
            raise ValueError(
                f"GEPA run_dir is not empty and may contain resumable "
                f"optimizer artifacts: {run_path}. "
                "Use a fresh directory or set optimizer_config.resume=true."
            )
        run_dir = str(run_path)
    meter = Meter(budget)
    task = MeteredTaskSampler(as_task_sampler(task_llm), meter)
    reflection = MeteredLLM(reflection_llm, meter, "reflection")
    observer = _BestObserver(seed_text)

    private_rows: dict[str, DataInst] = {}

    def make_refs(rows: list[DataInst], split: str) -> list[dict[str, str]]:
        refs: list[dict[str, str]] = []
        for index, inst in enumerate(rows):
            ref_id = f"{split}:{index}"
            private_rows[ref_id] = inst
            # Never give GEPA the scorer-only ``gold`` field.
            refs.append({"_alphaapollo_id": ref_id, "problem": str(inst["problem"])})
        return refs

    train_refs = make_refs(trainset, "train")
    val_refs = make_refs(valset, "val")

    def evaluator(
        candidate: str | dict[str, str],
        example: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> tuple[float, dict[str, Any]]:
        del kwargs
        if example is None:
            raise ValueError("AlphaApollo GEPA evaluation requires an example")
        inst = private_rows[example["_alphaapollo_id"]]
        try:
            return _score_one(
                candidate=_candidate_text(candidate),
                inst=inst,
                task=task,
                score_fn=score_fn,
                meter=meter,
            )
        except BudgetExceeded as exc:
            raise _GEPABudgetAbort(exc) from exc

    def reflection_model(prompt: str | list[dict[str, Any]]) -> str:
        try:
            return reflection.propose(_messages(prompt))
        except BudgetExceeded as exc:
            raise _GEPABudgetAbort(exc) from exc

    engine = EngineConfig(
        run_dir=run_dir,
        seed=budget.seed,
        raise_on_exception=True,
        max_metric_calls=budget.verify_calls,
        max_candidate_proposals=steps,
        candidate_selection_strategy=options.get(
            "candidate_selection_strategy",
            "pareto",
        ),
        parallel=False,
        cache_evaluation=bool(options.get("cache_evaluation", False)),
    )
    reflection_config = ReflectionConfig(
        reflection_lm=reflection_model,
        reflection_minibatch_size=int(options.get("reflection_minibatch_size", batch_size)),
    )
    config = GEPAConfig(
        engine=engine,
        reflection=reflection_config,
        callbacks=[observer],
    )

    result: Any | None = None
    stop_reason = "steps_exhausted"
    best_text = seed_text
    try:
        result = optimize_anything(
            seed_candidate=seed_text,
            evaluator=evaluator,
            dataset=train_refs,
            valset=val_refs if val_refs else None,
            objective=str(options.get("objective", _DEFAULT_OBJECTIVE)),
            background=options.get("background"),
            config=config,
        )
        best_text = _candidate_text(result.best_candidate)
    except _GEPABudgetAbort as exc:
        stop_reason = f"budget_exceeded: {exc.error}"
        best_text = observer.best_text
    except BudgetExceeded as exc:
        stop_reason = f"budget_exceeded: {exc}"
        best_text = observer.best_text

    if result is not None:
        history = [float(score) for score in result.val_aggregate_scores]
        best_idx = int(result.best_idx)
        best_val = history[best_idx] if history else 0.0
        candidate_count = len(result.candidates)
        if meter.counts["verify"] >= budget.verify_calls and candidate_count - 1 < steps:
            stop_reason = f"budget_exceeded: verify budget exhausted ({budget.verify_calls})"
    else:
        history = list(observer.val_history)
        best_val = max(history, default=0.0)
        candidate_count = 1

    return best_text, {
        "backend": "gepa",
        "val_history": history,
        "best_val": best_val,
        "candidate_count": candidate_count,
        "batch_size": batch_size,
        "stop_reason": stop_reason,
        "calls": dict(meter.counts),
        "run_dir": run_dir,
        "trajectory_locations": list(task.trajectory_locations),
    }
