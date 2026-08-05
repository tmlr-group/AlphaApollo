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

"""SkillOpt adapter over official ``ReflACTTrainer.train``.

The official full-rewrite ReflACT pipeline owns reflection, update, validation,
and keep-best behavior. Its optimizer-model call is temporarily bridged to the
injected AlphaApollo task sampler and reflection model so budgets and Qwen thinking
configuration remain authoritative.
"""

from __future__ import annotations

import importlib
import json
import math
import random
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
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

_BRIDGE_LOCK = threading.Lock()
_PROMPT_DIR = Path(__file__).resolve().parent.parent / "assets" / "skillopt"


class _SkillOptBudgetAbort(BaseException):
    """Escape SkillOpt's per-stage ``except Exception`` budget swallowing."""

    def __init__(self, error: BudgetExceeded) -> None:
        super().__init__(str(error))
        self.error = error


def _load_packaging_fallback_prompt(name: str) -> str:
    """Load an exact upstream prompt omitted by SkillOpt 0.2.0 wheels."""
    path = _PROMPT_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"no packaged SkillOpt prompt fallback for {name!r}")
    return path.read_text(encoding="utf-8")


@contextmanager
def _bridge_optimizer_model(
    reflection: MeteredLLM,
) -> Iterator[None]:
    """Route official SkillOpt analyst/merge calls through ``reflection``."""
    reflect_module = importlib.import_module("skillopt.gradient.reflect")
    aggregate_module = importlib.import_module("skillopt.gradient.aggregate")
    original_chat = {
        reflect_module: reflect_module.chat_optimizer,
        aggregate_module: aggregate_module.chat_optimizer,
    }
    original_load_prompt = {
        module: module.load_prompt
        for module in (reflect_module, aggregate_module)
        if hasattr(module, "load_prompt")
    }

    def chat_optimizer(
        *,
        system: str,
        user: str,
        **kwargs: Any,
    ) -> tuple[str, dict[str, Any]]:
        del kwargs
        try:
            response = reflection.propose(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ]
            )
        except BudgetExceeded as exc:
            # SkillOpt intentionally catches ordinary model exceptions and
            # falls back. A run-level AlphaApollo cap must not be downgraded to
            # an optimizer fallback, so carry it through a private BaseException
            # and translate it back at the adapter boundary.
            raise _SkillOptBudgetAbort(exc) from exc
        return response, {}

    def prompt_loader(original: Any) -> Any:
        def load_prompt(name: str, *args: Any, **kwargs: Any) -> str:
            try:
                return original(name, *args, **kwargs)
            except FileNotFoundError:
                return _load_packaging_fallback_prompt(name)

        return load_prompt

    for module in original_chat:
        module.chat_optimizer = chat_optimizer
    for module, original in original_load_prompt.items():
        module.load_prompt = prompt_loader(original)
    try:
        yield
    finally:
        for module, original in original_chat.items():
            module.chat_optimizer = original
        for module, original in original_load_prompt.items():
            module.load_prompt = original


def _score_completion(
    score_fn: ScoreFn,
    meter: Meter,
    inst: DataInst,
    completion: str,
) -> tuple[float, str]:
    meter.charge("verify")
    try:
        score, feedback = score_fn(inst, completion)
    except Exception as exc:  # noqa: BLE001 - isolate one bad example
        return 0.0, f"SCORING-ERROR: {type(exc).__name__} (item skipped)"
    score = float(score)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(
            "SkillOpt requires ScoreFn values in [0, 1]; "
            f"got {score!r}. Normalize the score instead of silently clipping it."
        )
    assert_no_ground_truth(feedback, inst)
    meter.check_wall_time()
    return score, feedback


def _run(
    *,
    out_root: Path,
    seed_text: str,
    trainset: list[DataInst],
    valset: list[DataInst],
    task_llm: TaskSampler | MessageLLM,
    reflection_llm: MessageLLM,
    score_fn: ScoreFn,
    budget: Budget,
    steps: int,
    batch_size: int,
) -> tuple[str, dict[str, Any], Meter, str]:
    try:
        from skillopt.datasets.base import BaseDataLoader, BatchSpec
        from skillopt.engine.trainer import ReflACTTrainer
        from skillopt.envs.base import EnvAdapter
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".", 1)[0] == "skillopt":
            raise ImportError(
                "SkillOpt optimizer requires the text-opt-skillopt extra: "
                "pip install -e '.[text-opt-skillopt]'"
            ) from exc
        raise

    meter = Meter(budget)
    task = MeteredTaskSampler(as_task_sampler(task_llm), meter)
    reflection = MeteredLLM(reflection_llm, meter, "reflection")
    virtual_train_size = max(batch_size, steps * batch_size)

    class Loader(BaseDataLoader):
        def get_train_size(self) -> int:
            # ReflACT derives steps as ceil(train_size / batch_size). A virtual
            # schedule maps the unified ``steps`` knob one-to-one.
            return virtual_train_size

        def build_train_batch(
            self,
            batch_size: int,
            seed: int,
            **kwargs: Any,
        ) -> Any:
            del kwargs
            rng = random.Random(seed)
            indices = list(range(len(trainset)))
            rng.shuffle(indices)
            selected = indices[: min(batch_size, len(indices))]
            payload = [("train", index, trainset[index]) for index in selected]
            return BatchSpec(
                phase="train",
                split="train",
                seed=seed,
                batch_size=len(payload),
                payload=payload,
            )

        def build_eval_batch(
            self,
            env_num: int,
            split: str,
            seed: int,
            **kwargs: Any,
        ) -> Any:
            del kwargs
            rng = random.Random(seed)
            indices = list(range(len(valset)))
            rng.shuffle(indices)
            count = min(max(env_num, 0), len(indices))
            selected = indices[:count]
            payload = [("val", index, valset[index]) for index in selected]
            return BatchSpec(
                phase="eval",
                split=split,
                seed=seed,
                batch_size=len(payload),
                payload=payload,
            )

    loader = Loader()

    class Adapter(EnvAdapter):
        analyst_workers = 1
        failure_only = False
        minibatch_size = batch_size
        edit_budget = 1

        def get_dataloader(self) -> Any:
            return loader

        def requires_ray(self) -> bool:
            return False

        def build_env_from_batch(self, batch: Any, **kwargs: Any) -> list[Any]:
            del kwargs
            return list(batch.payload or [])

        def build_train_env(
            self,
            batch_size: int,
            seed: int,
            **kwargs: Any,
        ) -> list[Any]:
            return self.build_env_from_batch(loader.build_train_batch(batch_size, seed, **kwargs))

        def build_eval_env(
            self,
            env_num: int,
            split: str,
            seed: int,
            **kwargs: Any,
        ) -> list[Any]:
            return self.build_env_from_batch(
                loader.build_eval_batch(env_num, split, seed, **kwargs)
            )

        def rollout(
            self,
            env_manager: list[tuple[str, int, DataInst]],
            skill_content: str,
            out_dir: str,
            **kwargs: Any,
        ) -> list[dict[str, Any]]:
            del kwargs
            results: list[dict[str, Any]] = []
            for split, index, inst in env_manager:
                meter.check("verify")
                try:
                    completion = task.sample(
                        skill_content,
                        str(inst["problem"]),
                    ).completion
                except UnscorableTaskSample as exc:
                    completion = ""
                    score = 0.0
                    feedback = f"SAMPLE-INVALID: {exc.reason} (item not scored)"
                else:
                    score, feedback = _score_completion(
                        score_fn,
                        meter,
                        inst,
                        completion,
                    )
                item_id = f"{split}-{index}"
                prediction_dir = Path(out_dir) / "predictions" / item_id
                prediction_dir.mkdir(parents=True, exist_ok=True)
                conversation = [
                    {"role": "user", "content": str(inst["problem"])},
                    {"role": "assistant", "content": completion},
                    {
                        "role": "system",
                        "content": f"score={score}: {feedback}",
                    },
                ]
                (prediction_dir / "conversation.json").write_text(
                    json.dumps(conversation, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                results.append(
                    {
                        "id": item_id,
                        # SkillOpt explicitly supports continuous hard rewards
                        # in [0, 1]; keep the scorer value exact for its gate.
                        "hard": score,
                        "soft": score,
                        "n_turns": 1,
                        "fail_reason": "" if score >= 1.0 else feedback,
                        "task_type": "text_qa",
                        "task_description": str(inst["problem"]),
                        "predicted_answer": completion,
                        "question": str(inst["problem"]),
                        "target_system_prompt": skill_content,
                        "target_user_prompt": str(inst["problem"]),
                    }
                )
            return results

        def get_task_types(self) -> list[str]:
            return ["text_qa"]

    out_root.mkdir(parents=True, exist_ok=True)
    seed_path = out_root / "initial_skill.md"
    seed_path.write_text(seed_text, encoding="utf-8")
    cfg: dict[str, Any] = {
        "out_root": str(out_root),
        "skill_init": str(seed_path),
        "env": "alphaapollo_text_opt",
        "model_backend": "azure_openai",
        "optimizer_backend": "openai_chat",
        "target_backend": "openai_chat",
        "optimizer_model": "alphaapollo-reflection-session-llm",
        "target_model": "alphaapollo-task-session-llm",
        "reasoning_effort": "",
        "rewrite_reasoning_effort": "",
        "rewrite_max_completion_tokens": budget.max_tokens,
        "num_epochs": 1 if steps else 0,
        "train_size": virtual_train_size,
        "batch_size": batch_size,
        "accumulation": 1,
        "seed": budget.seed,
        "minibatch_size": batch_size,
        "merge_batch_size": batch_size,
        "analyst_workers": 1,
        "max_analyst_rounds": 1,
        "failure_only": False,
        "edit_budget": 1,
        "min_edit_budget": 1,
        "lr_scheduler": "constant",
        "lr_control_mode": "none",
        "skill_update_mode": "full_rewrite_minibatch",
        "use_slow_update": False,
        "slow_update_samples": 0,
        "slow_update_gate_with_selection": False,
        "longitudinal_pair_policy": "mixed",
        "use_meta_skill": False,
        "use_skill_aware_reflection": False,
        "skill_aware_appendix_source": "failure_only",
        "skill_aware_consolidate_threshold": 0,
        "use_gate": True,
        "gate_metric": "hard",
        "gate_mixed_weight": 0.5,
        "sel_env_num": len(valset),
        "test_env_num": 0,
        "eval_test": False,
    }

    summary: dict[str, Any] = {}
    stop_reason = "steps_exhausted"
    adapter = Adapter()
    try:
        with _BRIDGE_LOCK, _bridge_optimizer_model(reflection):
            summary = ReflACTTrainer(cfg, adapter).train()
    except _SkillOptBudgetAbort as exc:
        stop_reason = f"budget_exceeded: {exc.error}"
    except BudgetExceeded as exc:
        stop_reason = f"budget_exceeded: {exc}"

    best_path = out_root / "best_skill.md"
    best_text = best_path.read_text(encoding="utf-8") if best_path.exists() else seed_text
    summary["alphaapollo_trajectory_locations"] = list(task.trajectory_locations)
    return best_text, summary, meter, stop_reason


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
    """Optimize one skill/system prompt with official SkillOpt ReflACT."""
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if steps and not trainset:
        raise ValueError("trainset must not be empty when steps are requested")

    options = dict(optimizer_config or {})
    unknown = set(options) - {"resume", "run_dir"}
    if unknown:
        raise ValueError(f"unknown SkillOpt optimizer_config fields: {sorted(unknown)}")
    budget = budget or Budget()
    configured_run_dir = options.get("run_dir")
    persisted_run_dir: str | None = None

    if configured_run_dir is not None:
        raw_run_dir = str(configured_run_dir).strip()
        if not raw_run_dir:
            raise ValueError("SkillOpt optimizer_config.run_dir must not be empty")
        out_root = Path(raw_run_dir).expanduser().resolve()
        if out_root.exists() and not out_root.is_dir():
            raise ValueError(f"SkillOpt optimizer_config.run_dir is not a directory: {out_root}")
        has_existing_artifacts = out_root.is_dir() and any(out_root.iterdir())
        if has_existing_artifacts and not bool(options.get("resume", False)):
            raise ValueError(
                f"SkillOpt run_dir is not empty and may contain resumable "
                f"optimizer artifacts: {out_root}. "
                "Use a fresh directory or set optimizer_config.resume=true."
            )
        persisted_run_dir = str(out_root)
        best_text, summary, meter, stop_reason = _run(
            out_root=out_root,
            seed_text=seed_text,
            trainset=trainset,
            valset=valset,
            task_llm=task_llm,
            reflection_llm=reflection_llm,
            score_fn=score_fn,
            budget=budget,
            steps=steps,
            batch_size=batch_size,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="alphaapollo-skillopt-") as tmp:
            best_text, summary, meter, stop_reason = _run(
                out_root=Path(tmp),
                seed_text=seed_text,
                trainset=trainset,
                valset=valset,
                task_llm=task_llm,
                reflection_llm=reflection_llm,
                score_fn=score_fn,
                budget=budget,
                steps=steps,
                batch_size=batch_size,
            )

    baseline = summary.get("baseline_selection_hard")
    best_val = float(summary.get("best_selection_hard") or 0.0)
    history = [
        float(value)
        for value in (baseline, summary.get("best_selection_hard"))
        if value is not None
    ]
    return best_text, {
        "backend": "skillopt",
        "val_history": history,
        "best_val": best_val,
        "batch_size": batch_size,
        "stop_reason": stop_reason,
        "calls": dict(meter.counts),
        "run_dir": persisted_run_dir,
        "skillopt_summary": summary,
        "trajectory_locations": list(summary.get("alphaapollo_trajectory_locations", [])),
    }
