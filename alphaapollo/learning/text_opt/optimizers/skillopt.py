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
from collections.abc import Iterator, Mapping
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
    validate_score_result,
)
from alphaapollo.learning.text_opt.run_state import build_run_manifest, prepare_run_directory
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
        score = 0.0
        feedback = f"SCORING-ERROR: {type(exc).__name__} (item skipped)"
    meter.check_wall_time()
    try:
        return validate_score_result(score, feedback, inst, minimum=0.0, maximum=1.0)
    except ValueError as exc:
        raise ValueError(f"SkillOpt requires ScoreFn values in [0, 1]: {exc}") from exc


def _read_runtime_state(out_root: Path, *, required: bool) -> dict[str, Any] | None:
    state_path = out_root / "runtime_state.json"
    if not state_path.is_file():
        if required:
            raise ValueError("SkillOpt resume state is missing runtime_state.json")
        return None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        if required:
            raise ValueError("SkillOpt runtime_state.json is unreadable") from None
        return None
    if not isinstance(state, dict):
        if required:
            raise ValueError("SkillOpt runtime_state.json is incomplete")
        return None
    return state


def _recover_interrupted_summary(out_root: Path, summary: dict[str, Any]) -> None:
    """Recover authoritative best metrics persisted before a budget abort."""

    state = _read_runtime_state(out_root, required=False)
    if state is None:
        return
    best_score = state.get("best_score")
    if isinstance(best_score, bool) or not isinstance(best_score, (int, float)):
        return
    best_score = float(best_score)
    if not math.isfinite(best_score):
        return
    summary.setdefault("best_selection_hard", best_score)
    if state.get("last_completed_step") == 0:
        summary.setdefault("baseline_selection_hard", best_score)
    summary["recovered_runtime_state"] = True


def _validate_resume_state(out_root: Path) -> None:
    """Require the complete state written by the pinned SkillOpt trainer."""

    state = _read_runtime_state(out_root, required=True)
    assert state is not None
    required = {
        "last_completed_step",
        "current_skill_path",
        "current_score",
        "best_skill_path",
        "best_score",
        "best_step",
    }
    if not required.issubset(state):
        raise ValueError("SkillOpt runtime_state.json is incomplete")
    last_step = state["last_completed_step"]
    best_step = state["best_step"]
    if (
        isinstance(last_step, bool)
        or not isinstance(last_step, int)
        or last_step < 0
        or isinstance(best_step, bool)
        or not isinstance(best_step, int)
        or not 0 <= best_step <= last_step
    ):
        raise ValueError("SkillOpt runtime_state.json has invalid step indices")
    for name in ("current_score", "best_score"):
        value = state[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ValueError(f"SkillOpt runtime_state.json has invalid {name}")
    current_skill = state["current_skill_path"]
    best_skill = state["best_skill_path"]
    if not isinstance(current_skill, str) or not isinstance(best_skill, str):
        raise ValueError("SkillOpt runtime_state.json has invalid skill paths")
    current_path = Path(current_skill).expanduser().resolve()
    expected_current = out_root / "skills" / f"skill_v{last_step:04d}.md"
    if current_path != expected_current or not current_path.is_file():
        raise ValueError("SkillOpt resume state has no readable current skill")
    if Path(best_skill).expanduser().resolve() != out_root / "best_skill.md":
        raise ValueError("SkillOpt runtime_state.json has invalid best_skill_path")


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
    except (_SkillOptBudgetAbort, BudgetExceeded) as exc:
        error = exc.error if isinstance(exc, _SkillOptBudgetAbort) else exc
        stop_reason = f"budget_exceeded: {error}"
        _recover_interrupted_summary(out_root, summary)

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
    run_identity: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Optimize one skill/system prompt with official SkillOpt ReflACT."""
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
        raise TypeError("SkillOpt optimizer_config must be a mapping")
    options = dict(optimizer_config or {})
    unknown = set(options) - {"resume", "run_dir"}
    if unknown:
        raise ValueError(f"unknown SkillOpt optimizer_config fields: {sorted(unknown)}")
    if "resume" in options and not isinstance(options["resume"], bool):
        raise TypeError("SkillOpt optimizer_config.resume must be a boolean")
    if options.get("resume", False) and options.get("run_dir") is None:
        raise ValueError("SkillOpt optimizer_config.resume=true requires run_dir")
    budget = budget or Budget()
    configured_run_dir = options.get("run_dir")
    persisted_run_dir: str | None = None

    if configured_run_dir is not None:
        if not run_identity:
            raise ValueError("SkillOpt persisted run_dir requires a non-empty run_identity")
        if not isinstance(configured_run_dir, (str, Path)):
            raise TypeError("SkillOpt optimizer_config.run_dir must be a path")
        raw_run_dir = str(configured_run_dir).strip()
        if not raw_run_dir:
            raise ValueError("SkillOpt optimizer_config.run_dir must not be empty")
        out_root = Path(raw_run_dir).expanduser().resolve()
        resume = options.get("resume", False)
        manifest = build_run_manifest(
            backend="SkillOpt",
            backend_version="0.2.0@e4ea6a6771e797ef820cdd8bfea64c57e0481065",
            seed_text=seed_text,
            trainset=trainset,
            valset=valset,
            task_llm=task_llm,
            reflection_llm=reflection_llm,
            score_fn=score_fn,
            budget=budget,
            batch_size=batch_size,
            optimizer_options={},
            run_identity=run_identity,
        )
        prepare_run_directory(
            out_root,
            backend="SkillOpt",
            resume=resume,
            manifest=manifest,
        )
        if resume:
            _validate_resume_state(out_root)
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
