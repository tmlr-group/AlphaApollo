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

GEPA owns candidate selection, reflection, and Pareto search. AlphaHebe owns
the task-model seam, fitness, ground-truth boundary, and hard compute budget.
Only gold-free example references are handed to GEPA; the scorer resolves the
private source row inside this adapter.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib.metadata import version as distribution_version
from pathlib import Path
from typing import Any

from alphahebe.search.compute import (
    ComputeBudget,
    ComputeBudgetExceeded,
    ComputeMeter,
)
from alphahebe.search.prompt.metering import MeteredLLM, MeteredTaskSampler
from alphahebe.search.prompt.run_identity import (
    build_run_manifest,
    component_identity_digest,
    prepare_run_directory,
)
from alphahebe.search.prompt.sampling import (
    TaskSampler,
    UnscorableTaskSample,
    as_task_sampler,
)
from alphahebe.search.prompt.scoring import (
    PromptExample,
    PromptScorer,
    validate_score_result,
)
from alphahebe.search.sampling import BATCH_EXECUTION_SEQUENTIAL, MessageLLM

_DEFAULT_OBJECTIVE = (
    "Improve the system prompt so the task model maximizes the provided "
    "per-example score on unseen questions."
)


class _GEPABudgetAbort(BaseException):
    """Escape GEPA's proposal-level ``except Exception`` budget swallowing."""

    def __init__(self, error: ComputeBudgetExceeded) -> None:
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


class _GEPAReflectionModel:
    """Route GEPA callable and batch reflection through AlphaHebe metering."""

    def __init__(self, reflection: MeteredLLM) -> None:
        self._reflection = reflection

    @property
    def capabilities(self):  # noqa: ANN201 - transport capability is forwarded
        return self._reflection.capabilities

    def last_batch_observations(self) -> list[Mapping[str, Any]]:
        return self._reflection.last_batch_observations()

    @property
    def total_cost(self) -> float:
        return self._reflection.total_cost

    @property
    def total_tokens_in(self) -> int:
        return self._reflection.total_tokens_in

    @property
    def total_tokens_out(self) -> int:
        return self._reflection.total_tokens_out

    def supports_cost_tracking(self) -> bool:
        return self._reflection.supports_cost_tracking()

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        try:
            return self._reflection.propose(_messages(prompt))
        except ComputeBudgetExceeded as exc:
            raise _GEPABudgetAbort(exc) from exc

    def batch_complete(self, messages: list[list[dict[str, Any]]]) -> list[str]:
        try:
            return self._reflection.propose_batch([_messages(prompt) for prompt in messages])
        except ComputeBudgetExceeded as exc:
            raise _GEPABudgetAbort(exc) from exc


class _BestObserver:
    """Retain the last completed GEPA best if a hard AlphaHebe cap fires."""

    def __init__(self, seed_text: str) -> None:
        self.best_text = seed_text
        self.val_history: list[float] = []

    def on_valset_evaluated(self, event: dict[str, Any]) -> None:
        self.val_history.append(float(event["average_score"]))
        if event.get("is_best_program"):
            self.best_text = _candidate_text(event["candidate"])


def _load_persisted_result(run_dir: str | None) -> Any | None:
    if run_dir is None or not (Path(run_dir) / "gepa_state.bin").is_file():
        return None
    from gepa.core.result import GEPAResult
    from gepa.core.state import GEPAState

    state = GEPAState.load(run_dir)
    return GEPAResult.from_state(state, run_dir=run_dir)


def _score_one(
    *,
    candidate: str,
    inst: PromptExample,
    task: MeteredTaskSampler,
    score_fn: PromptScorer,
    meter: ComputeMeter,
) -> tuple[float, dict[str, Any]]:
    # Hold a verifier slot before task generation so concurrent evaluators cannot
    # all pass a non-atomic precheck. Release only when no score call was dispatched.
    verify_reservation = meter.reserve("verify")
    try:
        completion = task.sample(candidate, str(inst["problem"])).completion
    except UnscorableTaskSample as exc:
        verify_reservation.cancel()
        feedback = f"SAMPLE-INVALID: {exc.reason} (item not scored)"
        return 0.0, {
            "scores": {"fitness": 0.0},
            "Input": str(inst["problem"]),
            "Output": "",
            "Feedback": feedback,
            "trajectory_location": exc.trajectory_location,
        }
    except Exception:
        verify_reservation.cancel()
        raise
    verify_reservation.commit()
    try:
        score, feedback = score_fn(inst, completion)
    except Exception as exc:  # noqa: BLE001 - isolate one bad example
        meter.record_failed("verify", known_physical_attempts=1)
        score = 0.0
        feedback = f"SCORING-ERROR: {type(exc).__name__} (item skipped)"
    else:
        meter.record_completed("verify", known_physical_attempts=1)
    score, feedback = validate_score_result(score, feedback, inst)
    meter.check_wall_time()
    return score, {
        "scores": {"fitness": score},
        "Input": str(inst["problem"]),
        "Output": completion,
        "Feedback": feedback,
    }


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
    optimizer_config: dict[str, Any] | None = None,
    run_identity: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Optimize one system prompt with official GEPA under AlphaHebe caps."""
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
        raise TypeError("GEPA optimizer_config must be a mapping")
    options = dict(optimizer_config or {})
    allowed = {
        "background",
        "cache_evaluation",
        "candidate_selection_strategy",
        "combee",
        "evaluation",
        "objective",
        "reflection_minibatch_size",
        "reflection_strategy",
        "resume",
        "run_dir",
    }
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"unknown GEPA optimizer_config fields: {sorted(unknown)}")
    for name in ("cache_evaluation", "resume"):
        if name in options and not isinstance(options[name], bool):
            raise TypeError(f"GEPA optimizer_config.{name} must be a boolean")
    for name in ("objective", "candidate_selection_strategy"):
        if name in options and (not isinstance(options[name], str) or not options[name].strip()):
            raise TypeError(f"GEPA optimizer_config.{name} must be a non-empty string")
    if "background" in options and not isinstance(options["background"], str):
        raise TypeError("GEPA optimizer_config.background must be a string")
    reflection_strategy = options.get("reflection_strategy", "standard")
    if not isinstance(reflection_strategy, str):
        raise TypeError("GEPA optimizer_config.reflection_strategy must be a string")
    if reflection_strategy not in {"standard", "combee"}:
        raise ValueError("GEPA reflection_strategy must be 'standard' or 'combee'")
    raw_combee = options.get("combee")
    if reflection_strategy == "standard" and raw_combee is not None:
        raise ValueError("GEPA optimizer_config.combee requires reflection_strategy='combee'")
    if raw_combee is not None and not isinstance(raw_combee, Mapping):
        raise TypeError("GEPA optimizer_config.combee must be a mapping")
    combee = dict(raw_combee or {})
    unknown_combee = set(combee) - {
        "aggregation_prompt_template",
        "batch_reflection",
        "batch_controller",
        "duplication_factor",
        "map_prompt_template",
        "require_concurrent_transport",
        "retry",
    }
    if unknown_combee:
        raise ValueError(f"unknown GEPA ComBEE fields: {sorted(unknown_combee)}")
    duplication_factor = combee.get("duplication_factor", 2)
    if (
        isinstance(duplication_factor, bool)
        or not isinstance(duplication_factor, int)
        or duplication_factor < 1
    ):
        raise ValueError("GEPA ComBEE duplication_factor must be an integer >= 1")
    batch_reflection = combee.get("batch_reflection", True)
    if not isinstance(batch_reflection, bool):
        raise TypeError("GEPA ComBEE batch_reflection must be a boolean")
    require_concurrent_transport = combee.get("require_concurrent_transport", False)
    if not isinstance(require_concurrent_transport, bool):
        raise TypeError("GEPA ComBEE require_concurrent_transport must be a boolean")
    aggregation_prompt_template = combee.get("aggregation_prompt_template")
    if aggregation_prompt_template is not None and not isinstance(aggregation_prompt_template, str):
        raise TypeError("GEPA ComBEE aggregation_prompt_template must be a string or null")
    raw_map_prompt_template = combee.get("map_prompt_template")
    if raw_map_prompt_template is None or isinstance(raw_map_prompt_template, str):
        map_prompt_template = raw_map_prompt_template
    elif isinstance(raw_map_prompt_template, Mapping):
        map_prompt_template = dict(raw_map_prompt_template)
        if not map_prompt_template or any(
            not isinstance(component, str) or not component.strip() or not isinstance(template, str)
            for component, template in map_prompt_template.items()
        ):
            raise TypeError(
                "GEPA ComBEE map_prompt_template must map non-empty component names to strings"
            )
        if "current_candidate" not in map_prompt_template:
            raise ValueError("GEPA text optimization requires a current_candidate Map template")
    else:
        raise TypeError("GEPA ComBEE map_prompt_template must be a string, mapping, or null")
    raw_retry = combee.get("retry", {})
    if not isinstance(raw_retry, Mapping):
        raise TypeError("GEPA ComBEE retry must be a mapping")
    retry = dict(raw_retry)
    unknown_retry = set(retry) - {"cache_completed_calls", "restore_rng_on_failure"}
    if unknown_retry:
        raise ValueError(f"unknown GEPA ComBEE retry fields: {sorted(unknown_retry)}")
    cache_completed_calls = retry.get("cache_completed_calls", True)
    restore_rng_on_failure = retry.get("restore_rng_on_failure", True)
    for name, value in (
        ("cache_completed_calls", cache_completed_calls),
        ("restore_rng_on_failure", restore_rng_on_failure),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"GEPA ComBEE retry.{name} must be a boolean")
    raw_evaluation = options.get("evaluation", {})
    if not isinstance(raw_evaluation, Mapping):
        raise TypeError("GEPA optimizer_config.evaluation must be a mapping")
    evaluation = dict(raw_evaluation)
    unknown_evaluation = set(evaluation) - {"max_workers", "parallel"}
    if unknown_evaluation:
        raise ValueError(f"unknown GEPA evaluation fields: {sorted(unknown_evaluation)}")
    evaluation_parallel = evaluation.get("parallel", False)
    if not isinstance(evaluation_parallel, bool):
        raise TypeError("GEPA evaluation.parallel must be a boolean")
    evaluation_max_workers = evaluation.get("max_workers", 1)
    if (
        isinstance(evaluation_max_workers, bool)
        or not isinstance(evaluation_max_workers, int)
        or evaluation_max_workers < 1
    ):
        raise ValueError("GEPA evaluation.max_workers must be a positive integer")
    if evaluation_parallel:
        unsafe = [
            name
            for name, component in (("task_llm", task_llm), ("score_fn", score_fn))
            if getattr(component, "thread_safe", False) is not True
        ]
        if unsafe:
            raise ValueError(
                "GEPA parallel evaluation requires explicit thread_safe=true on: "
                + ", ".join(unsafe)
            )
    reflection_minibatch_size = options.get("reflection_minibatch_size", batch_size)
    if isinstance(reflection_minibatch_size, bool) or not isinstance(
        reflection_minibatch_size, int
    ):
        raise TypeError("GEPA reflection_minibatch_size must be an integer")
    if reflection_minibatch_size <= 0:
        raise ValueError("GEPA reflection_minibatch_size must be positive")
    raw_batch_controller = combee.get("batch_controller")
    if raw_batch_controller is not None and not isinstance(raw_batch_controller, Mapping):
        raise TypeError("GEPA ComBEE batch_controller must be a mapping")
    controller_config = None
    if raw_batch_controller is not None:
        from alphahebe.methods.gepa.reflection.controller import (
            BatchControllerConfig,
        )

        controller_options = dict(raw_batch_controller)
        controller_options.setdefault("fixed_size", reflection_minibatch_size)
        controller_config = BatchControllerConfig.from_mapping(controller_options)
        if controller_config.mode == "adaptive":
            if not batch_reflection:
                raise ValueError("adaptive ComBEE requires batch_reflection=true")
            if options.get("run_dir") is None:
                raise ValueError("adaptive ComBEE requires run_dir for controller persistence")
            if component_identity_digest(reflection_llm) is None:
                raise ValueError(
                    "adaptive ComBEE requires reflection_llm.run_identity for safe resume/profiling"
                )
            capabilities = getattr(reflection_llm, "capabilities", None)
            if (
                capabilities is None
                or getattr(
                    capabilities,
                    "batch_execution",
                    BATCH_EXECUTION_SEQUENTIAL,
                )
                == BATCH_EXECUTION_SEQUENTIAL
                or getattr(capabilities, "max_concurrency", 1) < 2
            ):
                raise ValueError(
                    "adaptive ComBEE requires a declared concurrent reflection transport"
                )
    if options.get("resume", False) and options.get("run_dir") is None:
        raise ValueError("GEPA optimizer_config.resume=true requires run_dir")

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
                "GEPA optimizer requires: pip install -e '.[alphahebe-gepa]'"
            ) from exc
        raise

    installed_gepa_version = distribution_version("gepa")

    resolved_map_prompt_template: str | dict[str, str] | None = None
    if reflection_strategy == "combee":
        from alphahebe.methods.gepa.reflection.combee import (
            build_reflection_template,
            contextualize_reflection_template,
            validate_reflection_templates,
        )

        objective = str(options.get("objective", _DEFAULT_OBJECTIVE))
        background = options.get("background")
        resolved_map_prompt_template = (
            contextualize_reflection_template(
                map_prompt_template,
                objective=objective,
                background=background,
            )
            if map_prompt_template is not None
            else build_reflection_template(
                objective=objective,
                background=background,
            )
        )
        validate_reflection_templates(
            resolved_map_prompt_template,
            aggregation_prompt_template,
        )

    budget = budget or ComputeBudget()
    run_dir: str | None = None
    if options.get("run_dir") is not None:
        if not run_identity:
            raise ValueError("GEPA persisted run_dir requires a non-empty run_identity")
        if not isinstance(options["run_dir"], (str, Path)):
            raise TypeError("GEPA optimizer_config.run_dir must be a path")
        raw_run_dir = str(options["run_dir"]).strip()
        if not raw_run_dir:
            raise ValueError("GEPA optimizer_config.run_dir must not be empty")
        run_path = Path(raw_run_dir).expanduser().resolve()
        resume = options.get("resume", False)
        manifest = build_run_manifest(
            backend="GEPA",
            backend_version=installed_gepa_version,
            seed_text=seed_text,
            trainset=trainset,
            valset=valset,
            task_llm=task_llm,
            reflection_llm=reflection_llm,
            score_fn=score_fn,
            budget=budget,
            batch_size=batch_size,
            optimizer_options={
                key: value for key, value in options.items() if key not in {"resume", "run_dir"}
            }
            | {
                "reflection_strategy": reflection_strategy,
                "task_model_identity_sha256": component_identity_digest(task_llm),
                "reflection_model_identity_sha256": component_identity_digest(reflection_llm),
                "combee": (
                    {
                        "duplication_factor": duplication_factor,
                        "batch_reflection": batch_reflection,
                        "map_prompt_template": map_prompt_template,
                        "aggregation_prompt_template": aggregation_prompt_template,
                        "require_concurrent_transport": require_concurrent_transport,
                        "retry": {
                            "cache_completed_calls": cache_completed_calls,
                            "restore_rng_on_failure": restore_rng_on_failure,
                        },
                        "batch_controller": (
                            {
                                **dict(raw_batch_controller or {}),
                                "fixed_size": controller_config.fixed_size,
                            }
                            if controller_config is not None
                            else None
                        ),
                    }
                    if reflection_strategy == "combee"
                    else None
                ),
            },
            run_identity=run_identity,
        )
        prepare_run_directory(
            run_path,
            backend="GEPA",
            resume=resume,
            manifest=manifest,
        )
        if resume and not (run_path / "gepa_state.bin").is_file():
            raise ValueError("GEPA resume state is missing gepa_state.bin")
        run_dir = str(run_path)
    meter = ComputeMeter(budget)
    task = MeteredTaskSampler(as_task_sampler(task_llm), meter)
    reflection = MeteredLLM(reflection_llm, meter, "reflection")
    reflection_model = _GEPAReflectionModel(reflection)
    batch_controller = None
    feedback_batch_sampler: Any = "epoch_shuffled"
    if controller_config is not None:
        from alphahebe.methods.gepa.reflection.controller import (
            ComBEEBatchController,
        )
        from alphahebe.methods.gepa.reflection.sampling import (
            AdaptiveFeedbackBatchSampler,
        )

        reflection_identity = component_identity_digest(reflection_llm)
        batch_controller = ComBEEBatchController(
            controller_config,
            backend_identity=reflection_identity or type(reflection_llm).__qualname__,
            meter=meter,
            state_path=(
                Path(run_dir) / "alphahebe_combee_controller.json" if run_dir is not None else None
            ),
            resume=options.get("resume", False),
        )
        feedback_batch_sampler = AdaptiveFeedbackBatchSampler(
            batch_controller,
            seed=budget.seed,
        )
    observer = _BestObserver(seed_text)

    private_rows: dict[str, PromptExample] = {}

    def make_refs(rows: list[PromptExample], split: str) -> list[dict[str, str]]:
        refs: list[dict[str, str]] = []
        for index, inst in enumerate(rows):
            ref_id = f"{split}:{index}"
            private_rows[ref_id] = inst
            # Never give GEPA the scorer-only ``gold`` field.
            refs.append({"_alphahebe_id": ref_id, "problem": str(inst["problem"])})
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
            raise ValueError("AlphaHebe GEPA evaluation requires an example")
        inst = private_rows[example["_alphahebe_id"]]
        try:
            return _score_one(
                candidate=_candidate_text(candidate),
                inst=inst,
                task=task,
                score_fn=score_fn,
                meter=meter,
            )
        except ComputeBudgetExceeded as exc:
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
        parallel=evaluation_parallel,
        max_workers=evaluation_max_workers,
        cache_evaluation=options.get("cache_evaluation", False),
    )
    reflection_strategy_impl = None
    if reflection_strategy == "combee":
        from alphahebe.methods.gepa.reflection.combee import (
            AlphaHebeComBEEReflectionLM,
        )

        assert resolved_map_prompt_template is not None
        reflection_strategy_impl = AlphaHebeComBEEReflectionLM(
            reflection_model,
            reflection_prompt_template=resolved_map_prompt_template,
            duplication_factor=duplication_factor,
            seed=budget.seed,
            batch_reflection=batch_reflection,
            aggregation_prompt_template=aggregation_prompt_template,
            require_concurrent_transport=require_concurrent_transport,
            cache_completed_calls=cache_completed_calls,
            restore_rng_on_failure=restore_rng_on_failure,
            batch_controller=batch_controller,
            trainset_size=len(trainset),
        )
    reflection_config = ReflectionConfig(
        reflection_lm=reflection_model,
        reflection_minibatch_size=reflection_minibatch_size,
        reflection_strategy=reflection_strategy_impl,
        batch_sampler=feedback_batch_sampler,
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
    except (_GEPABudgetAbort, ComputeBudgetExceeded) as exc:
        error = exc.error if isinstance(exc, _GEPABudgetAbort) else exc
        stop_reason = f"budget_exceeded: {error}"
        result = _load_persisted_result(run_dir)
        best_text = (
            _candidate_text(result.best_candidate) if result is not None else observer.best_text
        )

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
        "backend_version": installed_gepa_version,
        "reflection_strategy": reflection_strategy,
        "combee": (
            {
                "duplication_factor": duplication_factor,
                "batch_reflection": batch_reflection,
                "map_prompt_template": map_prompt_template,
                "aggregation_prompt_template": aggregation_prompt_template,
                "require_concurrent_transport": require_concurrent_transport,
                "retry": {
                    "cache_completed_calls": cache_completed_calls,
                    "restore_rng_on_failure": restore_rng_on_failure,
                },
                "batch_controller": (
                    batch_controller.snapshot() if batch_controller is not None else None
                ),
                "last_reflection_diagnostics": (
                    reflection_strategy_impl.last_diagnostics
                    if reflection_strategy_impl is not None
                    and hasattr(reflection_strategy_impl, "last_diagnostics")
                    else []
                ),
            }
            if reflection_strategy == "combee"
            else None
        ),
        "val_history": history,
        "best_val": best_val,
        "candidate_count": candidate_count,
        "batch_size": batch_size,
        "evaluation": {
            "parallel": evaluation_parallel,
            "max_workers": evaluation_max_workers,
        },
        "stop_reason": stop_reason,
        "calls": dict(meter.counts),
        "call_accounting": meter.audit(),
        "run_dir": run_dir,
        "trajectory_locations": list(task.trajectory_locations),
    }
