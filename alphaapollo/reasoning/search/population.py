"""Pinned task-solving candidate populations, independent of Workflow and memory stores.

The caller owns evaluated evidence, journals and resumption authority. This
module only applies the configured search policy to its isolated population.
"""

from __future__ import annotations

import random
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Protocol

SKYDISCOVER_COMMIT = "dc10ece02c55f49fd2f20cc1b5355fab4d8ba9e9"
SKYDISCOVER_MAX_SOLUTION_LENGTH = 60_000
_GLOBAL_RANDOM_LOCK = threading.RLock()


def _load_skydiscover_database(
    search_name: str,
    options: Mapping[str, object],
    checkpoint_path: Path,
) -> tuple[object, type]:
    config, database_type, program_type = _validated_skydiscover_database_config(
        search_name,
        options,
        checkpoint_path,
    )
    load_path = getattr(config, "db_path", None)
    construction_config = replace(config, db_path=None)
    database = database_type(search_name, construction_config)
    construction_config.db_path = load_path  # type: ignore[attr-defined]
    if load_path is not None and checkpoint_path.exists():
        database.load(load_path)
    return database, program_type


def _validated_skydiscover_database_config(
    search_name: str,
    options: Mapping[str, object],
    checkpoint_path: Path,
) -> tuple[object, type, type]:
    try:
        from skydiscover.config import (
            AdaEvolveDatabaseConfig,
            BeamSearchDatabaseConfig,
            BestOfNDatabaseConfig,
            DatabaseConfig,
            OpenEvolveNativeDatabaseConfig,
        )
        from skydiscover.search.adaevolve.database import AdaEvolveDatabase
        from skydiscover.search.base_database import Program
        from skydiscover.search.beam_search.database import BeamSearchDatabase
        from skydiscover.search.best_of_n.database import BestOfNDatabase
        from skydiscover.search.openevolve_native.database import OpenEvolveNativeDatabase
        from skydiscover.search.topk.database import TopKDatabase
    except ImportError as exc:
        raise RuntimeError(
            "MathMemory requires the pinned SkyDiscover extra; install "
            "AlphaApollo with `pip install -e '.[math-evolve]'`"
        ) from exc

    implementations = {
        "topk": (DatabaseConfig, TopKDatabase),
        "best_of_n": (BestOfNDatabaseConfig, BestOfNDatabase),
        "beam_search": (BeamSearchDatabaseConfig, BeamSearchDatabase),
        "openevolve_native": (
            OpenEvolveNativeDatabaseConfig,
            OpenEvolveNativeDatabase,
        ),
        "adaevolve": (AdaEvolveDatabaseConfig, AdaEvolveDatabase),
    }
    config_type, database_type = implementations[search_name]
    allowed = {item.name for item in fields(config_type)} - {"db_path", "log_prompts"}
    unknown = sorted(set(options) - allowed)
    if unknown:
        raise ValueError(f"unknown {search_name} database options: {unknown}")
    config = config_type(
        db_path=str(checkpoint_path),
        log_prompts=True,
        **dict(options),
    )
    return config, database_type, Program


def _load_ada_paradigm_generator() -> type:
    try:
        from skydiscover.search.adaevolve.paradigm import ParadigmGenerator
    except ImportError as exc:
        raise RuntimeError(
            "AdaEvolve paradigm generation requires the pinned SkyDiscover extra"
        ) from exc

    class EvaluatorTimeoutParadigmGenerator(ParadigmGenerator):
        def _build_techniques_section(self) -> str:
            # SkyDiscover dc10ece emits this token from a non-f-string. Repair
            # only its owned guidance, preserving tokens in candidate code/history.
            return (
                super()
                ._build_techniques_section()
                .replace("{self.eval_timeout}", f"{self.eval_timeout:g}")
            )

    return EvaluatorTimeoutParadigmGenerator


def _programs(database: object) -> dict[str, Any]:
    value = getattr(database, "programs", None)
    if not isinstance(value, dict):
        raise RuntimeError("pinned search database must expose a programs dict")
    return value


def _normalize_parent(value: object) -> tuple[str, Any]:
    if isinstance(value, Mapping):
        if len(value) != 1:
            raise RuntimeError(f"search sample returned {len(value)} parents; expected one")
        label, parent = next(iter(value.items()))
        if not isinstance(label, str):
            raise RuntimeError("search parent label must be a string")
    else:
        label, parent = "", value
    if not isinstance(getattr(parent, "id", None), str):
        raise RuntimeError("search parent must expose a string id")
    return label, parent


def _normalize_contexts(value: object) -> tuple[tuple[str, tuple[Any, ...]], ...]:
    if isinstance(value, Mapping):
        groups = value.items()
    elif isinstance(value, (list, tuple)):
        groups = (("", value),)
    else:
        raise RuntimeError("search context must be a sequence or labeled mapping")
    normalized: list[tuple[str, tuple[Any, ...]]] = []
    for label, programs in groups:
        if not isinstance(label, str):
            raise RuntimeError("search context label must be a string")
        if not isinstance(programs, (list, tuple)):
            raise RuntimeError("search context group must be a sequence")
        materialized = tuple(programs)
        if any(not isinstance(getattr(program, "id", None), str) for program in materialized):
            raise RuntimeError("search context programs must expose string ids")
        normalized.append((label, materialized))
    return tuple(normalized)


def _optional_text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


@dataclass(frozen=True, slots=True)
class SampledContext:
    parent_id: str | None
    parent_label: str
    context_info: tuple[tuple[str, str], ...] = ()
    paradigm: Mapping[str, object] | None = None
    sibling_ids: tuple[str, ...] = ()
    sampling_mode: str | None = None


@dataclass(frozen=True, slots=True)
class SkyLLMResponse:
    text: str


class RuntimeLLMPool:
    """Adapt AlphaApollo's configured Runtime call to SkyDiscover's LLMPool seam."""

    def __init__(self, call: Callable[..., object]) -> None:
        self._call = call

    async def generate(
        self,
        system_message: str,
        messages: list[Mapping[str, object]],
        **kwargs: object,
    ) -> SkyLLMResponse:
        if not messages:
            raise ValueError("AdaEvolve paradigm generation requires a user message")
        prompt = messages[-1].get("content")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("AdaEvolve paradigm user prompt must be non-empty")
        response = self._call(
            system=system_message,
            prompt=prompt,
            response_format=kwargs.get("response_format"),
        )
        content = getattr(response, "content", None)
        if not isinstance(content, str):
            raise TypeError("AlphaApollo auxiliary generation returned non-text content")
        return SkyLLMResponse(text=content)


def _load_skydiscover_prompt_builder(
    search_name: str,
    options: Mapping[str, object],
    *,
    num_context_programs: int,
    evaluator_timeout_s: float,
    system_message: str,
    max_solution_length: int,
) -> object:
    try:
        from skydiscover.config import Config
        from skydiscover.context_builder.adaevolve import AdaEvolveContextBuilder
        from skydiscover.context_builder.default import DefaultContextBuilder
    except ImportError as exc:
        raise RuntimeError(
            "MathMemory requires the pinned SkyDiscover ContextBuilder implementation"
        ) from exc
    config = Config.from_dict(
        {
            "language": "python",
            "diff_based_generation": True,
            "max_solution_length": max_solution_length,
            "prompt": {"system_message": system_message},
            "search": {
                "type": search_name,
                "num_context_programs": num_context_programs,
                "database": dict(options),
            },
            "evaluator": {"timeout": evaluator_timeout_s},
        }
    )
    builder_type = AdaEvolveContextBuilder if search_name == "adaevolve" else DefaultContextBuilder
    return builder_type(config)


class PopulationState(Protocol):
    """Mutable search view supplied by the caller's owned branch state.

    It intentionally contains no Workflow input, trajectory, journal or memory
    backend. The Workflow binding retains those alongside this search view.
    """

    database: Any
    program_type: Any
    random_state: object
    pending: SampledContext | None
    pending_attempts: int
    logical_iteration: int
    evaluations: int
    program_sources: dict[str, str] | None
    last_error: str | None
    failed_attempts: list[dict[str, object]] | None
    ada_seeded: bool


class CandidatePopulation:
    """Own selection, valid admission and retries for one configured search policy."""

    def __init__(
        self,
        *,
        search_name: str,
        num_context_programs: int,
        database_options: Mapping[str, object],
        prompt_builder: object,
        system_message: str,
        retry_times: int,
        candidate_budget: int,
    ) -> None:
        self.search_name = search_name
        self.num_context_programs = num_context_programs
        self.database_options = database_options
        self._prompt_builder = prompt_builder
        self.system_message = system_message
        self.retry_times = retry_times
        self.candidate_budget = candidate_budget

    def with_state_random(self, state: PopulationState, operation: Callable[[], Any]) -> Any:
        with _GLOBAL_RANDOM_LOCK:
            process_state = random.getstate()
            random.setstate(state.random_state)
            try:
                return operation()
            finally:
                state.random_state = random.getstate()
                random.setstate(process_state)

    def build_prompt(self, state: PopulationState) -> str:
        if state.pending is None or state.pending.parent_id is None:
            raise RuntimeError("MathMemory cannot build a prompt without a selected parent")
        programs = _programs(state.database)
        parent = programs.get(state.pending.parent_id)
        if parent is None:
            raise RuntimeError("MathMemory selected parent is absent from the database")
        grouped: dict[str, list[object]] = {}
        for label, program_id in state.pending.context_info:
            program = programs.get(program_id)
            if program is not None:
                grouped.setdefault(label, []).append(program)
        parent_value: object = {state.pending.parent_label: parent}

        if self.search_name == "adaevolve":
            siblings = [
                programs[program_id]
                for program_id in state.pending.sibling_ids
                if program_id in programs
            ]
            context = {
                "program_metrics": parent.metrics,
                "other_context_programs": grouped,
                "paradigm": state.pending.paradigm,
                "siblings": siblings,
                "error_context": state.last_error,
            }
        else:
            statistics = getattr(state.database, "get_statistics", None)
            db_stats = statistics() if callable(statistics) else {}
            if not isinstance(db_stats, Mapping):
                db_stats = {}
            context = {
                "program_metrics": parent.metrics,
                "other_context_programs": grouped,
                "previous_programs": db_stats.get("previous_programs", []),
                "db_stats": dict(db_stats),
            }
            assert state.failed_attempts is not None
            if state.failed_attempts:
                context["errors"] = list(state.failed_attempts)

        prompt = self._prompt_builder.build_prompt(parent_value, context)
        if not isinstance(prompt, Mapping):
            raise RuntimeError("SkyDiscover ContextBuilder returned a non-mapping prompt")
        user = prompt.get("user")
        system = prompt.get("system")
        if not isinstance(user, str) or not user.strip():
            raise RuntimeError("SkyDiscover ContextBuilder returned an empty user prompt")
        if system != self.system_message:
            raise RuntimeError("SkyDiscover ContextBuilder system prompt drifted from the preset")
        return user

    def seed_islands(
        self, state: PopulationState, resolve_source: Callable[[str], str | None]
    ) -> None:
        if state.ada_seeded:
            return
        database = state.database
        num_islands = getattr(database, "num_islands", None)
        get_island_size = getattr(database, "get_island_size", None)
        if not isinstance(num_islands, int) or not callable(get_island_size):
            raise RuntimeError("pinned AdaEvolve database lacks island inspection")
        if all(get_island_size(index) > 0 for index in range(num_islands)):
            state.ada_seeded = True
            return
        seed = database.get_best_program()  # type: ignore[attr-defined]
        if seed is None:
            raise RuntimeError("AdaEvolve cannot seed islands without a valid candidate")
        assert state.program_sources is not None
        source_id = resolve_source(seed.id)
        for island_index in range(num_islands):
            if get_island_size(island_index) > 0:
                continue
            copy = state.program_type(
                id=str(uuid.uuid4()),
                solution=seed.solution,
                language=seed.language,
                metrics=dict(seed.metrics or {}),
                iteration_found=seed.iteration_found,
                parent_id=None,
                generation=0,
                metadata={"seeded_to_island": island_index},
            )
            self.with_state_random(
                state,
                lambda copy=copy, island_index=island_index: database.add(
                    copy,
                    iteration=0,
                    target_island=island_index,
                ),
            )
            if source_id is not None:
                state.program_sources[copy.id] = source_id
        state.ada_seeded = True

    @staticmethod
    def active_paradigm(database: object) -> Mapping[str, object] | None:
        if not bool(getattr(database, "use_paradigm_breakthrough", False)):
            return None
        getter = getattr(database, "get_current_paradigm", None)
        if not callable(getter):
            raise RuntimeError("pinned AdaEvolve database lacks get_current_paradigm()")
        value = getter()
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise RuntimeError("AdaEvolve active paradigm must be a mapping")
        return value

    def sample(self, state: PopulationState) -> None:
        sampled_parent, sampled_contexts = self.with_state_random(
            state,
            lambda: state.database.sample(  # type: ignore[attr-defined]
                num_context_programs=self.num_context_programs
            ),
        )
        parent_label, parent = _normalize_parent(sampled_parent)
        contexts = _normalize_contexts(sampled_contexts)
        paradigm: Mapping[str, object] | None = None
        siblings: tuple[object, ...] = ()
        sampling_mode = _optional_text(getattr(state.database, "_last_sampling_mode", None))

        if self.search_name == "adaevolve":
            paradigm = self.active_paradigm(state.database)
            if paradigm:
                best = state.database.get_best_program()  # type: ignore[attr-defined]
                if best is not None:
                    parent = best
            get_children = getattr(state.database, "get_children", None)
            if callable(get_children):
                sibling_limit = int(self.database_options.get("sibling_context_limit", 5))
                siblings = tuple(get_children(parent.id, limit=sibling_limit))

        state.pending = SampledContext(
            parent_id=parent.id,
            parent_label=parent_label,
            context_info=tuple(
                (label, program.id) for label, programs_ in contexts for program in programs_
            ),
            paradigm=paradigm,
            sibling_ids=tuple(program.id for program in siblings),
            sampling_mode=sampling_mode,
        )

    def admit(
        self,
        state: PopulationState,
        *,
        candidate_id: str,
        step_id: str,
        solution: str,
        changes: str,
        metrics: Mapping[str, object],
        termination_reason: str,
        feedback: str,
    ) -> bool:
        pending = state.pending
        logical_iteration = state.logical_iteration
        parent = _programs(state.database).get(pending.parent_id)
        generation = int(getattr(parent, "generation", -1)) + 1 if parent else 0
        parent_metrics = dict(getattr(parent, "metrics", {}) or {})
        program = state.program_type(
            id=candidate_id,
            solution=solution,
            language="python",
            metrics=metrics,
            iteration_found=logical_iteration,
            parent_id=pending.parent_id,
            other_context_ids=[program_id for _label, program_id in pending.context_info],
            parent_info=(
                (pending.parent_label, pending.parent_id) if pending.parent_id is not None else None
            ),
            context_info=list(pending.context_info),
            metadata={
                "alphaapollo_candidate_id": candidate_id,
                "alphaapollo_step_id": step_id,
                "changes": changes,
                "parent_metrics": parent_metrics,
            },
            artifacts={
                "termination_reason": termination_reason,
                "feedback": feedback,
            },
            generation=generation,
        )
        self.with_state_random(
            state,
            lambda: state.database.add(  # type: ignore[attr-defined]
                program,
                iteration=logical_iteration,
                parent_id=pending.parent_id,
            ),
        )
        admitted = candidate_id in _programs(state.database)
        assert state.program_sources is not None
        if admitted:
            state.program_sources[program.id] = candidate_id
        state.last_error = None
        return admitted

    def finish_attempt(self, state: PopulationState, *, valid: bool, attempt_number: int) -> bool:
        logical_iteration = state.logical_iteration
        iteration_finished = (
            valid
            or attempt_number >= self.retry_times
            or state.evaluations >= self.candidate_budget
        )
        if self.search_name == "adaevolve" and iteration_finished:
            end_iteration = getattr(state.database, "end_iteration", None)
            if not callable(end_iteration):
                raise RuntimeError("pinned AdaEvolve database lacks end_iteration()")
            self.with_state_random(
                state,
                lambda: end_iteration(logical_iteration),
            )

        if iteration_finished:
            state.pending = None
            state.pending_attempts = 0
            state.logical_iteration += 1
            state.last_error = None
            assert state.failed_attempts is not None
            state.failed_attempts.clear()
        else:
            state.pending_attempts = attempt_number
            # AdaEvolve's native retry invokes _generate_child again, which
            # re-samples its island. The default controller keeps one sample
            # outside its retry loop.
            if self.search_name == "adaevolve":
                state.pending = None

        return iteration_finished
