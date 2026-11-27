"""AdaEvolve stagnation detection and auxiliary paradigm breakthrough generation."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable, Mapping
from typing import Any

from alphaapollo.domains.math.search import (
    CIRCLE_PACKING_SYSTEM_PROMPT as _CIRCLE_PACKING_SYSTEM_PROMPT,
)
from alphaapollo.domains.math.search import (
    circle_packing_evaluator_code as _circle_packing_evaluator_code,
)
from alphaapollo.reasoning.agents.external_agent_runtime import ExternalAuxiliaryError
from alphaapollo.reasoning.search.population import (
    RuntimeLLMPool as _RuntimeLLMPool,
)
from alphaapollo.reasoning.search.population import (
    _load_ada_paradigm_generator,
)
from alphaapollo.records._json import _thaw_json
from alphaapollo.records.workflow.models import WorkflowInput
from alphaapollo.workflows.memory._math.journal import _save_database
from alphaapollo.workflows.memory._math.settings import _facade_override, _SearchState


def _make_paradigm_caller(
    *,
    auxiliary: Callable[..., object],
    workflow_input: WorkflowInput,
    branch_index: int,
    logical_iteration: int,
    append_journal: Callable[[Mapping[str, object]], None],
) -> Callable[..., object]:
    call_index = 0

    def call_runtime(
        *,
        system: str,
        prompt: str,
        response_format: object,
    ) -> object:
        nonlocal call_index
        request_id = (
            f"{workflow_input.input_id}:branch-{branch_index}:"
            f"ada-paradigm:iteration-{logical_iteration}:call-{call_index}"
        )
        call_index += 1
        record = {
            "kind": "math_ada_paradigm_generation",
            "input_id": workflow_input.input_id,
            "branch_index": branch_index,
            "logical_iteration": logical_iteration,
            "request_id": request_id,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        }
        try:
            response = auxiliary(
                request_id=request_id,
                system=system,
                prompt=prompt,
                response_format=response_format,
            )
        except Exception as exc:
            evidence = (
                exc.evidence
                if isinstance(exc, ExternalAuxiliaryError)
                else {"response": None, "usage": {}, "backend_metadata": {}}
            )
            cause = exc.__cause__ if isinstance(exc, ExternalAuxiliaryError) else exc
            append_journal(
                {
                    **record,
                    **_thaw_json(evidence),
                    "error": {"type": type(cause).__name__, "message": str(exc)},
                }
            )
            raise  # Preserve the pinned generator's retry policy.
        append_journal(
            {
                **record,
                "response": getattr(response, "content", None),
                "usage": _thaw_json(getattr(response, "usage", {})),
                "backend_metadata": _thaw_json(getattr(response, "backend_metadata", {})),
            }
        )
        return response

    return call_runtime


def _generate_ada_paradigms_if_needed(
    workflow_input: WorkflowInput,
    *,
    branch_index: int,
    state: _SearchState,
    runtime: object,
    evaluator_timeout_s: float,
    database_options: Mapping[str, Any],
    append_journal: Callable[[Mapping[str, object]], None],
) -> None:
    database = state.database
    if not bool(getattr(database, "use_paradigm_breakthrough", False)):
        return
    is_stagnating = getattr(database, "is_paradigm_stagnating", None)
    has_active = getattr(database, "has_active_paradigm", None)
    if not callable(is_stagnating) or not callable(has_active):
        raise RuntimeError("pinned AdaEvolve database lacks paradigm lifecycle methods")
    if not is_stagnating() or has_active():
        return
    auxiliary = getattr(runtime, "generate_auxiliary", None)
    if not callable(auxiliary):
        raise RuntimeError(
            "AdaEvolve paradigm breakthrough requires an AlphaApollo Runtime with "
            "generate_auxiliary()"
        )

    load_generator = _facade_override(
        "_load_ada_paradigm_generator",
        _load_ada_paradigm_generator,
    )
    paradigm_generator = load_generator()

    best = database.get_best_program()  # type: ignore[attr-defined]
    if best is None:
        return
    get_score = getattr(database, "get_program_proxy_score", None)
    previous = getattr(database, "get_previously_tried_ideas", None)
    num_paradigms = getattr(database, "get_paradigm_num_to_generate", None)
    set_paradigms = getattr(database, "set_paradigms", None)
    if not all(callable(item) for item in (get_score, previous, num_paradigms, set_paradigms)):
        raise RuntimeError("pinned AdaEvolve database lacks paradigm generation methods")

    call_runtime = _make_paradigm_caller(
        auxiliary=auxiliary,
        workflow_input=workflow_input,
        branch_index=branch_index,
        logical_iteration=state.logical_iteration,
        append_journal=append_journal,
    )
    generator = paradigm_generator(
        llm_pool=_RuntimeLLMPool(call_runtime),
        system_message=_CIRCLE_PACKING_SYSTEM_PROMPT,
        evaluator_code=_circle_packing_evaluator_code(),
        num_paradigms=num_paradigms(),
        eval_timeout=evaluator_timeout_s,
        language="python",
        objective_names=list(database_options.get("pareto_objectives", [])),
        higher_is_better=dict(database_options.get("higher_is_better", {})),
        fitness_key=database_options.get("fitness_key"),
    )
    feedback = None
    if isinstance(getattr(best, "artifacts", None), Mapping):
        value = best.artifacts.get("feedback")
        feedback = value if isinstance(value, str) else None
    paradigms = asyncio.run(
        generator.generate(
            current_program_solution=best.solution,
            current_best_score=get_score(best),
            previously_tried_ideas=previous(),
            evaluator_feedback=feedback,
        )
    )
    if paradigms:
        set_paradigms(paradigms)
        _save_database(state, state.evaluations)
    append_journal(
        {
            "kind": "math_ada_paradigms_set",
            "input_id": workflow_input.input_id,
            "branch_index": branch_index,
            "logical_iteration": state.logical_iteration,
            "paradigms": paradigms,
        }
    )
