"""Circle-packing specialization for the generic candidate population policy."""

from __future__ import annotations

import inspect
from collections.abc import Mapping

from alphaapollo.prompts import prompt_resource
from alphaapollo.reasoning.search.population import (
    SKYDISCOVER_MAX_SOLUTION_LENGTH,
    _load_skydiscover_prompt_builder,
)

CIRCLE_PACKING_SYSTEM_PROMPT = prompt_resource(
    "domains.math.circle_packing.system", suffix=".txt"
).read_text(encoding="utf-8")


def circle_packing_prompt_builder(
    search_name: str,
    options: Mapping[str, object],
    *,
    num_context_programs: int,
    evaluator_timeout_s: float,
) -> object:
    return _load_skydiscover_prompt_builder(
        search_name,
        options,
        num_context_programs=num_context_programs,
        evaluator_timeout_s=evaluator_timeout_s,
        system_message=CIRCLE_PACKING_SYSTEM_PROMPT,
        max_solution_length=SKYDISCOVER_MAX_SOLUTION_LENGTH,
    )


def circle_packing_evaluator_code() -> str:
    from alphaapollo.domains.math.circle_packing import evaluation

    return inspect.getsource(evaluation)
