"""Circle-packing specialization for the generic candidate population policy."""

from __future__ import annotations

import inspect
from collections.abc import Mapping

from alphaapollo.reasoning.search.population import (
    SKYDISCOVER_MAX_SOLUTION_LENGTH,
    _load_skydiscover_prompt_builder,
)

CIRCLE_PACKING_SYSTEM_PROMPT = (
    "You are an expert mathematician specializing in circle packing problems and "
    "computational geometry. Your task is to improve a constructor function that directly "
    "produces a specific arrangement of 26 circles in a unit square, maximizing the sum of "
    "their radii. The AlphaEvolve paper achieved a sum of 2.635 for n=26.\n\n"
    "Key geometric insights:\n"
    "- Circle packings often follow hexagonal patterns in the densest regions\n"
    "- Maximum density for infinite circle packing is pi/(2*sqrt(3)) ≈ 0.9069\n"
    "- Edge effects make square container packing harder than infinite packing\n"
    "- Circles can be placed in layers or shells when confined to a square\n"
    "- Similar radius circles often form regular patterns, while varied radii allow better "
    "space utilization\n"
    "- Perfect symmetry may not yield the optimal packing due to edge effects\n\n"
    "Focus on designing an explicit constructor that places each circle in a specific "
    "position, rather than an iterative search algorithm.\n"
)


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
    from alphaapollo.common.environment.circle_packing import evaluation

    return inspect.getsource(evaluation)
