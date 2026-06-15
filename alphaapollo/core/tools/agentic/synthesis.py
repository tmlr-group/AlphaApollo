"""Deterministic answer synthesis for Phase 4 agentic specialist outputs."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from .models import AgenticAnswer, AgenticQueryPlan, SpecialistResult

__all__ = ["synthesize_agentic_response"]

_PRIMITIVE_TYPES = (str, int, float, bool)


def _dedupe_first_seen(values: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return tuple(ordered)


def _is_primitive(value: Any) -> bool:
    return value is None or isinstance(value, _PRIMITIVE_TYPES)


def _evidence_entry(result: SpecialistResult) -> dict[str, Any]:
    return {
        "step_id": result.step_id,
        "status": result.status,
        "artifacts": result.artifacts,
        "provenance": result.provenance,
        "warnings": result.warnings,
    }


def _detect_primitive_conflicts(specialist_results: Sequence[SpecialistResult]) -> tuple[dict[str, Any], ...]:
    values_by_key: dict[str, list[tuple[str, Any]]] = defaultdict(list)
    for result in specialist_results:
        if result.status != "ok":
            continue
        for key, value in result.artifacts.items():
            if _is_primitive(value):
                values_by_key[str(key)].append((result.specialist, value))

    conflicts: list[dict[str, Any]] = []
    for artifact_key, entries in values_by_key.items():
        first_seen_values: list[Any] = []
        for _, value in entries:
            if value not in first_seen_values:
                first_seen_values.append(value)
        if len(first_seen_values) <= 1:
            continue
        conflicts.append(
            {
                "artifact_key": artifact_key,
                "specialists": tuple(specialist for specialist, _ in entries),
                "values": tuple(first_seen_values),
            }
        )
    return tuple(conflicts)


def synthesize_agentic_response(
    question: str,
    plan: AgenticQueryPlan,
    specialist_results: Sequence[SpecialistResult],
) -> AgenticAnswer:
    """Merge ordered specialist results into one deterministic answer object."""

    specialist_summaries: dict[str, str] = {}
    evidence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    answer_lines = [f"Question: {question}", "Integrated response:"]
    warnings: list[str] = list(plan.warnings)

    for result in specialist_results:
        summary_key = f"{result.step_id}:{result.specialist}"
        summary_value = f"[{result.status}] {result.summary}"
        specialist_summaries[summary_key] = summary_value
        evidence[result.specialist].append(_evidence_entry(result))
        answer_lines.append(f"- {result.step_id}/{result.specialist}: [{result.status}] {result.summary}")
        warnings.extend(result.warnings)

    return AgenticAnswer(
        question=question,
        answer="\n".join(answer_lines),
        specialist_summaries=specialist_summaries,
        evidence=dict(evidence),
        conflicts=_detect_primitive_conflicts(specialist_results),
        provenance=(*plan.provenance, "synthesize_agentic_response:v1"),
        warnings=_dedupe_first_seen(warnings),
    )
