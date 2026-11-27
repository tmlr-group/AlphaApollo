"""Pure candidate evidence extraction, canonicalization, and program-source lookup."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import replace

from alphaapollo.reasoning.agents import AgentResult
from alphaapollo.reasoning.search.population import _programs
from alphaapollo.workflows.memory._math.settings import _SearchState

_PROGRAM_BLOCK = re.compile(r"<program>(.*?)</program>", re.IGNORECASE | re.DOTALL)


def _candidate_evidence(
    output: AgentResult,
) -> tuple[float, dict[str, object], bool, str | None]:
    if not output.turns:
        raise RuntimeError("Math candidate lacks Environment trajectory evidence")
    reward = math.fsum(turn.environment_transition.reward for turn in output.turns)
    transition = output.turns[-1].environment_transition
    metrics: dict[str, object] = {
        key: value
        for key, value in transition.metadata.items()
        if isinstance(key, str)
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    }
    metrics["combined_score"] = reward
    valid = bool(
        transition.done
        and transition.success is True
        and transition.response_format_valid
        and transition.env_action_valid
    )
    error = None
    if not valid:
        error = f"{transition.termination_reason}: {_observation_text(transition.observation)}"
    return reward, metrics, valid, error


def _canonical_candidate_result(output: AgentResult) -> AgentResult:
    """Expose the Environment-evaluated child while retaining the raw response turn."""

    if not output.turns:
        return output
    transition = output.turns[-1].environment_transition
    action = getattr(transition, "executed_action", None)
    if not isinstance(action, str) or not action.strip():
        return output
    if action == output.final_text:
        return output
    metadata = dict(output.metadata)
    metadata.update(
        {
            "raw_model_response_sha256": hashlib.sha256(
                output.final_text.encode("utf-8")
            ).hexdigest(),
            "final_text_projection": "environment_executed_action",
        }
    )
    return replace(output, final_text=action, metadata=metadata)


def _raw_model_response(result: AgentResult) -> str:
    if result.turns:
        content = getattr(result.turns[-1].generation_response, "content", None)
        if isinstance(content, str):
            return content
    return result.final_text


def _solution_text(value: str) -> str:
    matches = _PROGRAM_BLOCK.findall(value)
    if len(matches) == 1 and matches[0].strip():
        return matches[0].strip()
    return value.strip()


def _observation_text(value: object) -> str:
    if isinstance(value, str):
        return value[:8_000]
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)[:8_000]


def _candidate_changes_summary(output: AgentResult) -> str:
    if not output.turns:
        return "Unknown changes"
    value = output.turns[-1].environment_transition.metadata.get("math_changes_summary")
    return value if isinstance(value, str) and value.strip() else "Unknown changes"


def _scalar_metadata(value: Mapping[str, object]) -> dict[str, object]:
    return {
        key: item
        for key, item in value.items()
        if isinstance(key, str)
        and (
            item is None
            or isinstance(item, (bool, int, str))
            or (isinstance(item, float) and math.isfinite(item))
        )
    }


def _candidate_id_for_program(state: _SearchState, program_id: str) -> str | None:
    assert state.program_sources is not None
    assert state.results is not None
    direct = state.program_sources.get(program_id)
    if direct in state.results:
        return direct
    programs = _programs(state.database)
    seen: set[str] = set()
    cursor = programs.get(program_id)
    while cursor is not None and cursor.id not in seen:
        seen.add(cursor.id)
        direct = state.program_sources.get(cursor.id)
        if direct in state.results:
            return direct
        cursor = programs.get(getattr(cursor, "parent_id", None))
    if program_id in programs:
        solution = programs[program_id].solution
        for candidate_id, result in state.results.items():
            if _solution_text(result.final_text) == solution:
                return candidate_id
    return None
