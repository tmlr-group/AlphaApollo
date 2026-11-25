# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""The Agentic run outcome contract and its validation primitives."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from alphacore.artifacts.schemas import require_json_value

if TYPE_CHECKING:
    pass


class AgenticRunFailure(RuntimeError):
    """Agent episode failure carrying the JSON evidence completed before it failed."""

    def __init__(self, message: str, *, evidence: Mapping[str, Any]) -> None:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("AgenticRunFailure message must be non-empty")
        self.evidence = MappingProxyType(
            _json_mapping(evidence, path="$.agentic_run_failure.evidence")
        )
        trajectory = self.evidence.get("trajectory", {})
        turns = trajectory.get("turns") if isinstance(trajectory, Mapping) else None
        self.usage = MappingProxyType(
            agent_usage(turn.get("generation_response", {}).get("usage", {}) for turn in turns)
            if isinstance(turns, list)
            and all(
                isinstance(turn, Mapping) and isinstance(turn.get("generation_response"), Mapping)
                for turn in turns
            )
            else {}
        )
        super().__init__(message.strip())


def agent_usage(records: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Count each projected response once and normalize Pi's token field names."""
    usage: dict[str, int] = {"agent_turns": 0}
    for raw in records:
        usage["agent_turns"] += 1
        if not isinstance(raw, Mapping):
            continue
        values = dict(raw)
        if "prompt_tokens" not in values and "input" in values:
            parts = [values.get(key, 0) for key in ("input", "cacheRead", "cacheWrite")]
            if all(type(value) is int and value >= 0 for value in parts):
                values["prompt_tokens"] = sum(parts)
        if "completion_tokens" not in values and "output" in values:
            values["completion_tokens"] = values["output"]
        for key, value in values.items():
            if isinstance(key, str) and type(value) is int and value >= 0:
                usage[key] = usage.get(key, 0) + value
    return usage


CONTEXT_EXHAUSTED_AFTER_COMPACTION = "context_exhausted_after_compaction"


def context_exhaustion_stop(exc: BaseException) -> AgenticRunOutcome | None:
    """Score a context exhausted despite enabled compaction as a method budget stop.

    The runtime's declared context management is part of the method under test
    (AlphaDiana-dev#332): a prompt it can no longer fit is the method's failure,
    not infrastructure. Any other failure, or an incomplete record, returns None.
    """

    failure: AgenticRunFailure | None = None
    detail: object = None
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if failure is None and isinstance(current, AgenticRunFailure):
            failure = current
        detail = getattr(current, "context_exhaustion", None)
        if detail is not None:
            break
        current = current.__cause__ or current.__context__
    if not isinstance(detail, Mapping):
        return None
    limit = detail.get("context_limit")
    used = detail.get("prompt_tokens")
    compaction = detail.get("compaction")
    if (
        type(limit) is not int
        or type(used) is not int
        or limit < 1
        or used < limit
        or not isinstance(compaction, Mapping)
        or compaction.get("enabled") is not True
    ):
        return None
    evidence = dict(failure.evidence) if failure is not None else {}
    evidence["context_exhaustion"] = dict(detail)
    evidence["method_budget"] = {
        "kind": "context_tokens",
        "limit": limit,
        "used": used,
        "exhausted": True,
    }
    return AgenticRunOutcome(
        termination_reason=CONTEXT_EXHAUSTED_AFTER_COMPACTION,
        usage=dict(failure.usage) if failure is not None else {},
        evidence=evidence,
    )


def _non_negative_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive_int(value: object, *, name: str) -> int:
    normalized = _non_negative_int(value, name=name)
    if normalized == 0:
        raise ValueError(f"{name} must be positive")
    return normalized


def _json_mapping(value: Mapping[str, Any], *, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping")
    copied = deepcopy(dict(value))
    require_json_value(copied, path=path)
    return copied


@dataclass(frozen=True, slots=True)
class AgenticRunOutcome:
    """Reasoning-independent result of one injected Agent episode runner."""

    termination_reason: str
    usage: Mapping[str, int] = field(default_factory=dict)
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.termination_reason, str) or not self.termination_reason.strip():
            raise ValueError("termination_reason must be a non-empty string")
        if not isinstance(self.usage, Mapping):
            raise TypeError("usage must be a mapping")
        usage: dict[str, int] = {}
        for key, value in self.usage.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("usage keys must be non-empty strings")
            usage[key] = _non_negative_int(value, name=f"usage.{key}")
        evidence = _json_mapping(self.evidence, path="$.evidence")
        object.__setattr__(self, "termination_reason", self.termination_reason.strip())
        object.__setattr__(self, "usage", MappingProxyType(usage))
        object.__setattr__(self, "evidence", MappingProxyType(evidence))
