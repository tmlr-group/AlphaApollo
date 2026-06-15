"""Serializable agentic orchestration contracts for Phase 4 workflows."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

JsonMapping = Mapping[str, Any]

__all__ = [
    "AgenticAnswer",
    "AgenticAuditTrail",
    "AgenticQueryPlan",
    "AgenticRunResult",
    "AgenticToolStep",
    "AuditEvent",
    "SpecialistResult",
]


def _is_pandas_dataframe(value: Any) -> bool:
    return value.__class__.__module__.startswith("pandas") and value.__class__.__name__ == "DataFrame"


def _is_pandas_series(value: Any) -> bool:
    return value.__class__.__module__.startswith("pandas") and value.__class__.__name__ == "Series"


def _is_numpy_array(value: Any) -> bool:
    return value.__class__.__module__.startswith("numpy") and hasattr(value, "tolist")


def _is_numpy_scalar(value: Any) -> bool:
    return value.__class__.__module__.startswith("numpy") and hasattr(value, "item")


def _primitive(value: Any) -> Any:
    """Convert common scalar objects into JSON-friendly primitives."""

    if value is None or isinstance(value, str | int | float | bool):
        return value
    if _is_numpy_scalar(value):
        return value.item()
    return value


def _frame_to_records(frame: Any) -> dict[str, Any]:
    normalized = frame.copy()
    normalized.index = normalized.index.map(str)
    normalized.columns = normalized.columns.map(str)
    return {
        "index": [str(index) for index in normalized.index],
        "columns": [str(column) for column in normalized.columns],
        "records": [
            {str(column): _to_jsonable(value) for column, value in row.items()}
            for row in normalized.to_dict(orient="records")
        ],
    }


def _series_to_mapping(series: Any) -> dict[str, Any]:
    normalized = series.copy()
    normalized.index = normalized.index.map(str)
    return {str(index): _to_jsonable(value) for index, value in normalized.items()}


def _array_to_jsonable(array: Any) -> Any:
    return _to_jsonable(array.tolist())


def _mapping_to_dict(mapping: Mapping[Any, Any]) -> dict[str, Any]:
    return {str(key): _to_jsonable(value) for key, value in mapping.items()}


def _to_jsonable(value: Any) -> Any:
    """Convert public contract payloads into JSON-safe Python containers."""

    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    if _is_pandas_dataframe(value):
        return _frame_to_records(value)
    if _is_pandas_series(value):
        return _series_to_mapping(value)
    if _is_numpy_array(value):
        return _array_to_jsonable(value)
    if isinstance(value, Mapping):
        return _mapping_to_dict(value)
    if isinstance(value, tuple | list):
        return [_to_jsonable(item) for item in value]
    return _primitive(value)


@dataclass(frozen=True)
class AgenticToolStep:
    """One deterministic specialist tool invocation within an agentic query plan."""

    step_id: str
    specialist: str
    action: str
    inputs: Mapping[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    purpose: str = ""
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "specialist": self.specialist,
            "action": self.action,
            "inputs": _mapping_to_dict(self.inputs),
            "depends_on": list(self.depends_on),
            "purpose": self.purpose,
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class AgenticQueryPlan:
    """Typed decomposition of a natural-language biology question."""

    question: str
    steps: tuple[AgenticToolStep, ...] = ()
    assumptions: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "steps": [_to_jsonable(step) for step in self.steps],
            "assumptions": list(self.assumptions),
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class SpecialistResult:
    """Structured result returned by one offline specialist lane."""

    specialist: str
    step_id: str
    status: str
    summary: str
    artifacts: Mapping[str, Any] = field(default_factory=dict)
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "specialist": self.specialist,
            "step_id": self.step_id,
            "status": self.status,
            "summary": self.summary,
            "artifacts": _mapping_to_dict(self.artifacts),
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class AgenticAnswer:
    """Deterministic synthesized answer from ordered specialist results."""

    question: str
    answer: str
    specialist_summaries: Mapping[str, str] = field(default_factory=dict)
    evidence: Mapping[str, Any] = field(default_factory=dict)
    conflicts: tuple[Mapping[str, Any], ...] = ()
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "specialist_summaries": _mapping_to_dict(self.specialist_summaries),
            "evidence": _mapping_to_dict(self.evidence),
            "conflicts": [_to_jsonable(conflict) for conflict in self.conflicts],
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class AuditEvent:
    """A deterministic audit event emitted during agentic orchestration."""

    event_id: str
    event_type: str
    step_id: str | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)
    provenance: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "step_id": self.step_id,
            "payload": _mapping_to_dict(self.payload),
            "provenance": list(self.provenance),
        }


@dataclass(frozen=True)
class AgenticAuditTrail:
    """Structured audit history for a question, plan, events, and final answer."""

    question: str
    plan: AgenticQueryPlan | None = None
    events: tuple[AuditEvent, ...] = ()
    final_answer: Mapping[str, Any] | None = None
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "plan": _to_jsonable(self.plan) if self.plan is not None else None,
            "events": [_to_jsonable(event) for event in self.events],
            "final_answer": _mapping_to_dict(self.final_answer) if self.final_answer is not None else None,
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class AgenticRunResult:
    """Final structured result from a complete agentic run."""

    question: str
    plan: AgenticQueryPlan
    specialist_results: tuple[Any, ...] = ()
    answer: Any | None = None
    audit_trail: AgenticAuditTrail | None = None
    provenance: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "plan": self.plan.to_dict(),
            "specialist_results": [_to_jsonable(result) for result in self.specialist_results],
            "answer": _to_jsonable(self.answer),
            "audit_trail": self.audit_trail.to_dict() if self.audit_trail is not None else None,
            "provenance": list(self.provenance),
            "warnings": list(self.warnings),
        }
