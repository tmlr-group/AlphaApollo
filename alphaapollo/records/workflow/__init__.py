"""Public Workflow record types; execution lives in alphaapollo.workflows."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "StepResult",
    "WorkflowResumeStep",
    "RESULT_SCHEMA_VERSION",
    "RunRecord",
    "load_run_record",
    "ScoredTask",
    "WorkflowInput",
    "WorkflowResult",
]

_EXPORTS = {
    "WorkflowStepOutput": "models",
    "WorkflowInput": "models",
    "StepResult": "models",
    "WorkflowResumeStep": "models",
    "WorkflowResult": "models",
    "ScoredTask": "summary",
    "RESULT_SCHEMA_VERSION": "summary",
    "RunRecord": "summary",
    "_record_payload": "storage",
    "_write_result": "storage",
    "_write_json": "storage",
    "_record_schema_compatible": "storage",
    "_load_record": "storage",
    "_run_record_from_data": "storage",
    "load_run_record": "storage",
    "_PLAN_MODE_FIELDS": "summary",
    "_problem_fingerprint": "summary",
    "_failure_record": "summary",
}


def __getattr__(name: str) -> Any:
    owner = _EXPORTS.get(name)
    if owner is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{owner}"), name)
    globals()[name] = value
    return value
