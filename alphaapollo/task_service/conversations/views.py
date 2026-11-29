"""Authorized display of immutable conversation context."""

from __future__ import annotations

from alphaapollo.records.trajectory.recorder import sanitize_capture_value
from alphaapollo.task_service.display_data import pick, scalar, text


def context_projection(record):
    """Only context display fields, with the existing capture redaction policy."""
    if not isinstance(record, dict):
        raise ValueError("Context report is malformed")
    value = pick(record, ("version", "plan_sha256", "summary"))
    for key, fields in {
        "requests": (
            "input_tokens",
            "uncompacted_tokens",
            "budget_tokens",
            "output_reserved",
            "margin_tokens",
            "counter",
            "status",
            "error",
            "compacted",
            "messages_sha256",
        ),
        "sources": ("task_id", "sha256"),
        "omitted": ("task_id", "reason"),
    }.items():
        rows = record.get(key, [])
        if not isinstance(rows, list) or len(rows) > 128:
            raise ValueError("Context report rows are malformed")
        value[key] = [pick(row, fields) for row in rows]
    value["summary_cost"] = pick(record.get("summary_cost"), ("model_requests", "token_usage"))
    value["settings"] = pick(record.get("settings"), ("enabled", "budget_tokens", "constraints"))
    value["source_range"] = [text(v) for v in record.get("source_range", []) if isinstance(v, str)][
        :32
    ]
    notes = record.get("memory", [])
    if not isinstance(notes, list) or len(notes) > 8:
        raise ValueError("Context report memory is malformed")
    value["memory"] = [
        {"id": scalar(n.get("id")), "entry": pick(n.get("entry"), ("kind", "content", "lifetime"))}
        for n in notes
        if isinstance(n, dict)
    ]
    return sanitize_capture_value(value)[0]
