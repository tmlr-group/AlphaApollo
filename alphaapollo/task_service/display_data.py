"""Authorized display fields, never the forensic viewer's raw records."""

from __future__ import annotations

import math

from alphaapollo.records.trajectory.recorder import sanitize_capture_value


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


def pick(value, keys):
    # Scalar fields only: nested arbitrary metadata must never cross this boundary.
    return {key: scalar(value.get(key)) for key in keys} if isinstance(value, dict) else {}


def scalar(value):
    if isinstance(value, str):
        return text(value)
    if isinstance(value, (int, float)):
        try:
            if math.isfinite(value):
                return value
        except OverflowError as exc:
            raise ValueError("Evidence number exceeds the display range") from exc
    return None


def profile_view(value):
    return {
        **pick(value, ("backend", "served_model", "context_tokens", "mode")),
        "artifact": pick(
            value.get("artifact"), ("source", "revision", "filename", "sha256", "quantization")
        ),
        "limits": pick(
            value.get("limits"),
            (
                "concurrency",
                "output_tokens",
                "turns",
                "timeout_s",
                "inputs",
                "total_output_tokens",
                "experiment_s",
            ),
        ),
    }


def text(value, limit=16000):
    return value[:limit] if isinstance(value, str) else None


def settings(raw):
    """Only the supported local profile's public configuration knobs."""
    runtime = next(iter(raw.get("runtimes", {}).values()), {}).get("options", {})
    backend = runtime.get("backend", {})
    options = backend.get("options", {})
    profile = options.get("local_profile", {})
    return {
        "model": text(runtime.get("model")),
        "backend": text(backend.get("type")),
        "sampling": pick(runtime.get("sampling"), ("temperature", "max_tokens", "top_p", "seed")),
        "max_turns": scalar(runtime.get("max_turns")),
        "client": pick(options, ("timeout", "max_retries", "max_concurrency", "stream")),
        "profile": profile_view(profile),
        "scope": "One admitted task, one input; each turn makes one client request. "
        "Other server clients are independent.",
        "workspace": {
            "mode": text(raw.get("workspace", {}).get("mode")),
            "max_tool_calls": scalar(raw.get("workspace", {}).get("max_tool_calls")),
            "files": pick(
                raw.get("workspace", {}).get("files"),
                list(raw.get("workspace", {}).get("files", {}))[:32],
            ),
        }
        if isinstance(raw.get("workspace", {}).get("files", {}), dict)
        else {},
    }
