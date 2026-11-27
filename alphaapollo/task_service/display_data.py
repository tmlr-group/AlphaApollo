"""Authorized display fields, never the forensic viewer's raw records."""

from __future__ import annotations

import json
import math
from pathlib import Path

from alphaapollo.records.trajectory.recorder import sanitize_capture_value
from alphaapollo.task_service.storage import read_json, read_records
from alphaapollo.tool_execution.environments.default.outcome import tool_call_metadata_rows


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


def identity(local, response):
    model = response.get("backend_metadata", {}).get("local_identity", {})
    verified = model.get("locally_verified", {})
    reported = model.get("server_reported", {})
    manifest = model.get("server_manifest", {})
    if manifest is None:
        manifest = {}
    return {
        "config_digest": text(local.get("config_digest")),
        "apollo": pick(local.get("apollo"), ("revision", "dirty", "distribution", "editable")),
        "python": pick(local.get("python"), ("version", "architecture")),
        "hardware": pick(local.get("hardware"), ("architecture", "macos", "chip", "memory_bytes")),
        "declared_model": profile_view(model.get("declared", {})),
        "locally_verified": pick(verified, ("artifact_sha256", "artifact_bytes")),
        "server_reported": pick(
            reported, ("status", "model", "context_tokens", "total_slots", "chat_template_sha256")
        ),
        "server_manifest": {
            **pick(manifest, ("sha256", "backend_version")),
            "serving": pick(
                manifest.get("serving", {}),
                (
                    "ctx_size",
                    "parallel",
                    "n_gpu_layers_requested",
                    "threads",
                    "predict",
                    "seed",
                    "cache_ram_mib",
                    "sleep_idle_seconds",
                ),
            ),
        },
        "tokenizer_identity": text(model.get("tokenizer_identity")),
        "acceleration": None,
        "loaded_weights_attestation": None,
        "response_model": text(response.get("backend_metadata", {}).get("model")),
        "notes": "Null means unavailable. File verification and server reports "
        "are distinct; no loaded-weight attestation. Acceleration is not in these records.",
    }


def tool_arguments(value):
    value = text(value)
    if value is None:
        return None
    try:
        parsed = json.loads(value)
    except (ValueError, RecursionError):
        _, flags, _ = sanitize_capture_value(value.replace('"', ""))
        return "[Sensitive partial arguments withheld]" if flags else value
    sanitized, flags, _ = sanitize_capture_value(parsed)
    return json.dumps(sanitized) if flags else value


def tool_projection(response, transition):
    """Project only call arguments and the matching canonical tool outcome."""
    metadata = transition.get("metadata", {})
    legacy_rejection = {}
    if (
        isinstance(metadata, dict)
        and "tool_request" not in metadata
        and "tool_invocations_schema_version" not in metadata
    ):
        error = metadata.get("tool_error")
        if isinstance(error, dict) and error.get("stage") == "parse":
            if error.get("attempted") is False:
                legacy_rejection = error
    rows = {}
    for row in tool_call_metadata_rows(metadata):
        request = row.get("tool_request", {})
        if isinstance(request.get("call_id"), str):
            rows[request["call_id"]] = row
    calls = response.get("tool_calls", [])
    if not isinstance(calls, list) or len(calls) > 32:
        raise ValueError("unsupported tool projection")
    result = []
    for call in calls:
        call_id = call.get("id")
        name = call.get("function", {}).get("name")
        row = rows.get(call_id) if isinstance(call_id, str) else None
        request = row.get("tool_request", {}) if row is not None else {}
        executed = row.get("tool_response", {}) if row is not None else {}
        error = row.get("tool_error", {}) if row is not None else legacy_rejection
        matching = (
            isinstance(call_id, str)
            and request.get("call_id") == call_id
            and request.get("tool_id") == name
        )
        attempted = (
            matching and executed.get("call_id") == call_id and executed.get("tool_id") == name
        )
        status = "awaiting validation"
        if attempted:
            status = "completed" if executed.get("exit_code") == 0 else "failed"
        elif matching and error:
            status = "rejected"
        elif error.get("stage") == "parse" and not error.get("attempted", False):
            status = "rejected"
        elif transition:
            status = "not executed"
        result.append(
            {
                "call_id": text(call_id),
                "name": text(call.get("function", {}).get("name")),
                "arguments": tool_arguments(call.get("function", {}).get("arguments")),
                "status": status,
                "attempted": attempted,
                "result": pick(executed, ("stdout", "stderr", "exit_code")) if attempted else None,
                "error": pick(error, ("stage", "code", "message", "attempted"))
                if matching or status == "rejected"
                else None,
            }
        )
    return sanitize_capture_value(result)[0]


def project_run(directory: Path) -> dict:
    result = {
        "outputs": [],
        "trajectory": [],
        "usage": None,
        "identity": {},
        "settings": {},
        "notices": [],
    }
    try:
        records = read_records(directory, "workflow_results.jsonl")
        trajectories = read_records(directory, "trajectories.jsonl")
        local = read_json(directory, "local-run.json")
        if not isinstance(local, dict):
            raise ValueError("invalid local record")
        refs = {row.get("task_id") for row in trajectories}
        if (
            not records
            or not trajectories
            or len(refs) != len(trajectories)
            or any(row.get("workflow_result_schema_version") != 1 for row in records)
            or any(row.get("agent_trajectory_schema_version") != 1 for row in trajectories)
            or any(not 1 <= len(row.get("turns", [])) <= 128 for row in trajectories)
            or any(
                row.get("status") != "completed"
                or not row.get("trajectory_refs")
                or not set(row["trajectory_refs"]).issubset(refs)
                for row in records
            )
        ):
            raise ValueError("incomplete result/trajectory references")
        used = {ref for row in records for ref in row["trajectory_refs"]}
        if used != refs or any(
            row.get("output", {}).get("trajectory_ref") not in refs for row in records
        ):
            raise ValueError("unreferenced or inconsistent trajectory")
        if local.get("status") != "completed":
            raise ValueError("run did not record completed local evidence")
        result["settings"] = settings(local.get("effective_configuration", {}))
        responses = []
        for row in records:
            output = row.get("output") or {}
            result["outputs"].append(
                {
                    "input_id": text(row.get("input_id")),
                    "input": text(output.get("metadata", {}).get("environment_user_prompt")),
                    "text": text(output.get("final_text")),
                    "status": row["status"],
                    "termination_reason": text(output.get("termination_reason")),
                    "trajectory_ref": text(output.get("trajectory_ref")),
                }
            )
        for trajectory in trajectories:
            for index, turn in enumerate(trajectory["turns"]):
                response = turn.get("generation_response") or {}
                if (
                    not isinstance(response.get("content"), str)
                    or len(response.get("tool_calls", [])) > 32
                ):
                    raise ValueError("unsupported generation response")
                responses.append(response)
                result["trajectory"].append(
                    {
                        "task_id": text(trajectory.get("task_id")),
                        "turn": index + 1,
                        "output": text(response.get("content")),
                        "finish_reason": text(response.get("finish_reason")),
                        "usage": pick(
                            response.get("usage"),
                            ("prompt_tokens", "completion_tokens", "total_tokens"),
                        )
                        or None,
                        "output_truncated": trajectory.get("output_truncated") is True,
                        "request_timing": pick(
                            response.get("backend_metadata", {}).get("request_timing"),
                            ("service_s", "queue_s"),
                        ),
                        "tools": tool_projection(response, turn.get("environment_transition", {})),
                    }
                )
        if responses:
            result["identity"] = identity(local, responses[0])
            usages = [response.get("usage") for response in responses]
            fields = ("prompt_tokens", "completion_tokens", "total_tokens")
            result["usage"] = {
                field: sum(u[field] for u in usages)
                if all(
                    isinstance(u, dict) and type(u.get(field)) is int and u[field] >= 0
                    for u in usages
                )
                else None
                for field in fields
            }
        result["complete"] = True
    except (OSError, ValueError, TypeError, KeyError, AttributeError, UnicodeError, RecursionError):
        result["complete"] = False
        result["notices"].append(
            "Evidence is missing, incomplete, malformed, or exceeds the display limit. "
            "Canonical files are preserved on the server."
        )
    return result


def artifact_projection(view: dict, artifact_id: str) -> bytes:
    sections = {
        "answer": "outputs",
        "trajectory": "trajectory",
        "configuration": "settings",
        "provenance": "identity",
    }
    if artifact_id not in sections:
        raise KeyError("unknown artifact reference")
    return json.dumps(view[sections[artifact_id]], indent=2, ensure_ascii=False).encode()
