"""Authorized display fields, never the forensic viewer's raw records."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .storage import read_json, read_records


def pick(value, keys):
    # Scalar fields only: nested arbitrary metadata must never cross this boundary.
    return {key: scalar(value.get(key)) for key in keys} if isinstance(value, dict) else {}


def scalar(value):
    if isinstance(value, str):
        return text(value)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return value
    return None


def profile_view(value):
    return {
        **pick(value, ("backend", "served_model", "context_tokens")),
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
        "client": pick(options, ("timeout", "max_retries", "max_concurrency")),
        "profile": profile_view(profile),
        "scope": "One admitted task, one input, one client request. "
        "Other server clients are independent.",
    }


def identity(local, response):
    model = response.get("backend_metadata", {}).get("local_identity", {})
    verified = model.get("locally_verified", {})
    reported = model.get("server_reported", {})
    manifest = model.get("server_manifest", {})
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
                ("ctx_size", "parallel", "n_gpu_layers_requested", "threads", "predict", "seed"),
            ),
        },
        "tokenizer_identity": text(model.get("tokenizer_identity")),
        "acceleration": None,
        "loaded_weights_attestation": None,
        "response_model": text(response.get("backend_metadata", {}).get("model")),
        "notes": "Null means unavailable. File verification and server reports "
        "are distinct; no loaded-weight attestation. Acceleration is not in these records.",
    }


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
                        "tools": [
                            {
                                "requested_name": text(tool.get("function", {}).get("name")),
                                "execution_status": "not projected",
                            }
                            for tool in response.get("tool_calls", [])[:32]
                            if isinstance(tool, dict)
                        ],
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
