"""Authorized model profile and configuration display."""

from __future__ import annotations

from alphaapollo.task_service.display_data import pick, scalar, text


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
