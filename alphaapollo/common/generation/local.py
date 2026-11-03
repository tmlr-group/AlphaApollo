"""Opt-in admission and evidence for the small llama.cpp development profile.

This is policy around the existing adapter, not a serving engine or memory sandbox.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit

from alphacore.hashing import file_sha256 as file_sha256

from alphaapollo.common.generation.base import GenerationError, with_backend_metadata

LIMIT_CEILINGS = {
    "concurrency": 4,
    "output_tokens": 256,
    "turns": 1,
    "timeout_s": 60,
    "inputs": 128,
    "total_output_tokens": 30720,
    "experiment_s": 2700,
}
_EPHEMERAL = {"artifact_path", "server_manifest", "dispatch_deadline"}


def bounded(value: object, maximum: float, name: str, *, integer: bool = True) -> None:
    kind = int if integer else (int, float)
    if isinstance(value, bool) or not isinstance(value, kind):
        raise ValueError(
            f"local profile {name} must be a {'positive integer' if integer else 'number'}"
        )
    if not math.isfinite(value) or not 0 < value <= maximum:
        raise ValueError(f"local profile {name} must be in (0, {maximum}]")


def validate_profile(profile: Mapping) -> None:
    required = {"backend", "served_model", "artifact", "context_tokens", "limits"}
    if not isinstance(profile, Mapping) or required - profile.keys():
        raise ValueError(
            "local_profile requires backend, served_model, artifact, context_tokens, limits"
        )
    if profile.keys() - required - _EPHEMERAL - {"mode"}:
        raise ValueError("unsupported local_profile options")
    if profile.get("mode") not in {None, "read_only_tools", "scoped_tools", "approved_python"}:
        raise ValueError("unsupported local profile mode")
    if profile["backend"] != "llama.cpp":
        raise ValueError("local_profile currently supports llama.cpp only")
    if not isinstance(profile["served_model"], str) or not profile["served_model"].strip():
        raise ValueError("local_profile.served_model must be nonempty")
    artifact = profile["artifact"]
    keys = {"source", "revision", "filename", "sha256", "quantization"}
    if not isinstance(artifact, Mapping) or set(artifact) != keys:
        raise ValueError(
            "local_profile.artifact requires source/revision/filename/sha256/quantization"
        )
    if any(not isinstance(v, str) or not v.strip() for v in artifact.values()):
        raise ValueError("local_profile.artifact values must be nonempty strings")
    if len(artifact["sha256"]) != 64 or any(
        c not in "0123456789abcdef" for c in artifact["sha256"]
    ):
        raise ValueError("local_profile.artifact.sha256 must be a lowercase SHA-256")
    bounded(profile["context_tokens"], 4096, "context_tokens")
    limits = profile["limits"]
    if not isinstance(limits, Mapping) or set(limits) != set(LIMIT_CEILINGS):
        raise ValueError(f"local_profile.limits must contain {sorted(LIMIT_CEILINGS)}")
    for name, maximum in LIMIT_CEILINGS.items():
        if name == "turns" and profile.get("mode") in {
            "read_only_tools",
            "scoped_tools",
            "approved_python",
        }:
            maximum = 4
        bounded(limits[name], maximum, f"limits.{name}")
    if limits["output_tokens"] >= profile["context_tokens"]:
        raise ValueError("local output limit must leave room for input in the server context")
    for key in ("artifact_path", "server_manifest"):
        if profile.get(key) is not None and (
            not isinstance(profile[key], str) or not Path(profile[key]).is_absolute()
        ):
            raise ValueError(f"local_profile.{key} must be an absolute local path")
    if profile.get("dispatch_deadline") is not None:
        bounded(profile["dispatch_deadline"], float("1e12"), "dispatch_deadline", integer=False)
        if profile["dispatch_deadline"] > time.monotonic() + limits["experiment_s"]:
            raise ValueError("dispatch deadline exceeds the profile experiment budget")


def validate_transport(profile: Mapping, options: Mapping) -> None:
    validate_profile(profile)
    url = urlsplit(options["base_url"])
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "::1"}
        or url.path.rstrip("/") != "/v1"
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError("local profile requires an explicit http loopback /v1 endpoint")
    if options.get("api_key", "EMPTY") != "EMPTY":
        raise ValueError("local profile uses api_key=EMPTY; credentials are unsupported")
    if options.get("max_retries", 3) != 0 or options.get("return_token_ids", False):
        raise ValueError("local profile requires max_retries=0 and return_token_ids=false")
    bounded(options.get("max_concurrency", 1), profile["limits"]["concurrency"], "concurrency")
    bounded(options.get("timeout", 300), profile["limits"]["timeout_s"], "timeout", integer=False)


def validate_request(
    profile: Mapping, model: str, sampling: object, provider_options: Mapping
) -> None:
    if model != profile["served_model"]:
        raise ValueError("requested model differs from local_profile.served_model")
    bounded(sampling.max_tokens, profile["limits"]["output_tokens"], "max_tokens")
    if set(provider_options) - {"seed"} or (
        "seed" in provider_options
        and (
            isinstance(provider_options["seed"], bool)
            or not isinstance(provider_options["seed"], int)
        )
    ):
        raise ValueError(
            "local profile does not support provider_options; use declared sampling fields"
        )


def validate_batch(profile: Mapping, requests: Sequence) -> None:
    bounded(len(requests), profile["limits"]["inputs"], "batch inputs")
    for request in requests:
        validate_request(profile, request.model, request.sampling, request.provider_options)
        if request.tools and profile.get("mode") not in {
            "read_only_tools",
            "scoped_tools",
            "approved_python",
        }:
            raise ValueError("local development profile does not support tools")
        if profile.get("mode") in {"read_only_tools", "scoped_tools", "approved_python"}:
            from alphaapollo.common.execution.tools.readonly import READ_ONLY_TOOL_IDS
            from alphaapollo.common.execution.tools.scoped import SCOPED_TOOL_IDS

            allowed = SCOPED_TOOL_IDS if profile["mode"] == "scoped_tools" else READ_ONLY_TOOL_IDS
            if profile["mode"] == "approved_python":
                from alphaapollo.common.execution.tools.approved_python import PYTHON_TOOL_IDS

                allowed = PYTHON_TOOL_IDS

            if any(t.get("function", {}).get("name") not in allowed for t in request.tools):
                raise ValueError("local read-only profile received an unauthorized tool schema")
    bounded(
        sum(r.sampling.max_tokens for r in requests),
        profile["limits"]["total_output_tokens"],
        "batch reserved output tokens",
    )


class LocalBudgetExceeded(GenerationError):
    """No new HTTP request was dispatched by this worker."""


class LocalModelMismatch(GenerationError):
    """The server reported a different model than the local profile requested."""


class LocalModelUnknown(GenerationError):
    """The response omitted the required local model identifier."""


def check_deadline(profile: Mapping) -> None:
    deadline = profile.get("dispatch_deadline")
    if deadline is not None and time.monotonic() >= deadline:
        raise LocalBudgetExceeded(
            "local dispatch budget exhausted; no new request sent; "
            "prior server computation may continue"
        )


def stable_profile(profile: Mapping) -> dict:
    def plain(value):
        return {k: plain(v) for k, v in value.items()} if isinstance(value, Mapping) else value

    return {k: plain(v) for k, v in profile.items() if k not in _EPHEMERAL}


def server_properties(base_url: str, timeout: float = 2) -> dict:
    """Optional llama.cpp evidence; no model-list API is required for generation."""

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(
            base_url.removesuffix("/").removesuffix("/v1") + "/props", timeout=timeout
        ) as response:
            payload = response.read(1024 * 1024 + 1)
        if len(payload) > 1024 * 1024:
            return {"status": "unavailable"}
        raw = json.loads(payload)
        if not isinstance(raw, dict):
            return {"status": "unavailable"}
        settings = raw.get("default_generation_settings") or {}
        template = raw.get("chat_template")
        return {
            "status": "server_reported",
            "model_path": raw.get("model_path"),
            "total_slots": raw.get("total_slots"),
            "context_tokens": settings.get("n_ctx") if isinstance(settings, dict) else None,
            "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest()
            if isinstance(template, str)
            else None,
        }
    except (OSError, ValueError, urllib.error.HTTPError):
        return {"status": "unavailable"}


def local_identity(profile: Mapping, base_url: str, *, execution_control=None) -> dict:
    """Keep declared, filesystem-verified and server-reported claims distinct."""
    verified = {"artifact_sha256": None, "artifact_bytes": None}
    checks = {"check": execution_control.check} if execution_control is not None else {}
    path = profile.get("artifact_path")
    if path:
        digest = file_sha256(Path(path), **checks)
        if digest != profile["artifact"]["sha256"]:
            raise ValueError("local artifact checksum mismatch; generation refused")
        verified.update(artifact_sha256=digest, artifact_bytes=Path(path).stat().st_size)
    timeout = 2
    if execution_control is not None:
        remaining = execution_control.remaining_seconds()
        if remaining is not None:
            timeout = min(timeout, remaining)
    reported = server_properties(base_url, timeout)
    if execution_control is not None:
        execution_control.check()
    if (
        reported.get("context_tokens") is not None
        and reported["context_tokens"] != profile["context_tokens"]
    ):
        raise ValueError(
            "server context differs from local profile; inspect /props and startup settings"
        )
    reported_path = reported.get("model_path")
    if path and reported_path and Path(path).resolve() != Path(reported_path).resolve():
        raise ValueError("server reports a different model file; generation refused")
    manifest = None
    if profile.get("server_manifest"):
        manifest_path = Path(profile["server_manifest"])
        raw = json.loads(manifest_path.read_text())
        # A retained manifest is a local observation, not server authentication.
        manifest = {
            "sha256": file_sha256(manifest_path, **checks),
            "backend_version": raw.get("backend_version"),
            "pid": raw.get("pid"),
            "serving": raw.get("serving"),
        }
    return {
        "declared": stable_profile(profile),
        "locally_verified": verified,
        "server_reported": reported,
        "server_manifest": manifest,
        "tokenizer_identity": "embedded in GGUF; bound by verified artifact checksum"
        if path
        else None,
        "loaded_weights_attestation": None,
    }


def diagnose_exception(exc: Exception) -> dict:
    """Messages intentionally omit provider exception bodies, URLs and prompts."""
    name = type(exc).__name__
    category, message = {
        "APITimeoutError": (
            "timeout",
            "Request timed out; check server load/timeout. Server cancellation is unconfirmed.",
        ),
        "APIConnectionError": (
            "transport",
            "Local server unreachable; check process, loopback port and readiness.",
        ),
        "NotFoundError": (
            "model_unavailable",
            "Model or route unavailable; verify served identifier and /v1 endpoint.",
        ),
        "BadRequestError": (
            "provider_rejected",
            "Provider rejected the request; verify supported options and model.",
        ),
        "GenerationError": (
            "invalid_response",
            "Generation contract failed; inspect local server and trajectory evidence.",
        ),
        "ValueError": (
            "configuration",
            "Local admission failed; check profile bounds, model identity and server context.",
        ),
        "ConfigError": (
            "configuration",
            "Invalid workflow/profile; validate effective settings before generation.",
        ),
        "LocalBudgetExceeded": (
            "dispatch_budget",
            "Dispatch budget exhausted. Prior server computation may continue.",
        ),
        "LocalModelMismatch": (
            "model_mismatch",
            "Response model differs from the profile; verify the server alias. "
            "This endpoint may ignore requested model selection.",
        ),
        "LocalModelUnknown": (
            "model_identity_unavailable",
            "Response omitted its model identifier; local profile requires a verifiable alias.",
        ),
    }.get(
        name,
        (
            "execution",
            "Execution failed; inspect task-owned evidence; request accounting may be unavailable.",
        ),
    )
    return {"status": "failed", "category": category, "exception_type": name, "message": message}


def validate_response(profile, response, identity):
    """Apply Apollo's local answer/tool admission after shared transport decoding."""
    if not response.content.strip() and not (
        profile.get("mode") in {"read_only_tools", "scoped_tools", "approved_python"}
        and response.tool_calls
    ):
        raise GenerationError("local model returned no usable text")
    if not response.backend_metadata.get("model"):
        raise LocalModelUnknown("local model identity unavailable")
    if response.backend_metadata.get("model") != profile["served_model"]:
        raise LocalModelMismatch("response model does not match the local profile")
    return with_backend_metadata(response, {"local_identity": copy.deepcopy(identity)})


def request_options(profile, request):
    """The selected Apollo runtime admits one scoped/approved tool per turn."""
    if profile.get("mode") in {"scoped_tools", "approved_python"} and request.tools:
        return {"parallel_tool_calls": False}
    return {}
