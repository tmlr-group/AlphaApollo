# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Composition-owned native Codex session for the reviewed robotics profile.

The public Codex adapter keeps its portable ``codex exec`` compatibility path.
This module owns the stricter condition: a verified app-server release, pinned
Bubblewrap mounts, one host-only Responses route, and one authenticated MCP
capability per Episode.  None of those authorities are configurable from the
sandbox or inherited from the operator's home directory.
"""

from __future__ import annotations

import math
import os
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from alphaapollo.reasoning.robotics.methods.agentic import EVALUATION_TOOL_IDS
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.agents._codex.app_server import (
    CodexAppServerSession,
)
from alphaapollo.reasoning.runtime.external.agents._codex.release import (
    verify_codex_release,
)
from alphaapollo.reasoning.runtime.external.agents._codex.subscription import (
    CHATGPT_SUBSCRIPTION_ENDPOINT_IDENTITY,
    AuthFileSubscriptionCredentialSource,
    HostCodexSubscription,
    _exchange_codex_refresh_token,
)
from alphaapollo.reasoning.runtime.external.bridge.model_proxy import (
    RESPONSES_MODEL_PROXY_DESCRIPTOR_NAME,
    RESPONSES_MODEL_PROXY_SOCKET_NAME,
    FixedHttpResponsesTransport,
    HostResponsesModelProxy,
    ResponsesFunctionTool,
    ResponsesModelProxyLimits,
)
from alphaapollo.reasoning.runtime.external.launchers.bubblewrap import (
    BubblewrapCliRunner,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalRunOutcome

__all__ = ["ReviewedCodexSession"]

REVIEWED_CODEX_PROFILE = "mcp-only-app-server-v1"
_MODEL_PROVIDER = "alphaapollo"
_REVIEWED_MODEL = "gpt-5.6-luna"
_REVIEWED_REASONING_EFFORT = "low"
_REVIEWED_SESSION_TIMEOUT_S = 900.0
_REVIEWED_PROVIDER_TIMEOUT_S = 300.0
_REVIEWED_MAX_OUTPUT_BYTES = 64 * 1024 * 1024
_MODEL_PROXY_PORT = 8765
_MODEL_PROXY_URL = f"http://127.0.0.1:{_MODEL_PROXY_PORT}/v1"
_SANDBOX_WORKSPACE = PurePosixPath("/workspace")
_SANDBOX_CODEX_HOME = PurePosixPath("/home/agent/.codex")
_API_KEY_PROVIDER_KEYS = frozenset(
    {"base_url", "api_key_env", "endpoint_identity", "request_timeout_s"}
)
_SUBSCRIPTION_PROVIDER_KEYS = frozenset(
    {"credential_source", "auth_file", "endpoint_identity", "request_timeout_s"}
)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_BUBBLEWRAP_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z")
# Stock Codex 0.151 parses MCP schemas through its bounded JsonSchema type
# before serializing the model request. These reviewed numeric constraints are
# enforced by AlphaApollo's Environment but are not model-visible in that
# pinned release, so the host compares against the same explicit projection.
_CODEX_0151_OMITTED_SCHEMA_FIELDS = frozenset(
    {"exclusiveMinimum", "maxItems", "maximum", "minItems", "minimum"}
)
_SCHEMA_MAP_CHILDREN = frozenset({"$defs", "definitions", "properties"})
_SCHEMA_SINGLE_CHILDREN = frozenset({"additionalProperties", "items"})
_SCHEMA_LIST_CHILDREN = frozenset({"allOf", "anyOf", "oneOf"})


class ReviewedCodexSession:
    """One fail-closed app-server Episode under a verified native release."""

    def __init__(
        self,
        *,
        profile: str,
        auth_mode: str,
        model: str,
        timeout_s: float,
        reasoning_effort: str,
        release_manifest: str | Path,
        release_root: str | Path,
        provider: Mapping[str, Any],
        runner: BubblewrapCliRunner,
        expected_manifest_sha256: str,
        expected_launcher_version: str,
        expected_launcher_sha256: str,
    ) -> None:
        if profile != REVIEWED_CODEX_PROFILE:
            raise ValueError(f"unsupported reviewed Codex profile {profile!r}")
        if not isinstance(auth_mode, str) or auth_mode not in {"api_key", "subscription"}:
            raise ValueError("reviewed Codex auth_mode must be exactly 'api_key' or 'subscription'")
        if model != _REVIEWED_MODEL:
            raise ValueError(f"reviewed Codex model must be {_REVIEWED_MODEL!r}")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) != _REVIEWED_SESSION_TIMEOUT_S
        ):
            raise ValueError(f"reviewed Codex timeout_s must be {_REVIEWED_SESSION_TIMEOUT_S:g}")
        if reasoning_effort != _REVIEWED_REASONING_EFFORT:
            raise ValueError(
                f"reviewed Codex reasoning_effort must be {_REVIEWED_REASONING_EFFORT!r}"
            )
        if not isinstance(runner, BubblewrapCliRunner) or not runner.strict:
            raise ValueError("reviewed Codex requires a strict Bubblewrap runner")
        if runner.max_output_bytes != _REVIEWED_MAX_OUTPUT_BYTES:
            raise ValueError(
                f"reviewed Codex Bubblewrap max_output_bytes must be {_REVIEWED_MAX_OUTPUT_BYTES}"
            )
        if runner.runtime_assets or runner.pinned_runtime_assets or runner.pass_env:
            raise ValueError("reviewed Codex runtime assets and environment are manifest-owned")
        if runner.expected_version is not None or runner.expected_executable_sha256 is not None:
            raise ValueError("reviewed Codex launcher identity is composition-owned")
        version_match = (
            _BUBBLEWRAP_VERSION.fullmatch(expected_launcher_version)
            if isinstance(expected_launcher_version, str)
            else None
        )
        if version_match is None:
            raise ValueError("reviewed Codex expected launcher version is invalid")
        if (
            not isinstance(expected_launcher_sha256, str)
            or _SHA256.fullmatch(expected_launcher_sha256) is None
        ):
            raise ValueError("reviewed Codex expected launcher SHA-256 is invalid")
        expected_launcher_version_tuple = tuple(int(part) for part in version_match.groups())
        provider_options = _provider_options(provider, auth_mode=auth_mode)
        provider_endpoint: str | None = None
        provider_authorization: str | None = None
        if auth_mode == "api_key":
            api_key = os.environ.get(provider_options["api_key_env"])
            if api_key is None or not api_key.strip():
                raise ValueError("reviewed Codex provider credential is unavailable on the host")
            provider_endpoint = _responses_endpoint(provider_options["base_url"])
            provider_authorization = f"Bearer {api_key.strip()}"
        provider_timeout_s = float(provider_options["request_timeout_s"])
        provider_identity = provider_options["endpoint_identity"]

        release = verify_codex_release(
            Path(release_manifest),
            release_root=Path(release_root),
        )
        subscription: HostCodexSubscription | None = None
        try:
            if (
                not isinstance(expected_manifest_sha256, str)
                or _SHA256.fullmatch(expected_manifest_sha256) is None
            ):
                raise ValueError(
                    "reviewed Codex expected_manifest_sha256 must be a lowercase SHA-256"
                )
            if release.manifest_sha256 != expected_manifest_sha256:
                raise ValueError("reviewed Codex release changed after composition preflight")
            pinned_runner = replace(
                runner,
                pinned_runtime_assets=release.runtime_assets,
                expected_version=expected_launcher_version_tuple,
                expected_executable_sha256=expected_launcher_sha256,
            )
            if auth_mode == "subscription":
                source = AuthFileSubscriptionCredentialSource(
                    provider_options["auth_file"],
                    refresh_callback=_exchange_codex_refresh_token,
                )
                try:
                    subscription = HostCodexSubscription(source)
                except BaseException:
                    source.close()
                    raise
        except BaseException:
            release.close()
            raise

        self._profile = profile
        self._auth_mode = auth_mode
        self._model = model
        self._timeout_s = timeout_s
        self._reasoning_effort = reasoning_effort
        self._release = release
        self._runner = pinned_runner
        self._provider_endpoint = provider_endpoint
        self._provider_authorization = provider_authorization
        self._provider_timeout_s = provider_timeout_s
        self._provider_identity = provider_identity
        self._provider_credential_source = (
            "api_key_env" if auth_mode == "api_key" else "codex_auth_file"
        )
        self._subscription = subscription
        self._app_server: CodexAppServerSession | None = None
        self._responses_proxy: HostResponsesModelProxy | None = None
        self._closed = False
        self._lock = threading.RLock()

    @property
    def release_identity(self) -> Mapping[str, Any]:
        """Return path- and credential-free release evidence for diagnostics."""

        return {
            "manifest_sha256": self._release.manifest_sha256,
            "upstream_version": self._release.upstream_version,
            "upstream_revision": self._release.upstream_revision,
            "patch_identity": self._release.patch_identity,
            "patch_sha256": self._release.patch_sha256,
            "entrypoint": self._release.entrypoint_identity,
        }

    def bind_environment_capability(
        self,
        *,
        descriptor_path: Path,
        socket_path: Path,
        public_socket_path: Path,
        episode_id: str,
        schema_sha256: str,
        tools: Sequence[Mapping[str, Any]],
    ) -> None:
        """Build both Episode UDS authorities before the app-server can start."""

        with self._lock:
            if self._closed:
                raise RuntimeError("ReviewedCodexSession is closed")
            if self._app_server is not None or self._responses_proxy is not None:
                raise RuntimeError("reviewed Codex capability is already bound")

        response_tools = _responses_tools(tools)
        workspace = descriptor_path.parent
        response_descriptor = workspace / RESPONSES_MODEL_PROXY_DESCRIPTOR_NAME
        response_socket = workspace / RESPONSES_MODEL_PROXY_SOCKET_NAME
        limits = ResponsesModelProxyLimits(request_timeout_s=self._provider_timeout_s)
        subscription_auth = self._subscription
        if self._auth_mode == "api_key":
            assert self._provider_endpoint is not None
            assert self._provider_authorization is not None
            transport = FixedHttpResponsesTransport(
                endpoint=self._provider_endpoint,
                authorization=self._provider_authorization,
                allow_insecure_loopback=_is_loopback_http(self._provider_endpoint),
            )
        else:
            if subscription_auth is None:
                raise RuntimeError("subscription authority is unavailable")
            transport = subscription_auth.transport
        try:
            proxy = HostResponsesModelProxy(
                episode_id=episode_id,
                descriptor_path=response_descriptor,
                socket_path=response_socket,
                public_socket_path=(_SANDBOX_WORKSPACE / RESPONSES_MODEL_PROXY_SOCKET_NAME),
                model=self._model,
                tools=response_tools,
                transport=transport,
                limits=limits,
            )
        except BaseException:
            transport.close()
            raise

        release = self._release
        supervisor_argv = (
            str(release.supervisor_artifact.source_path),
            "--relay",
            str(release.relay_artifact.source_path),
            "--relay-mode",
            "responses",
            "--relay-descriptor",
            str(response_descriptor),
            "--episode-id",
            episode_id,
            "--listen",
            f"127.0.0.1:{_MODEL_PROXY_PORT}",
            "--max-request-bytes",
            str(limits.max_request_body_bytes),
            "--timeout-ms",
            str(int(limits.request_timeout_s * 1000)),
            "--",
            str(release.codex_artifact.source_path),
            "app-server",
            "--stdio",
            "--strict-config",
        )
        try:
            app_server = CodexAppServerSession(
                auth_mode=self._auth_mode,
                model=self._model,
                expected_version=release.expected_version,
                expected_user_agent=release.expected_user_agent,
                reasoning_effort=self._reasoning_effort,
                launch_argv=supervisor_argv,
                model_proxy_url=_MODEL_PROXY_URL,
                model_provider=_MODEL_PROVIDER,
                mcp_relay=release.relay_artifact.sandbox_path,
                expected_codex_home=_SANDBOX_CODEX_HOME,
                timeout_s=self._timeout_s,
                subscription_auth=subscription_auth,
                process_opener=self._runner.open,
            )
            app_server.bind_environment_capability(
                descriptor_path=descriptor_path,
                socket_path=socket_path,
                public_socket_path=public_socket_path,
                episode_id=episode_id,
                schema_sha256=schema_sha256,
                tools=tools,
            )
        except BaseException:
            proxy.close()
            raise

        with self._lock:
            if self._closed:
                app_server.close()
                proxy.close()
                raise RuntimeError("ReviewedCodexSession closed while binding its capability")
            self._app_server = app_server
            self._responses_proxy = proxy

    def prepare_initial_observation(
        self,
        observation: Any,
        *,
        prompt: str,
        workspace: Path,
    ) -> str:
        """Project rich Environment content onto the bound app-server turn."""

        with self._lock:
            if self._closed:
                raise RuntimeError("ReviewedCodexSession is closed")
            app_server = self._app_server
        if app_server is None:
            raise RuntimeError(
                "reviewed Codex requires an Environment capability before preparing "
                "its initial observation"
            )
        return app_server.prepare_initial_observation(
            observation,
            prompt=prompt,
            workspace=workspace,
        )

    def run(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None = None,
    ) -> ExternalRunOutcome:
        """Run one app-server turn and reject any proxy or cleanup ambiguity."""

        with self._lock:
            if self._closed:
                raise RuntimeError("ReviewedCodexSession is closed")
            app_server = self._app_server
            proxy = self._responses_proxy
        if app_server is None or proxy is None:
            raise RuntimeError("reviewed Codex requires an Environment capability before run")

        try:
            outcome = app_server.run(task, workspace=workspace, cancel=cancel)
        except BaseException as app_server_error:
            try:
                proxy.raise_if_failed()
                if self._subscription is not None:
                    self._subscription.raise_if_failed()
            except BaseException as authority_error:
                raise authority_error from app_server_error
            raise
        proxy.raise_if_failed()
        if self._subscription is not None:
            self._subscription.raise_if_failed()
        validated_request_count = proxy.validated_request_count
        if outcome.termination_reason == "final" and validated_request_count < 1:
            raise RuntimeError("reviewed Codex completed without a validated live model request")
        metadata = {
            **dict(outcome.provider_metadata),
            "profile": self._profile,
            "auth_mode": self._auth_mode,
            **(
                {"codex_auth_protocol": "chatgptAuthTokens"}
                if self._auth_mode == "subscription"
                else {}
            ),
            "release_manifest_sha256": self._release.manifest_sha256,
            "provider_endpoint_identity": self._provider_identity,
            "provider_credential_source": self._provider_credential_source,
            "provider_retries": 0,
            "validated_model_request_count": validated_request_count,
            "first_model_request_verified": validated_request_count > 0,
        }
        return ExternalRunOutcome(
            final_text=outcome.final_text,
            events=outcome.events,
            termination_reason=outcome.termination_reason,
            usage=outcome.usage,
            provider_metadata=metadata,
        )

    def close(self) -> None:
        """Revoke both Episode sockets, stop Codex, and close verified FDs."""

        with self._lock:
            if self._closed:
                return
            self._closed = True
            app_server, self._app_server = self._app_server, None
            proxy, self._responses_proxy = self._responses_proxy, None
        error: BaseException | None = None
        for resource in (app_server, proxy, self._subscription, self._release):
            if resource is None:
                continue
            try:
                resource.close()
            except BaseException as exc:  # noqa: BLE001 - cleanup is fail-closed
                error = error or exc
        if error is not None:
            raise error


def _provider_options(value: Mapping[str, Any], *, auth_mode: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("reviewed Codex provider must be a mapping")
    options = dict(value)
    expected_keys = (
        _API_KEY_PROVIDER_KEYS if auth_mode == "api_key" else _SUBSCRIPTION_PROVIDER_KEYS
    )
    if set(options) != expected_keys:
        raise ValueError(
            f"reviewed Codex {auth_mode} provider fields do not match the closed profile"
        )
    if auth_mode == "api_key":
        if options.get("endpoint_identity") != "openai-responses-v1":
            raise ValueError("reviewed Codex API-key provider endpoint identity is unsupported")
        if options.get("api_key_env") != "CODEX_API_KEY":
            raise ValueError("reviewed Codex provider credential name is fixed")
    else:
        if options.get("credential_source") != "codex_auth_file":
            raise ValueError("reviewed Codex subscription credential source is unsupported")
        if options.get("endpoint_identity") != CHATGPT_SUBSCRIPTION_ENDPOINT_IDENTITY:
            raise ValueError("reviewed Codex subscription endpoint identity is unsupported")
        auth_file = options.get("auth_file")
        if (
            not isinstance(auth_file, str)
            or not auth_file.strip()
            or not Path(auth_file).is_absolute()
            or Path(auth_file) == Path(Path(auth_file).anchor)
        ):
            raise ValueError("reviewed Codex subscription auth_file must be absolute")
    timeout = options.get("request_timeout_s")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(float(timeout))
        or float(timeout) != _REVIEWED_PROVIDER_TIMEOUT_S
    ):
        raise ValueError(
            f"reviewed Codex provider timeout must be {_REVIEWED_PROVIDER_TIMEOUT_S:g} seconds"
        )
    return options


def _responses_endpoint(base_url: Any) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("reviewed Codex provider base URL must be non-empty")
    parsed = urlsplit(base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path.rstrip("/") != "/v1"
    ):
        raise ValueError("reviewed Codex provider base URL must end at /v1")
    return urlunsplit((parsed.scheme, parsed.netloc, "/v1/responses", "", ""))


def _is_loopback_http(value: str) -> bool:
    parsed = urlsplit(value)
    return parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "::1", "localhost"}


def _responses_tools(tools: Sequence[Mapping[str, Any]]) -> tuple[ResponsesFunctionTool, ...]:
    if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
        raise TypeError("reviewed Codex tools must be a sequence")
    converted: list[ResponsesFunctionTool] = []
    for tool in tools:
        if not isinstance(tool, Mapping):
            raise TypeError("reviewed Codex tools must contain mappings")
        if set(tool) != {"name", "description", "inputSchema"}:
            raise ValueError("reviewed Codex MCP tool fields changed")
        converted.append(
            ResponsesFunctionTool(
                name=tool["name"],
                description=tool["description"],
                input_schema=_codex_0151_schema_projection(tool["inputSchema"]),
            )
        )
    if tuple(tool.name for tool in converted) != EVALUATION_TOOL_IDS:
        raise ValueError("reviewed Codex tools do not match the evaluation catalog")
    return tuple(converted)


def _codex_0151_schema_projection(value: Any) -> Any:
    if not isinstance(value, Mapping):
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return [_codex_0151_schema_projection(item) for item in value]
        return value

    projected: dict[str, Any] = {}
    for key, child in value.items():
        if key in _CODEX_0151_OMITTED_SCHEMA_FIELDS:
            continue
        if key in _SCHEMA_MAP_CHILDREN and isinstance(child, Mapping):
            projected[key] = {
                name: _codex_0151_schema_projection(schema) for name, schema in child.items()
            }
        elif key in _SCHEMA_SINGLE_CHILDREN and isinstance(child, Mapping):
            projected[key] = _codex_0151_schema_projection(child)
        elif key in _SCHEMA_LIST_CHILDREN and isinstance(child, Sequence):
            projected[key] = [_codex_0151_schema_projection(schema) for schema in child]
        else:
            projected[key] = child
    return projected
