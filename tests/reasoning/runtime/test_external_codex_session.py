# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import os
import socket
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any

import pytest

from alphaapollo.common.environment.base import EnvironmentInitResult
from alphaapollo.reasoning.robotics.methods.agentic import EVALUATION_TOOL_IDS
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.agents import codex as codex_module
from alphaapollo.reasoning.runtime.external.agents._codex import session as session_module
from alphaapollo.reasoning.runtime.external.agents.codex import CodexSession
from alphaapollo.reasoning.runtime.external.launchers.bubblewrap import (
    BubblewrapCliRunner,
    PinnedRuntimeAsset,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalAgentRuntime,
    ExternalRunOutcome,
)


class _Release:
    def __init__(self, root: Path) -> None:
        self.manifest_sha256 = "1" * 64
        self.upstream_version = "0.151.0-alpha.7.2"
        self.upstream_revision = "2" * 40
        self.patch_identity = "alphaapollo-mcp-only-v1"
        self.patch_sha256 = "3" * 64
        self.entrypoint_identity = {
            "alphaapollo_revision": "4" * 40,
            "source_sha256": {
                "relay": "5" * 64,
                "supervisor": "6" * 64,
                "launcher": "7" * 64,
            },
            "staticx": {
                "version": "0.14.2",
                "revision": "8" * 40,
                "source_sha256": "9" * 64,
                "patch_identity": "alphaapollo-staticx-sealed-fd-v1",
                "patch_sha256": "a" * 64,
                "patched_wheel_sha256": "b" * 64,
            },
        }
        self.expected_version = "0.151.0-alpha.7.2"
        self.expected_user_agent = "codex_cli_rs/0.151.0-alpha.7.2"
        self._fds: list[int] = []
        artifacts: dict[str, Any] = {}
        for role in ("codex", "relay", "supervisor"):
            source = root / f"alphaapollo-{role}"
            source.write_text(role, encoding="utf-8")
            fd = os.open(source, os.O_RDONLY)
            self._fds.append(fd)
            sandbox_path = PurePosixPath(f"/runtime/bin/{role}")
            artifacts[role] = SimpleNamespace(
                role=role,
                source_path=source,
                sandbox_path=sandbox_path,
                runtime_asset=PinnedRuntimeAsset(
                    source_path=source,
                    sandbox_path=sandbox_path,
                    fd=fd,
                ),
            )
        self.codex_artifact = artifacts["codex"]
        self.relay_artifact = artifacts["relay"]
        self.supervisor_artifact = artifacts["supervisor"]
        self.runtime_assets = tuple(
            artifacts[role].runtime_asset for role in ("codex", "relay", "supervisor")
        )
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        fds, self._fds = self._fds, []
        for fd in fds:
            os.close(fd)


class _Transport:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


class _SubscriptionSource:
    fail = False
    instances: list[_SubscriptionSource] = []

    def __init__(self, auth_file: Path | str, *, refresh_callback: object = None) -> None:
        self.auth_file = Path(auth_file)
        self.refresh_callback = refresh_callback
        self.raise_calls = 0
        self.close_calls = 0
        self.instances.append(self)

    def raise_if_failed(self) -> None:
        self.raise_calls += 1
        if self.fail:
            raise RuntimeError("host subscription credential source failed")

    def close(self) -> None:
        self.close_calls += 1


class _Subscription:
    instances: list[_Subscription] = []

    def __init__(self, source: _SubscriptionSource) -> None:
        self.source = source
        self.transport = _Transport(source=source)
        self.raise_calls = 0
        self.close_calls = 0
        self.instances.append(self)

    def raise_if_failed(self) -> None:
        self.raise_calls += 1
        self.source.raise_if_failed()

    def close(self) -> None:
        self.close_calls += 1
        self.transport.close()
        self.source.close()


class _Proxy:
    fail = False
    validated_request_count = 1
    instances: list[_Proxy] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.close_calls = 0
        self.raise_calls = 0
        self.instances.append(self)

    def raise_if_failed(self) -> None:
        self.raise_calls += 1
        if self.fail:
            raise RuntimeError("host proxy failed")

    def close(self) -> None:
        self.close_calls += 1


class _AppServer:
    fail: BaseException | None = None
    instances: list[_AppServer] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.bound: dict[str, Any] | None = None
        self.initial_observations: list[tuple[object, str, Path]] = []
        self.run_calls: list[tuple[AgentTask, Path, object]] = []
        self.close_calls = 0
        self.instances.append(self)

    def bind_environment_capability(self, **capability: Any) -> None:
        self.bound = capability

    def prepare_initial_observation(
        self,
        observation: object,
        *,
        prompt: str,
        workspace: Path,
    ) -> str:
        self.initial_observations.append((observation, prompt, workspace))
        return "Environment-owned prompt"

    def run(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: object = None,
    ) -> ExternalRunOutcome:
        self.run_calls.append((task, workspace, cancel))
        failure = self.fail
        if failure is not None:
            raise failure
        return ExternalRunOutcome(
            final_text="done",
            provider_metadata={"protocol": "codex_app_server_v2"},
        )

    def close(self) -> None:
        self.close_calls += 1


@pytest.fixture
def strict_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_Release, list[tuple[Path, Path]]]:
    release = _Release(tmp_path)
    verified: list[tuple[Path, Path]] = []

    def verify(manifest: Path, *, release_root: Path) -> _Release:
        verified.append((manifest, release_root))
        return release

    _Proxy.instances = []
    _Proxy.fail = False
    _Proxy.validated_request_count = 1
    _AppServer.instances = []
    _AppServer.fail = None
    _SubscriptionSource.fail = False
    _SubscriptionSource.instances = []
    _Subscription.instances = []
    monkeypatch.setenv("CODEX_API_KEY", "provider-secret-value")
    monkeypatch.setattr(session_module, "verify_codex_release", verify)
    monkeypatch.setattr(session_module, "FixedHttpResponsesTransport", _Transport)
    monkeypatch.setattr(session_module, "HostResponsesModelProxy", _Proxy)
    monkeypatch.setattr(session_module, "CodexAppServerSession", _AppServer)
    monkeypatch.setattr(
        session_module,
        "AuthFileSubscriptionCredentialSource",
        _SubscriptionSource,
        raising=False,
    )
    monkeypatch.setattr(
        session_module,
        "HostCodexSubscription",
        _Subscription,
        raising=False,
    )
    return release, verified


def _runner(**changes: Any) -> BubblewrapCliRunner:
    options = {
        "bwrap": "/usr/bin/true",
        "network": "none",
        "max_output_bytes": 64 * 1024 * 1024,
    }
    options.update(changes)
    return BubblewrapCliRunner(**options)


def _session_options(
    tmp_path: Path,
    *,
    runner: BubblewrapCliRunner | None = None,
    **changes: Any,
) -> dict[str, Any]:
    options: dict[str, Any] = {
        "profile": "mcp-only-app-server-v1",
        "auth_mode": "api_key",
        "model": "gpt-5.6-luna",
        "timeout_s": 900,
        "reasoning_effort": "low",
        "release_manifest": tmp_path / "codex-release.json",
        "release_root": tmp_path / "release",
        "provider": {
            "base_url": "https://provider.example/v1",
            "api_key_env": "CODEX_API_KEY",
            "endpoint_identity": "openai-responses-v1",
            "request_timeout_s": 300,
        },
        "runner": runner or _runner(),
        "expected_manifest_sha256": "1" * 64,
        "expected_launcher_version": "0.12.0",
        "expected_launcher_sha256": "a" * 64,
    }
    options.update(changes)
    return options


def _session(
    tmp_path: Path,
    *,
    runner: BubblewrapCliRunner | None = None,
    **changes: Any,
) -> CodexSession:
    return CodexSession(**_session_options(tmp_path, runner=runner, **changes))


def _subscription_provider(tmp_path: Path, **changes: Any) -> dict[str, Any]:
    provider = {
        "credential_source": "codex_auth_file",
        "auth_file": str(tmp_path / "auth.json"),
        "endpoint_identity": "chatgpt-codex-responses-v1",
        "request_timeout_s": 300,
    }
    provider.update(changes)
    return provider


def _tools() -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "name": tool_id,
            "description": f"Reviewed {tool_id}",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        }
        for tool_id in EVALUATION_TOOL_IDS
    )


def _bind(session: CodexSession, workspace: Path) -> None:
    session.bind_environment_capability(
        descriptor_path=workspace / ".alphaapollo-task.json",
        socket_path=workspace / ".alphaapollo-task.sock",
        public_socket_path=Path("/workspace/.alphaapollo-task.sock"),
        episode_id="episode-1",
        schema_sha256="a" * 64,
        tools=_tools(),
    )


def test_responses_tools_match_codex_0151_numeric_schema_projection() -> None:
    tools = list(_tools())
    tools[0]["inputSchema"] = {
        "type": "object",
        "properties": {
            "maximum": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "exclusiveMinimum": -1,
            },
            "point": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {"type": "number"},
            },
        },
        "additionalProperties": False,
    }

    projected = session_module._responses_tools(tools)[0].as_request_record()

    assert projected["parameters"] == {
        "type": "object",
        "properties": {
            "maximum": {"type": "number"},
            "point": {"type": "array", "items": {"type": "number"}},
        },
        "additionalProperties": False,
    }


def test_reviewed_facade_pins_release_and_keeps_provider_secret_host_only(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
) -> None:
    release, verified = strict_dependencies
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = _session(tmp_path)

    _bind(session, workspace)
    outcome = session.run(
        AgentTask(
            task_id="episode-1",
            system="Use only the robot tools.",
            prompt="Move the object.",
            model="gpt-5.6-luna",
            tools=EVALUATION_TOOL_IDS,
        ),
        workspace=workspace,
    )

    assert verified == [(tmp_path / "codex-release.json", tmp_path / "release")]
    app = _AppServer.instances[0]
    proxy = _Proxy.instances[0]
    runner = app.kwargs["process_opener"].__self__
    assert len(runner.pinned_runtime_assets) == 3
    assert app.kwargs["auth_mode"] == "api_key"
    assert app.kwargs["subscription_auth"] is None
    assert app.kwargs["mcp_relay"] == PurePosixPath("/runtime/bin/relay")
    assert app.bound is not None and app.bound["tools"] == _tools()
    launch_argv = app.kwargs["launch_argv"]
    assert launch_argv[-4:] == (
        str(release.codex_artifact.source_path),
        "app-server",
        "--stdio",
        "--strict-config",
    )
    serialized = repr((app.kwargs, proxy.kwargs, outcome.provider_metadata, session))
    assert "provider-secret-value" not in serialized
    assert "provider.example" not in repr(app.kwargs)
    assert outcome.provider_metadata["profile"] == "mcp-only-app-server-v1"
    assert outcome.provider_metadata["auth_mode"] == "api_key"
    assert "codex_auth_protocol" not in outcome.provider_metadata
    assert outcome.provider_metadata["release_manifest_sha256"] == "1" * 64
    assert outcome.provider_metadata["validated_model_request_count"] == 1
    assert outcome.provider_metadata["first_model_request_verified"] is True

    session.close()
    session.close()
    assert app.close_calls == 1
    assert proxy.close_calls == 1
    assert release.close_calls == 1


def test_reviewed_facade_forwards_rich_initial_observation_to_the_bound_app_server(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
) -> None:
    del strict_dependencies
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = _session(tmp_path)
    _bind(session, workspace)
    observation = [
        {"type": "text", "text": "Environment-owned prompt"},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
        },
    ]

    prepared = session.prepare_initial_observation(
        observation,
        prompt="Original task prompt",
        workspace=workspace,
    )

    app = _AppServer.instances[0]
    assert prepared == "Environment-owned prompt"
    assert app.initial_observations == [(observation, "Original task prompt", workspace)]
    assert not list(workspace.glob(".alphaapollo-initial-content-*.json"))
    session.close()


def test_subscription_composes_host_auth_and_never_reads_api_key_environment(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release, verified = strict_dependencies
    monkeypatch.delenv("CODEX_API_KEY")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = _session(
        tmp_path,
        auth_mode="subscription",
        provider=_subscription_provider(tmp_path),
    )

    _bind(session, workspace)
    outcome = session.run(
        AgentTask(
            task_id="episode-1",
            system="Use only the robot tools.",
            prompt="Move the object.",
            model="gpt-5.6-luna",
            tools=EVALUATION_TOOL_IDS,
        ),
        workspace=workspace,
    )

    assert verified == [(tmp_path / "codex-release.json", tmp_path / "release")]
    assert len(_SubscriptionSource.instances) == 1
    source = _SubscriptionSource.instances[0]
    subscription = _Subscription.instances[0]
    app = _AppServer.instances[0]
    proxy = _Proxy.instances[0]
    assert source.auth_file == tmp_path / "auth.json"
    assert source.refresh_callback is session_module._exchange_codex_refresh_token
    assert app.kwargs["auth_mode"] == "subscription"
    assert app.kwargs["subscription_auth"] is subscription
    assert proxy.kwargs["transport"] is subscription.transport
    assert outcome.provider_metadata["auth_mode"] == "subscription"
    assert outcome.provider_metadata["codex_auth_protocol"] == "chatgptAuthTokens"
    assert outcome.provider_metadata["provider_endpoint_identity"] == "chatgpt-codex-responses-v1"
    serialized = repr((session, app.kwargs, proxy.kwargs, outcome.provider_metadata))
    assert "CODEX_API_KEY" not in serialized
    assert "provider-secret-value" not in serialized

    session.close()
    session.close()
    assert app.close_calls == 1
    assert proxy.close_calls == 1
    assert subscription.close_calls == 1
    assert subscription.transport.close_calls == 1
    assert source.close_calls == 1
    assert release.close_calls == 1


def test_subscription_source_failure_prevents_publishing_success_and_closes(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del strict_dependencies
    monkeypatch.delenv("CODEX_API_KEY")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = _session(
        tmp_path,
        auth_mode="subscription",
        provider=_subscription_provider(tmp_path),
    )
    _bind(session, workspace)
    _SubscriptionSource.fail = True

    with pytest.raises(RuntimeError, match="subscription credential source failed"):
        session.run(
            AgentTask(
                task_id="episode-1",
                system="Use tools.",
                prompt="Move.",
                model="gpt-5.6-luna",
                tools=EVALUATION_TOOL_IDS,
            ),
            workspace=workspace,
        )

    subscription = _Subscription.instances[0]
    source = _SubscriptionSource.instances[0]
    assert subscription.raise_calls == 1
    assert source.raise_calls == 1
    session.close()
    assert subscription.close_calls == 1
    assert source.close_calls == 1


def test_proxy_failure_prevents_a_successful_outcome(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
) -> None:
    del strict_dependencies
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = _session(tmp_path)
    _bind(session, workspace)
    _Proxy.fail = True

    with pytest.raises(RuntimeError, match="host proxy failed"):
        session.run(
            AgentTask(
                task_id="episode-1",
                system="Use tools.",
                prompt="Move.",
                model="gpt-5.6-luna",
                tools=EVALUATION_TOOL_IDS,
            ),
            workspace=workspace,
        )

    session.close()


def test_proxy_failure_outranks_app_server_failure(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
) -> None:
    del strict_dependencies
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = _session(tmp_path)
    _bind(session, workspace)
    _Proxy.fail = True
    app_server_error = RuntimeError("generic app-server failure")
    _AppServer.fail = app_server_error

    with pytest.raises(RuntimeError, match="host proxy failed") as caught:
        session.run(
            AgentTask(
                task_id="episode-1",
                system="Use tools.",
                prompt="Move.",
                model="gpt-5.6-luna",
                tools=EVALUATION_TOOL_IDS,
            ),
            workspace=workspace,
        )

    assert caught.value.__cause__ is app_server_error
    assert _Proxy.instances[0].raise_calls == 1
    session.close()


def test_subscription_failure_outranks_app_server_failure(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del strict_dependencies
    monkeypatch.delenv("CODEX_API_KEY")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = _session(
        tmp_path,
        auth_mode="subscription",
        provider=_subscription_provider(tmp_path),
    )
    _bind(session, workspace)
    _SubscriptionSource.fail = True
    app_server_error = RuntimeError("generic app-server failure")
    _AppServer.fail = app_server_error

    with pytest.raises(RuntimeError, match="subscription credential source failed") as caught:
        session.run(
            AgentTask(
                task_id="episode-1",
                system="Use tools.",
                prompt="Move.",
                model="gpt-5.6-luna",
                tools=EVALUATION_TOOL_IDS,
            ),
            workspace=workspace,
        )

    assert caught.value.__cause__ is app_server_error
    assert _Proxy.instances[0].raise_calls == 1
    assert _Subscription.instances[0].raise_calls == 1
    session.close()


def test_app_server_failure_is_unchanged_when_host_authorities_are_healthy(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
) -> None:
    del strict_dependencies
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = _session(tmp_path)
    _bind(session, workspace)
    app_server_error = RuntimeError("specific app-server failure")
    _AppServer.fail = app_server_error

    with pytest.raises(RuntimeError, match="specific app-server failure") as caught:
        session.run(
            AgentTask(
                task_id="episode-1",
                system="Use tools.",
                prompt="Move.",
                model="gpt-5.6-luna",
                tools=EVALUATION_TOOL_IDS,
            ),
            workspace=workspace,
        )

    assert caught.value is app_server_error
    assert _Proxy.instances[0].raise_calls == 1
    session.close()


def test_success_without_a_validated_live_model_request_fails_closed(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
) -> None:
    del strict_dependencies
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = _session(tmp_path)
    _bind(session, workspace)
    _Proxy.validated_request_count = 0

    with pytest.raises(RuntimeError, match="without a validated live model request"):
        session.run(
            AgentTask(
                task_id="episode-1",
                system="Use tools.",
                prompt="Move.",
                model="gpt-5.6-luna",
                tools=EVALUATION_TOOL_IDS,
            ),
            workspace=workspace,
        )

    session.close()


@pytest.mark.parametrize("termination_reason", ["cancelled", "timeout"])
def test_process_interruption_still_checks_the_proxy_for_independent_failures(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
    monkeypatch: pytest.MonkeyPatch,
    termination_reason: str,
) -> None:
    del strict_dependencies
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = _session(tmp_path)
    _bind(session, workspace)
    _Proxy.fail = True

    def interrupted(
        app_server: _AppServer,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: object = None,
    ) -> ExternalRunOutcome:
        app_server.run_calls.append((task, workspace, cancel))
        return ExternalRunOutcome(
            final_text="",
            termination_reason=termination_reason,
            provider_metadata=(
                {"cancelled_by_runtime": True}
                if termination_reason == "cancelled"
                else {"timeout_s": 900}
            ),
        )

    monkeypatch.setattr(_AppServer, "run", interrupted)

    with pytest.raises(RuntimeError, match="host proxy failed"):
        session.run(
            AgentTask(
                task_id="episode-1",
                system="Use tools.",
                prompt="Move.",
                model="gpt-5.6-luna",
                tools=EVALUATION_TOOL_IDS,
            ),
            workspace=workspace,
        )

    assert _Proxy.instances[0].raise_calls == 1
    session.close()


@pytest.mark.parametrize("termination_reason", ["cancelled", "timeout"])
def test_runtime_process_interruption_cleans_both_episode_sockets_and_workspace(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
    monkeypatch: pytest.MonkeyPatch,
    termination_reason: str,
) -> None:
    del strict_dependencies
    entered = threading.Event()
    release = threading.Event()
    environments: list[Any] = []
    results: list[Any] = []
    errors: list[BaseException] = []

    class SocketProxy:
        instances: list[SocketProxy] = []

        def __init__(self, **kwargs: Any) -> None:
            self.descriptor_path = Path(kwargs["descriptor_path"])
            self.socket_path = Path(kwargs["socket_path"])
            self.transport = kwargs["transport"]
            self.validated_request_count = 0
            self.raise_calls = 0
            self.close_calls = 0
            self.socket_path.parent.mkdir(parents=True, exist_ok=True)
            self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._socket.bind(str(self.socket_path))
            self._socket.listen()
            self.descriptor_path.write_text("{}", encoding="utf-8")
            self.descriptor_path.chmod(0o600)
            self.instances.append(self)

        def raise_if_failed(self) -> None:
            self.raise_calls += 1

        def close(self) -> None:
            if self.close_calls:
                return
            self.close_calls += 1
            self._socket.close()
            self.socket_path.unlink(missing_ok=True)
            self.descriptor_path.unlink(missing_ok=True)
            self.transport.close()

    class Environment:
        def __init__(self) -> None:
            self.closed = False
            environments.append(self)

        def init(self, _context: object) -> EnvironmentInitResult:
            return EnvironmentInitResult(observation=None)

        def step(self, _action: object) -> None:
            raise AssertionError("process interruption must not step the Environment")

        def close(self) -> None:
            self.closed = True

    def interrupted(
        app_server: _AppServer,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: object = None,
    ) -> ExternalRunOutcome:
        app_server.run_calls.append((task, workspace, cancel))
        assert isinstance(cancel, threading.Event)
        entered.set()
        if termination_reason == "cancelled":
            assert cancel.wait(timeout=5)
        else:
            assert release.wait(timeout=5)
        return ExternalRunOutcome(
            final_text="",
            termination_reason=termination_reason,
            provider_metadata=(
                {"cancelled_by_runtime": True}
                if termination_reason == "cancelled"
                else {"timeout_s": 900}
            ),
        )

    monkeypatch.setattr(session_module, "HostResponsesModelProxy", SocketProxy)
    monkeypatch.setattr(_AppServer, "run", interrupted)
    root_owner = tempfile.TemporaryDirectory(prefix="aa-interrupt-", dir="/tmp")
    workspace_root = Path(root_owner.name)
    runtime = ExternalAgentRuntime(
        lambda: _session(tmp_path),
        agent="codex",
        model="gpt-5.6-luna",
        workspace_root=workspace_root,
        environment_factory=lambda _task: Environment(),
        environment_capability_transport="mcp_task_socket",
        environment_tool_ids=EVALUATION_TOOL_IDS,
        environment_task_socket_public_path=Path("/workspace/.alphaapollo-task.sock"),
    )
    task = AgentTask(
        task_id="episode-1",
        system="Use tools.",
        prompt="Move.",
        model="gpt-5.6-luna",
        tools=EVALUATION_TOOL_IDS,
    )

    def run() -> None:
        try:
            results.append(runtime.run(task))
        except BaseException as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    assert entered.wait(timeout=5), errors
    app_server = _AppServer.instances[0]
    assert app_server.bound is not None
    task_descriptor = Path(app_server.bound["descriptor_path"])
    task_socket = Path(app_server.bound["socket_path"])
    proxy = SocketProxy.instances[0]
    workspace = task_descriptor.parent
    assert task_descriptor.is_file()
    assert task_socket.is_socket()
    assert proxy.descriptor_path.is_file()
    assert proxy.socket_path.is_socket()

    if termination_reason == "cancelled":
        runtime.terminate("operator_cancelled")
    else:
        release.set()
    worker.join(timeout=5)

    assert not worker.is_alive()
    assert errors == []
    assert len(results) == 1 and results[0].termination_reason == termination_reason
    if termination_reason == "timeout":
        assert results[0].metadata["external"]["timeout_s"] == 900
    assert proxy.raise_calls == 1
    assert proxy.close_calls == 1
    assert app_server.close_calls == 1
    assert environments and environments[0].closed is True
    assert not task_descriptor.exists()
    assert not task_socket.exists()
    assert not proxy.descriptor_path.exists()
    assert not proxy.socket_path.exists()
    assert not workspace.exists()
    assert workspace_root.is_dir() and list(workspace_root.iterdir()) == []
    runtime.close()
    root_owner.cleanup()


@pytest.mark.parametrize(
    ("runner", "match"),
    [
        (_runner(network="host"), "strict Bubblewrap"),
        (_runner(pass_env=("DISPLAY",)), "manifest-owned"),
    ],
)
def test_reviewed_facade_rejects_launcher_authority_drift(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
    runner: BubblewrapCliRunner,
    match: str,
) -> None:
    release, _verified = strict_dependencies
    with pytest.raises(ValueError, match=match):
        _session(tmp_path, runner=runner)
    if release.close_calls == 0:
        release.close()


def test_reviewed_facade_requires_an_explicit_auth_mode(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
) -> None:
    release, verified = strict_dependencies
    options = _session_options(tmp_path)
    options.pop("auth_mode")

    with pytest.raises(TypeError, match="auth_mode"):
        session_module.ReviewedCodexSession(**options)

    assert verified == []
    release.close()


@pytest.mark.parametrize("auth_mode", ["", "apikey", "chatgpt_subscription", "chatgptAuthTokens"])
def test_reviewed_facade_rejects_any_other_public_auth_mode(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
    auth_mode: str,
) -> None:
    release, verified = strict_dependencies

    with pytest.raises(ValueError, match="auth_mode"):
        _session(tmp_path, auth_mode=auth_mode)

    assert verified == []
    release.close()


@pytest.mark.parametrize(
    ("auth_mode", "provider"),
    [
        (
            "api_key",
            {
                "base_url": "https://provider.example/v1",
                "api_key_env": "CODEX_API_KEY",
                "endpoint_identity": "openai-responses-v1",
                "request_timeout_s": 300,
                "auth_file": "/safe/auth.json",
            },
        ),
        (
            "api_key",
            {
                "credential_source": "codex_auth_file",
                "auth_file": "/safe/auth.json",
                "endpoint_identity": "chatgpt-codex-responses-v1",
                "request_timeout_s": 300,
            },
        ),
        (
            "subscription",
            {
                "credential_source": "codex_auth_file",
                "auth_file": "/safe/auth.json",
                "endpoint_identity": "chatgpt-codex-responses-v1",
                "request_timeout_s": 300,
                "api_key_env": "CODEX_API_KEY",
            },
        ),
        (
            "subscription",
            {
                "base_url": "https://provider.example/v1",
                "api_key_env": "CODEX_API_KEY",
                "endpoint_identity": "openai-responses-v1",
                "request_timeout_s": 300,
            },
        ),
    ],
)
def test_reviewed_facade_rejects_cross_mode_or_extra_provider_fields(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
    auth_mode: str,
    provider: Mapping[str, Any],
) -> None:
    release, verified = strict_dependencies

    with pytest.raises(ValueError, match="provider fields"):
        _session(tmp_path, auth_mode=auth_mode, provider=provider)

    assert verified == []
    release.close()


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"credential_source": "environment"}, "credential source"),
        ({"auth_file": "auth.json"}, "absolute"),
        ({"endpoint_identity": "openai-responses-v1"}, "endpoint identity"),
        ({"request_timeout_s": 301}, "provider timeout"),
    ],
)
def test_reviewed_subscription_rejects_frozen_provider_value_drift(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
    changes: Mapping[str, Any],
    match: str,
) -> None:
    release, verified = strict_dependencies
    provider = _subscription_provider(tmp_path, **dict(changes))

    with pytest.raises(ValueError, match=match):
        _session(tmp_path, auth_mode="subscription", provider=provider)

    assert verified == []
    release.close()


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"model": "gpt-5.6-sol"}, "model"),
        ({"timeout_s": 899}, "timeout_s"),
        ({"reasoning_effort": "medium"}, "reasoning_effort"),
        (
            {
                "provider": {
                    "base_url": "https://provider.example/v1",
                    "api_key_env": "CODEX_API_KEY",
                    "endpoint_identity": "openai-responses-v1",
                    "request_timeout_s": 301,
                }
            },
            "provider timeout",
        ),
    ],
)
def test_reviewed_facade_rejects_frozen_profile_drift(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
    changes: Mapping[str, Any],
    match: str,
) -> None:
    release, _verified = strict_dependencies
    with pytest.raises(ValueError, match=match):
        _session(tmp_path, **dict(changes))
    if release.close_calls == 0:
        release.close()


def test_reviewed_facade_rejects_provider_endpoint_before_opening_release(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
) -> None:
    release, verified = strict_dependencies
    provider = {
        "base_url": "not-a-url",
        "api_key_env": "CODEX_API_KEY",
        "endpoint_identity": "openai-responses-v1",
        "request_timeout_s": 300,
    }

    with pytest.raises(ValueError, match="base URL"):
        _session(tmp_path, provider=provider)

    assert verified == []
    release.close()


def test_reviewed_facade_rejects_release_drift_after_composition_preflight(
    tmp_path: Path,
    strict_dependencies: tuple[_Release, list[tuple[Path, Path]]],
) -> None:
    release, _verified = strict_dependencies

    with pytest.raises(ValueError, match="changed after composition preflight"):
        _session(tmp_path, expected_manifest_sha256="2" * 64)

    assert release.close_calls == 1


def test_registry_facade_rejects_unknown_profile() -> None:
    with pytest.raises(ValueError, match="unknown Codex session profile"):
        codex_module.CodexSession(profile="unreviewed")
