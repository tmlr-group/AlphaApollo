from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import pytest

from alphaapollo.common.environment.base import EnvironmentTransition
from alphaapollo.common.environment.default.environment import (
    DefaultEnvironment,
    FakeToolBridge,
    GatewayToolBridge,
    ToolBridgeResult,
)
from alphaapollo.common.execution import (
    ExecutionContext,
    ExecutionRuntime,
    ToolError,
    ToolGateway,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.tools import ToolCallRecord
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.agents.claude_code import ClaudeCodeSession
from alphaapollo.reasoning.runtime.external.agents.codex import CodexSession
from alphaapollo.reasoning.runtime.external.agents.pi import PiSession
from alphaapollo.reasoning.runtime.external.bridge import (
    environment_socket as environment_socket_module,
)
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    ENVIRONMENT_SOCKET_NAME,
    EnvironmentSocketToolBridge,
    RuntimeEnvironmentSocket,
)
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    BRIDGE_MODULE,
    alphaapollo_bridge,
    normalize_mcp_servers,
)

tool_bridge = pytest.importorskip(
    "alphaapollo.reasoning.runtime.external.bridge.mcp_server",
    reason="the MCP tool bridge needs the optional 'mcp' extra",
)
memory = pytest.importorskip("mcp.shared.memory")

CONTEXT = ExecutionContext(session_id="tool-bridge-test")
TASK = AgentTask(task_id="t1", system="be brief", prompt="solve")


def test_legacy_environment_catalog_preserves_bio_tool_discovery() -> None:
    from alphaapollo.common.execution.tools.bio import BIO_TOOL_SPECS

    expected = next(spec for spec in BIO_TOOL_SPECS if spec.tool_id == "response_matrix_inspect")
    resolved = tool_bridge._resolve_tools((expected.tool_id,), environment_owned=True)
    assert resolved.specs == (expected,)
    with pytest.raises(KeyError):
        tool_bridge._resolve_tools((expected.tool_id,))


def test_optional_math_tools_use_their_generic_mcp_specs() -> None:
    specs = tool_bridge._resolve_tools(
        (
            "python_execute",
            "cgal_surface_remesh",
            "matlab_execute",
            "sage_execute",
            "regina_inspect",
            "regina_propose_or_apply",
            "bash",
        )
    )

    assert [spec.tool_id for spec in specs.specs] == [
        "python_execute",
        "cgal_surface_remesh",
        "matlab_execute",
        "sage_execute",
        "regina_inspect",
        "regina_propose_or_apply",
        "bash",
    ]
    assert all(spec.model_visible for spec in specs.specs)


def test_sigterm_interrupt_restores_the_previous_handler() -> None:
    previous = signal.getsignal(signal.SIGTERM)

    with tool_bridge._interrupt_on_sigterm() as received:
        assert signal.getsignal(signal.SIGTERM) is not previous
        assert received == []

    assert signal.getsignal(signal.SIGTERM) is previous


def test_local_math_bridge_composes_multiple_tools_without_starting_engines() -> None:
    tool_ids = (
        "read",
        "python_execute",
        "cgal_surface_remesh",
        "matlab_execute",
        "sage_execute",
        "regina_inspect",
        "regina_propose_or_apply",
    )
    specs = tool_bridge._resolve_tools(tool_ids)

    bridge = tool_bridge._local_tool_bridge(tool_ids, specs=specs.specs, max_tool_calls=7)

    assert type(bridge).__name__ == "RoutedToolBridge"
    assert tuple(bridge._bridges_by_tool_id) == tool_ids
    # read+Python share one sandbox gateway; Regina's two operations share one
    # executor; the other engines each retain their own lazy bridge.
    assert len({id(item) for item in bridge._bridges_by_tool_id.values()}) == 5
    matlab = bridge._bridges_by_tool_id["matlab_execute"]._executor
    assert matlab._engine is None
    bridge.close()
    assert bridge.closed is True


def test_matlab_bridge_drops_only_proxy_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:7890")
    monkeypatch.setenv("MLM_LICENSE_FILE", "27000@license-server")

    tool_bridge._clear_proxy_environment()

    assert "HTTPS_PROXY" not in os.environ
    assert "http_proxy" not in os.environ
    assert os.environ["MLM_LICENSE_FILE"] == "27000@license-server"


class _Backend:
    """A sandbox that never runs anything but answers like one that did."""

    def __init__(self, record: ToolCallRecord) -> None:
        self.record = record

    def exec(self, command: str) -> ToolCallRecord:
        return self.record

    def copy_out(self, container_path: str, host_dest: str) -> None:
        return None

    def release(self) -> None:
        return None


class _Manager:
    def __init__(self, record: ToolCallRecord) -> None:
        self.backend = _Backend(record)

    def acquire(self, kind: str, **kwargs: Any) -> _Backend:
        return self.backend


def _gateway_bridge(*, allowed: Iterable[str] | None = None, **kwargs: Any) -> GatewayToolBridge:
    """A bridge with the real catalog, policy, and adapters over a fake sandbox."""

    runtime = ExecutionRuntime(sandbox_manager=_Manager(ToolCallRecord(tool_id="bash")))  # type: ignore[arg-type]
    return GatewayToolBridge(ToolGateway(runtime=runtime), allowed_tool_ids=allowed, **kwargs)


def _ok_result(*, exit_code: int = 0) -> ToolBridgeResult:
    return ToolBridgeResult(
        request=ToolRequest(call_id="c1", tool_id="bash", arguments={"command": "echo hi"}),
        response=ToolResponse(call_id="c1", tool_id="bash", stdout="hi\n", exit_code=exit_code),
        record=ToolCallRecord(tool_id="bash", exit_code=exit_code),
    )


def _drive(bridge: Any, calls: Iterable[tuple[str, dict[str, Any]]], **kwargs: Any) -> list[Any]:
    """Run real MCP round trips against an in-memory client."""

    server = tool_bridge.build_server(bridge, CONTEXT, **kwargs)

    async def _run() -> list[Any]:
        async with memory.create_connected_server_and_client_session(
            server, raise_exceptions=True
        ) as client:
            return [await client.call_tool(name, arguments) for name, arguments in calls]

    return anyio.run(_run)


def _call(bridge: Any, name: str, arguments: dict[str, Any], **kwargs: Any) -> Any:
    return _drive(bridge, [(name, arguments)], **kwargs)[0]


def _list_tools(server: Any) -> Any:
    async def discover() -> Any:
        async with memory.create_connected_server_and_client_session(
            server, raise_exceptions=True
        ) as client:
            return await client.list_tools()

    return anyio.run(discover)


@asynccontextmanager
async def _stdio_client(*arguments: str):
    stdio = pytest.importorskip("mcp.client.stdio")
    session = pytest.importorskip("mcp.client.session")
    params = stdio.StdioServerParameters(
        command=sys.executable,
        args=["-m", BRIDGE_MODULE, *arguments],
    )
    async with stdio.stdio_client(params) as (read_stream, write_stream):
        async with session.ClientSession(read_stream, write_stream) as client:
            initialized = await client.initialize()
            assert initialized.serverInfo.name == tool_bridge.SERVER_NAME
            yield client


# --- the server: what the agent sees -----------------------------------------


def test_a_failed_command_and_a_refusal_stay_distinguishable() -> None:
    failed = _call(
        FakeToolBridge([_ok_result(exit_code=2)]), "bash", {"command": "false"}, tool_ids=("bash",)
    )
    refused = _call(
        FakeToolBridge(
            [
                ToolBridgeResult(
                    request=ToolRequest(call_id="c1", tool_id="bash", arguments={"command": "x"}),
                    error=ToolError(
                        stage="policy",
                        code="path_forbidden",
                        message="tool path must stay within /workspace",
                        call_id="c1",
                        tool_id="bash",
                    ),
                )
            ]
        ),
        "bash",
        {"command": "x"},
        tool_ids=("bash",),
    )

    assert failed.isError is True
    assert failed.structuredContent["status"] == "failed"
    assert failed.structuredContent["error"]["code"] == "nonzero_exit"
    assert refused.isError is True
    assert refused.structuredContent["status"] == "rejected"
    assert refused.structuredContent["error"]["code"] == "path_forbidden"


def test_failed_call_includes_only_explicitly_configured_recovery_guidance() -> None:
    failed = _call(
        FakeToolBridge([_ok_result(exit_code=2)]),
        "bash",
        {"command": "false"},
        tool_ids=("bash",),
        failure_guidance={"bash": "Check the command and retry after correcting stderr."},
    )
    succeeded = _call(
        FakeToolBridge([_ok_result()]),
        "bash",
        {"command": "true"},
        tool_ids=("bash",),
        failure_guidance={"bash": "unused on success"},
    )

    assert failed.structuredContent["guidance"] == (
        "Check the command and retry after correcting stderr."
    )
    assert "guidance" not in succeeded.structuredContent


def test_raw_tool_result_feedback_changes_only_the_supplementary_field() -> None:
    guidance = {"bash": "Check the command and retry after correcting stderr."}
    raw = _call(
        FakeToolBridge([_ok_result(exit_code=2)]),
        "bash",
        {"command": "false"},
        tool_ids=("bash",),
        tool_result_feedback="raw",
    )
    guided = _call(
        FakeToolBridge([_ok_result(exit_code=2)]),
        "bash",
        {"command": "false"},
        tool_ids=("bash",),
        failure_guidance=guidance,
        tool_result_feedback="guided",
    )

    raw_payload = dict(raw.structuredContent)
    guided_payload = dict(guided.structuredContent)
    assert "guidance" not in raw_payload
    assert guided_payload.pop("guidance") == guidance["bash"]
    assert guided_payload == raw_payload


def test_the_catalog_decides_what_is_a_valid_call_not_the_protocol() -> None:
    # MCP-side schema validation is off on purpose, so a wrongly typed argument
    # and an unknown name both have to arrive and be rejected by our gateway.
    mistyped, unknown = _drive(
        _gateway_bridge(), [("bash", {"command": 17}), ("not_a_tool", {})], tool_ids=("bash",)
    )

    assert mistyped.structuredContent["error"] == {
        "stage": "catalog",
        "code": "invalid_arguments",
        "message": "$.arguments.command must be a string",
        "attempted": False,
    }
    assert unknown.structuredContent["error"]["code"] == "unknown_tool"


def test_an_exhausted_tool_budget_reaches_the_agent() -> None:
    calls = [("bash", {"command": "echo hi"})] * 2

    second = _drive(
        _gateway_bridge(max_tool_calls=1),
        calls,
        tool_ids=("bash",),
        failure_guidance={"bash": "retry after changing the command"},
    )[1]

    assert second.isError is True
    assert second.structuredContent["error"]["code"] == "tool_budget_exhausted"
    assert "do not retry" in second.structuredContent["guidance"]
    assert "changing the command" not in second.structuredContent["guidance"]


def test_parallel_calls_never_share_the_one_sandbox() -> None:
    # Agents do issue tool calls in parallel -- pi does it by default -- but one
    # gateway session owns one container, so overlapping dispatches would race
    # for it and come back `sandbox_unavailable`.
    class _Probe:
        def __init__(self) -> None:
            self.max_active = 0
            self._active = 0
            self._lock = threading.Lock()

        def dispatch(self, action: Any, context: ExecutionContext) -> ToolBridgeResult:
            with self._lock:
                self._active += 1
                self.max_active = max(self.max_active, self._active)
            time.sleep(0.05)
            with self._lock:
                self._active -= 1
            return _ok_result()

    probe = _Probe()
    server = tool_bridge.build_server(probe, CONTEXT, tool_ids=("bash",))

    async def _run() -> None:
        async with memory.create_connected_server_and_client_session(
            server, raise_exceptions=True
        ) as client:
            async with anyio.create_task_group() as tasks:
                for _ in range(4):
                    tasks.start_soon(client.call_tool, "bash", {"command": "echo hi"})

    anyio.run(_run)

    assert probe.max_active == 1


@pytest.mark.parametrize("cancelled_command", ["first", "second"])
def test_mcp_cancellation_discards_only_work_that_has_not_started(
    monkeypatch: pytest.MonkeyPatch, cancelled_command: str
) -> None:
    # Instrument the canonical dispatch owner; Apollo supplies only projection policy.
    from alphacore.execution.tools import mcp as shared_mcp
    from mcp import types
    from mcp.shared.exceptions import McpError

    entered = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    class Bridge:
        def dispatch(self, action: Any, context: ExecutionContext) -> ToolBridgeResult:
            command = action["function"]["arguments"]["command"]
            calls.append(command)
            if command == "first":
                entered.set()
                assert release.wait(5)
            return _ok_result()

    server = tool_bridge.build_server(Bridge(), CONTEXT, tool_ids=("bash",))

    async def run() -> None:
        queued = anyio.Event()
        cancelled = anyio.Event()
        submit = concurrent.futures.ThreadPoolExecutor.submit
        dispatch = shared_mcp._dispatch_in_worker

        def observe_submit(executor: Any, fn: Any, action: Any, context: Any) -> Any:
            future = submit(executor, fn, action, context)
            if action["function"]["arguments"]["command"] == "second":
                queued.set()
            return future

        async def observe_dispatch(executor: Any, bridge: Any, action: Any, context: Any) -> Any:
            try:
                return await dispatch(executor, bridge, action, context)
            finally:
                if action["function"]["arguments"]["command"] == cancelled_command:
                    cancelled.set()

        monkeypatch.setattr(concurrent.futures.ThreadPoolExecutor, "submit", observe_submit)
        monkeypatch.setattr(shared_mcp, "_dispatch_in_worker", observe_dispatch)
        async with memory.create_connected_server_and_client_session(server) as client:

            async def call(command: str) -> None:
                if command == cancelled_command:
                    with pytest.raises(McpError, match="Request cancelled"):
                        await client.call_tool("bash", {"command": command})
                else:
                    await client.call_tool("bash", {"command": command})

            async with anyio.create_task_group() as group:
                try:
                    first_id = client._request_id
                    group.start_soon(call, "first")
                    with anyio.fail_after(3):
                        while not entered.is_set():
                            await anyio.sleep(0.01)
                        second_id = client._request_id
                        group.start_soon(call, "second")
                        await queued.wait()
                        await client.send_notification(
                            types.ClientNotification(
                                types.CancelledNotification(
                                    params=types.CancelledNotificationParams(
                                        requestId=(
                                            first_id if cancelled_command == "first" else second_id
                                        ),
                                        reason="cancel requested work",
                                    )
                                )
                            )
                        )
                        await cancelled.wait()
                finally:
                    release.set()

    anyio.run(run)

    assert calls == (["first", "second"] if cancelled_command == "first" else ["first"])


def test_mcp_call_steps_the_runtime_owned_environment(tmp_path: Path) -> None:
    class _Environment:
        def __init__(self) -> None:
            self.actions: list[object] = []

        def step(self, action: object) -> EnvironmentTransition:
            self.actions.append(action)
            return EnvironmentTransition(
                observation='<tool_response>\n{"ok": true, "content": "hi"}\n</tool_response>',
                reward=0.5,
                done=False,
                metadata={"tool_request": {"tool_id": "bash"}},
            )

    environment = _Environment()
    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
    owner = RuntimeEnvironmentSocket(environment, endpoint)
    assert endpoint.stat().st_mode & 0o777 == 0o600
    try:
        result = _call(
            EnvironmentSocketToolBridge(endpoint),
            "bash",
            {"command": "echo hi"},
            tool_ids=("bash",),
        )
    finally:
        owner.close()

    assert result.structuredContent == {"ok": True, "content": "hi"}
    assert len(owner.transitions) == 1
    action = environment.actions[0]
    assert isinstance(action, dict)
    assert action["function"] == {"name": "bash", "arguments": {"command": "echo hi"}}


@pytest.mark.parametrize(
    ("failed", "feedback"), [(False, "guided"), (True, "guided"), (True, "raw")]
)
def test_environment_socket_transports_canonical_image_blocks(
    tmp_path: Path, failed: bool, feedback: str
) -> None:
    image_data = "iVBORw0KGgo="
    payload = {"ok": not failed, "content": "look"}
    guidance = "Inspect the image before retrying the observation."

    class _Environment:
        def __init__(self) -> None:
            self.response: object | None = None

        def step(self, _action: object) -> EnvironmentTransition:
            return EnvironmentTransition(
                observation=f"<tool_response>\n{json.dumps(payload)}\n</tool_response>",
                reward=0.0,
                done=False,
                metadata={"tool_request": {"tool_id": "view_env_state"}},
            )

        def continuation_messages(
            self, response: object, _transition: object
        ) -> tuple[Mapping[str, Any], ...]:
            self.response = response
            call = response.tool_calls[0]  # type: ignore[attr-defined]
            return (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "function": {"name": call.name, "arguments": call.arguments},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": call.id, "content": "canonical text"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "FIXED_CAMERA"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_data}",
                            },
                        },
                    ],
                },
            )

    environment = _Environment()
    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
    owner = RuntimeEnvironmentSocket(environment, endpoint)
    bridge = EnvironmentSocketToolBridge(endpoint)
    try:
        result = bridge.dispatch(
            {
                "id": "call-view",
                "function": {
                    "name": "view_env_state",
                    "arguments": {"step": 0},
                },
            },
            None,
        )
        direct_response = environment.response
        mcp_result = _call(
            bridge,
            "bash",
            {"command": "observe"},
            tool_ids=("bash",),
            tool_result_feedback=feedback,
            failure_guidance={"bash": guidance} if feedback == "guided" else None,
        )
    finally:
        owner.close()

    assert result.observation_payload() == payload
    assert result.content_blocks() == (
        {"type": "text", "text": json.dumps(payload, sort_keys=True)},
        {"type": "text", "text": "FIXED_CAMERA"},
        {"type": "image", "data": image_data, "mimeType": "image/png"},
    )
    response = direct_response
    assert response is not None
    assert response.request_id == "call-view"  # type: ignore[attr-defined]
    call = response.tool_calls[0]  # type: ignore[attr-defined]
    assert (call.id, call.name, json.loads(call.arguments)) == (
        "call-view",
        "view_env_state",
        {"step": 0},
    )
    expected = dict(payload)
    if failed and feedback == "guided":
        expected["guidance"] = guidance
    assert mcp_result.isError is failed
    assert mcp_result.structuredContent == expected
    assert [block.type for block in mcp_result.content] == ["text", "text", "image"]
    assert json.loads(mcp_result.content[0].text) == mcp_result.structuredContent
    assert mcp_result.content[1].text == "FIXED_CAMERA"
    assert mcp_result.content[2].data == image_data
    assert mcp_result.content[2].mimeType == "image/png"
    assert len(owner.transitions) == 2
    assert owner.errors == ()


@pytest.mark.parametrize("feedback", ["guided", "raw"])
@pytest.mark.parametrize(
    ("error_code", "guidance_fragment"),
    [
        (None, None),
        ("nonzero_exit", "Check stderr"),
        ("tool_budget_exhausted", "do not retry"),
        ("execution_timeout", "reduce the workload"),
    ],
)
def test_environment_socket_preserves_model_visible_recovery_guidance(
    tmp_path: Path, feedback: str, error_code: str | None, guidance_fragment: str | None
) -> None:
    if error_code == "tool_budget_exhausted":
        tool_result = ToolBridgeResult(
            request=ToolRequest(call_id="c1", tool_id="bash", arguments={"command": "echo hi"}),
            error=ToolError(
                stage="policy",
                code=error_code,
                message="The tool could not complete.",
                call_id="c1",
                tool_id="bash",
            ),
        )
    else:
        tool_result = _ok_result(
            exit_code={None: 0, "nonzero_exit": 2, "execution_timeout": 124}[error_code]
        )
    environment = DefaultEnvironment(tool_bridge=FakeToolBridge([tool_result]))
    environment.init(session_id="guidance-test", actor="solver")
    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
    owner = RuntimeEnvironmentSocket(environment, endpoint)
    try:
        result = _call(
            EnvironmentSocketToolBridge(endpoint),
            "bash",
            {"command": "echo hi"},
            tool_ids=("bash",),
            tool_result_feedback=feedback,
            failure_guidance={"bash": "Check stderr before retrying."}
            if feedback == "guided"
            else None,
        )
    finally:
        owner.close()
        environment.close()

    payload = dict(result.structuredContent)
    assert result.isError is (error_code is not None)
    assert json.loads(result.content[0].text) == payload
    assert len(result.content) == 1
    if error_code is not None and feedback == "guided":
        assert guidance_fragment is not None
        assert guidance_fragment in payload.pop("guidance")
    assert payload == tool_result.observation_payload()
    assert len(owner.transitions) == 1
    assert owner.errors == ()


def test_oversized_image_response_is_an_explicit_bounded_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(environment_socket_module, "_MAX_MESSAGE_BYTES", 512)

    class _Environment:
        def step(self, _action: object) -> EnvironmentTransition:
            return EnvironmentTransition(observation="look", reward=0.0, done=False)

        def continuation_messages(
            self, _response: object, _transition: object
        ) -> tuple[Mapping[str, Any], ...]:
            return (
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64," + ("YWFh" * 200),
                            },
                        }
                    ],
                },
            )

    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
    owner = RuntimeEnvironmentSocket(_Environment(), endpoint)
    try:
        bridge = EnvironmentSocketToolBridge(endpoint)
        result = bridge.dispatch(
            {"id": "large", "function": {"name": "view_env_state", "arguments": {}}},
            None,
        )
        retry = bridge.dispatch(
            {"id": "retry", "function": {"name": "view_env_state", "arguments": {}}},
            None,
        )
    finally:
        owner.close()

    payload = result.observation_payload()
    assert payload["ok"] is False
    assert payload["error"] == {
        "code": "environment_bridge_response_too_large",
        "message": "Environment bridge response exceeds the size limit",
        "max_message_bytes": 512,
    }
    assert result.content_blocks() == (
        {"type": "text", "text": json.dumps(payload, sort_keys=True)},
    )
    retry_error = retry.observation_payload()["error"]
    assert retry_error["code"] == "environment_terminated"
    assert retry_error["retryable"] is False
    assert retry_error["termination_reason"] == "environment_bridge_response_too_large"
    assert "Stop calling tools now" in retry_error["message"]
    assert len(owner.transitions) == 1
    assert owner.rejected_post_termination_calls == 1
    assert len(owner.errors) == 1
    assert "exceeded the size limit after an action" in str(owner.errors[0])


def test_post_step_projection_failure_seals_the_action_boundary(tmp_path: Path) -> None:
    class _Environment:
        def __init__(self) -> None:
            self.steps = 0

        def step(self, _action: object) -> EnvironmentTransition:
            self.steps += 1
            return EnvironmentTransition(observation="moved", reward=0.0, done=False)

        def continuation_messages(self, _response: object, _transition: object) -> object:
            raise ValueError("camera projection failed")

    environment = _Environment()
    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
    notified: list[str] = []
    owner = RuntimeEnvironmentSocket(environment, endpoint, on_terminal=notified.append)
    bridge = EnvironmentSocketToolBridge(endpoint)
    try:
        failed = bridge.dispatch(
            {"id": "move", "function": {"name": "move_to", "arguments": {}}},
            None,
        )
        retry = bridge.dispatch(
            {"id": "retry", "function": {"name": "move_to", "arguments": {}}},
            None,
        )
    finally:
        owner.close()

    assert failed.observation_payload()["error"]["code"] == "environment_bridge_failed"
    retry_error = retry.observation_payload()["error"]
    assert retry_error["code"] == "environment_terminated"
    assert retry_error["retryable"] is False
    assert retry_error["termination_reason"] == "environment_bridge_failed"
    assert "Stop calling tools now" in retry_error["message"]
    assert notified == ["environment_bridge_failed"]
    assert environment.steps == 1
    assert len(owner.transitions) == 1
    assert owner.rejected_post_termination_calls == 1
    assert len(owner.errors) == 1
    assert "camera projection failed" in str(owner.errors[0])


def test_terminal_environment_rejects_later_calls_without_stepping(tmp_path: Path) -> None:
    class _Environment:
        def __init__(self) -> None:
            self.actions: list[object] = []

        def step(self, action: object) -> EnvironmentTransition:
            self.actions.append(action)
            return EnvironmentTransition(
                observation="limit reached",
                reward=0.0,
                done=True,
                success=False,
                termination_reason="max_tool_calls",
                metadata={"tool_request": {"tool_id": "bash"}},
            )

        def continuation_messages(self, _response: object, _transition: object) -> object:
            raise AssertionError("terminal transitions must not project continuation media")

    environment = _Environment()
    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
    notified: list[str] = []
    owner = RuntimeEnvironmentSocket(environment, endpoint, on_terminal=notified.append)
    bridge = EnvironmentSocketToolBridge(endpoint)
    try:
        first_result = bridge.dispatch(
            {"id": "first", "function": {"name": "bash", "arguments": {}}}, None
        )
        second_result = bridge.dispatch(
            {"id": "second", "function": {"name": "bash", "arguments": {}}}, None
        )
    finally:
        owner.close()

    first = first_result.observation_payload()
    second = second_result.observation_payload()
    assert first["ok"] is True
    assert second["error"]["code"] == "environment_terminated"
    assert second["error"]["retryable"] is False
    assert second["error"]["termination_reason"] == "max_tool_calls"
    assert "Stop calling tools now" in second["error"]["message"]
    assert notified == ["max_tool_calls"]
    assert len(environment.actions) == 1
    assert len(owner.transitions) == 1
    assert owner.rejected_post_termination_calls == 1
    assert owner.errors == ()
    assert first_result.content_blocks() == (
        {"type": "text", "text": json.dumps(first, sort_keys=True)},
    )


def test_terminal_notification_follows_the_reply_and_runs_outside_the_state_lock(
    tmp_path: Path,
) -> None:
    class _Environment:
        def step(self, _action: object) -> EnvironmentTransition:
            return EnvironmentTransition(
                observation="done",
                reward=1.0,
                done=True,
                success=True,
                termination_reason="task_success",
            )

    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
    order: list[str] = []
    holder: dict[str, RuntimeEnvironmentSocket] = {}

    def inspect_socket(_reason: str) -> None:
        # Both properties take the socket state lock. Calling this callback
        # under that lock would deadlock the bridge request.
        assert len(holder["socket"].transitions) == 1
        assert holder["socket"].rejected_post_termination_calls == 0
        order.append("stop")

    owner = RuntimeEnvironmentSocket(_Environment(), endpoint, on_terminal=inspect_socket)
    holder["socket"] = owner
    original_send = owner._send_response

    def recording_send(*args: Any, **kwargs: Any) -> Any:
        result = original_send(*args, **kwargs)
        order.append("reply-sent")
        return result

    owner._send_response = recording_send  # type: ignore[method-assign]
    try:
        result = EnvironmentSocketToolBridge(endpoint).dispatch(
            {"id": "one", "function": {"name": "bash", "arguments": {}}}, None
        )
    finally:
        owner.close()

    assert result.observation_payload()["ok"] is True
    assert order == ["reply-sent", "stop"]


def test_terminal_without_a_reason_notifies_once_as_completed(tmp_path: Path) -> None:
    class _Environment:
        def __init__(self) -> None:
            self.steps = 0

        def step(self, _action: object) -> dict[str, object]:
            self.steps += 1
            return {"observation": "done", "reward": 0.0, "done": True}

    environment = _Environment()
    notified: list[str] = []
    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
    owner = RuntimeEnvironmentSocket(environment, endpoint, on_terminal=notified.append)
    bridge = EnvironmentSocketToolBridge(endpoint)
    try:
        bridge.dispatch({"id": "one", "function": {"name": "bash", "arguments": {}}}, None)
        refused = bridge.dispatch(
            {"id": "two", "function": {"name": "bash", "arguments": {}}}, None
        )
    finally:
        owner.close()

    assert notified == ["completed"]
    assert environment.steps == 1
    assert refused.observation_payload()["error"]["termination_reason"] == "completed"


def test_terminal_notification_failure_is_retained(tmp_path: Path) -> None:
    class _Environment:
        def step(self, _action: object) -> EnvironmentTransition:
            return EnvironmentTransition(
                observation="done", reward=1.0, done=True, termination_reason="completed"
            )

    def fail_notification(reason: str) -> None:
        raise RuntimeError(f"cannot stop agent after {reason}")

    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
    owner = RuntimeEnvironmentSocket(_Environment(), endpoint, on_terminal=fail_notification)
    try:
        result = EnvironmentSocketToolBridge(endpoint).dispatch(
            {"id": "one", "function": {"name": "bash", "arguments": {}}}, None
        )
    finally:
        owner.close()

    assert result.observation_payload()["ok"] is True
    assert len(owner.errors) == 1
    assert "cannot stop agent after completed" in str(owner.errors[0])


def test_rejected_local_peers_do_not_poison_the_owned_session(tmp_path: Path) -> None:
    class _Environment:
        def step(self, _action: object) -> EnvironmentTransition:
            return EnvironmentTransition(observation="ok", reward=0.0, done=False)

    endpoint_path = tmp_path / ENVIRONMENT_SOCKET_NAME
    owner = RuntimeEnvironmentSocket(_Environment(), endpoint_path)
    endpoint = json.loads(endpoint_path.read_text())
    address = (endpoint["host"], endpoint["port"])
    try:
        with socket.create_connection(address) as connection:
            connection.sendall(b'{"token":"wrong","action":{}}\n')
            assert json.loads(connection.makefile().readline())["error"]["code"] == (
                "invalid_environment_bridge_token"
            )
        with socket.create_connection(address) as connection:
            connection.sendall(b"{")
        payload = (
            EnvironmentSocketToolBridge(endpoint_path)
            .dispatch({"id": "owned", "function": {"name": "bash", "arguments": {}}}, None)
            .observation_payload()
        )
    finally:
        owner.close()

    assert payload == {"ok": True, "content": "ok"}
    assert len(owner.transitions) == 1
    assert owner.errors == ()


@pytest.mark.parametrize("method", ("action", "list_tools"))
def test_close_rejects_received_requests_before_environment_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    from alphaapollo.common.environment.default import ExecutorToolBridge
    from alphaapollo.common.execution.tools import ToolCatalog

    received = threading.Event()
    release = threading.Event()
    accessed: list[str] = []

    class _Executor:
        @property
        def catalog(self) -> ToolCatalog:
            accessed.append("catalog")
            return ToolCatalog(())

        def execute(self, request: ToolRequest, _context: ExecutionContext) -> ToolResponse:
            accessed.append("execute")
            return ToolResponse(call_id=request.call_id, tool_id=request.tool_id, stdout="done")

    environment = DefaultEnvironment(tool_bridge=ExecutorToolBridge(_Executor()))
    environment.init(session_id="close-race", actor="test")
    original_receive = environment_socket_module._receive_json

    def receive_before_close(connection: socket.socket) -> dict[str, Any]:
        request = original_receive(connection)
        received.set()
        assert release.wait(timeout=5.0)
        return request

    monkeypatch.setattr(environment_socket_module, "_receive_json", receive_before_close)
    endpoint_path = tmp_path / ENVIRONMENT_SOCKET_NAME
    owner = RuntimeEnvironmentSocket(environment, endpoint_path)
    endpoint = json.loads(endpoint_path.read_text())
    request = {"token": endpoint["token"], "method": method}
    if method == "action":
        request["action"] = {
            "id": "late",
            "function": {"name": "write_result", "arguments": {}},
        }
    try:
        with (
            socket.create_connection((endpoint["host"], endpoint["port"]), timeout=5.0) as peer,
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as closer,
        ):
            try:
                peer.sendall(json.dumps(request).encode() + b"\n")
                assert received.wait(timeout=5.0)
                closing = closer.submit(owner.close)
                assert owner._closed.wait(timeout=5.0)
                release.set()
                with peer.makefile() as reader:
                    response = json.loads(reader.readline())
                closing.result(timeout=5.0)
            finally:
                release.set()
        assert response["error"]["code"] == "bridge_closed"
        assert accessed == []
        assert owner.transitions == ()
        assert owner.errors == ()
        assert owner.is_alive is False
    finally:
        release.set()
        owner.close()
        environment.close()


def test_close_fails_loudly_while_an_environment_step_is_in_flight(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()

    class _Environment:
        def step(self, _action: object) -> EnvironmentTransition:
            started.set()
            assert release.wait(timeout=10.0)
            return EnvironmentTransition(observation="done", reward=0.0, done=False)

    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
    owner = RuntimeEnvironmentSocket(_Environment(), endpoint)
    results: list[dict[str, Any]] = []

    def dispatch() -> None:
        results.append(
            EnvironmentSocketToolBridge(endpoint)
            .dispatch({"id": "slow", "function": {"name": "bash", "arguments": {}}}, None)
            .observation_payload()
        )

    worker = threading.Thread(target=dispatch)
    worker.start()
    assert started.wait(timeout=2.0)

    with pytest.raises(RuntimeError, match="in-flight step"):
        owner.close()
    assert owner.is_alive is True

    release.set()
    worker.join(timeout=2.0)
    owner.close()

    assert worker.is_alive() is False
    assert owner.is_alive is False
    assert results == [{"ok": True, "content": "done"}]
    assert len(owner.transitions) == 1


def test_build_server_rejects_a_selection_it_cannot_serve() -> None:
    for tool_ids, expected in (
        (("not_a_tool",), KeyError),
        (("python",), ValueError),  # internal, never model-visible
        ((), ValueError),
        ("bash", ValueError),  # a bare string would iterate into characters
    ):
        with pytest.raises(expected):
            tool_bridge.build_server(FakeToolBridge(()), CONTEXT, tool_ids=tool_ids)
    with pytest.raises(ValueError, match="unselected tool ids"):
        tool_bridge.build_server(
            FakeToolBridge(()),
            CONTEXT,
            tool_ids=("bash",),
            failure_guidance={"read": "not selected"},
        )
    with pytest.raises(ValueError, match="non-empty tool ids and messages"):
        tool_bridge.build_server(
            FakeToolBridge(()),
            CONTEXT,
            tool_ids=("bash",),
            failure_guidance={1: "invalid key", "read": "also unselected"},
        )
    with pytest.raises(ValueError, match="tool_result_feedback must be one of"):
        tool_bridge.build_server(
            FakeToolBridge(()),
            CONTEXT,
            tool_ids=("bash",),
            tool_result_feedback="verbose",
        )
    with pytest.raises(ValueError, match="raw tool_result_feedback"):
        tool_bridge.build_server(
            FakeToolBridge(()),
            CONTEXT,
            tool_ids=("bash",),
            failure_guidance={"bash": "unused"},
            tool_result_feedback="raw",
        )


def test_the_entrypoint_serves_the_selected_tools_over_real_stdio() -> None:
    # What an agent CLI actually spawns. No sandbox is acquired: the gateway
    # session opens lazily on the first call, so listing needs no container.
    selected = [
        "read",
        "python_execute",
        "cgal_surface_remesh",
        "matlab_execute",
        "sage_execute",
        "regina_inspect",
        "regina_propose_or_apply",
    ]

    async def _run() -> dict[str, Any]:
        async with _stdio_client("--tools", ",".join(selected)) as client:
            tools = (await client.list_tools()).tools
            return {
                tool.name: {"description": tool.description, "input_schema": tool.inputSchema}
                for tool in tools
            }

    advertised = anyio.run(_run)

    assert list(advertised) == selected
    assert "fresh interpreter" in advertised["python_execute"]["description"]
    assert "four total calls" in advertised["cgal_surface_remesh"]["description"]
    assert (
        "upper 55% of z"
        in advertised["cgal_surface_remesh"]["input_schema"]["properties"]["focus"]["description"]
    )
    assert "persistent Engine" in advertised["matlab_execute"]["description"]
    assert "fresh Sage process" in advertised["sage_execute"]["description"]
    assert "no hidden interpreter" in advertised["regina_inspect"]["description"]
    for tool_id in selected[1:]:
        description = advertised[tool_id]["description"]
        assert "Example" in description or "Start with" in description


@pytest.mark.parametrize("feedback", ["guided", "raw"])
@pytest.mark.parametrize("runtime_owned", [False, True])
def test_math_entrypoint_expands_a_preset_and_guides_an_invalid_call(
    tmp_path: Path, feedback: str, runtime_owned: bool
) -> None:
    from alphaapollo.reasoning.runtime.external.bridge.tool_socket import (
        TOOL_SOCKET_NAME,
        open_runtime_tool_socket,
    )

    owner = (
        open_runtime_tool_socket(("regina_inspect", "regina_propose_or_apply"), tmp_path)
        if runtime_owned
        else None
    )
    arguments = ["--tools", "preset-math-topology", "--tool-result-feedback", feedback]
    if runtime_owned:
        arguments.extend(("--tool-socket", str(tmp_path / TOOL_SOCKET_NAME)))

    async def _run() -> tuple[list[str], Any]:
        async with _stdio_client(*arguments) as client:
            names = [tool.name for tool in (await client.list_tools()).tools]
            result = await client.call_tool("regina_propose_or_apply", {})
            return (names, result)

    try:
        names, result = anyio.run(_run)
    finally:
        if owner is not None:
            owner.close()

    assert names == ["regina_inspect", "regina_propose_or_apply"]
    assert result.isError is True
    assert result.structuredContent["error"]["code"] == "invalid_arguments"
    assert json.loads(result.content[0].text) == result.structuredContent
    assert len(result.content) == 1
    if feedback == "guided":
        assert "Enumerate first" in result.structuredContent["guidance"]
    else:
        assert "guidance" not in result.structuredContent


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_LIVE_MATH_TOOLS") != "1",
    reason="needs ALPHAAPOLLO_LIVE_MATH_TOOLS=1 and rootless Podman",
)
def test_live_entrypoint_executes_public_python_in_the_shared_sandbox() -> None:

    async def _run() -> Any:
        async with _stdio_client("--tools", "python_execute", "--timeout-s", "30") as client:
            return await client.call_tool("python_execute", {"code": "6 * 7"})

    result = anyio.run(_run)

    assert result.isError is False
    assert result.structuredContent["tool_id"] == "python_execute"
    assert result.structuredContent["stdout"] == "42\n"


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_LIVE_MATH_TOOLS") != "1"
    or shutil.which("podman") is None
    or not Path("/proc").is_dir(),
    reason="needs ALPHAAPOLLO_LIVE_MATH_TOOLS=1, rootless Podman, and procfs",
)
def test_sigterm_releases_the_real_python_sandbox() -> None:
    stdio = pytest.importorskip("mcp.client.stdio")
    session = pytest.importorskip("mcp.client.session")
    marker = f"sigterm-cleanup-{time.time_ns()}"
    owned_id: str | None = None
    params = stdio.StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            BRIDGE_MODULE,
            "--tools",
            "python_execute",
            "--session-id",
            marker,
            "--timeout-s",
            "30",
        ],
    )

    async def _run() -> None:
        nonlocal owned_id
        async with stdio.stdio_client(params) as (read_stream, write_stream):
            async with session.ClientSession(read_stream, write_stream) as client:
                await client.initialize()
                result = await client.call_tool(
                    "python_execute",
                    {"code": "import socket; print(42); print(socket.gethostname())"},
                )
                answer, hostname = result.structuredContent["stdout"].splitlines()
                assert answer == "42"
                owned_id = _sandbox_container_id(hostname)
            os.kill(_process_with_marker(marker), signal.SIGTERM)

    try:
        anyio.run(_run)
        assert owned_id is not None
        for _ in range(50):
            if not _container_exists(owned_id):
                break
            time.sleep(0.1)
        assert not _container_exists(owned_id)
    finally:
        if owned_id is not None and _container_exists(owned_id):
            subprocess.run(
                ["podman", "rm", "--force", owned_id],
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )


def _sandbox_container_id(hostname: str) -> str:
    """Resolve the sandbox's own default hostname, never a global name-set delta."""
    assert re.fullmatch(r"[0-9a-f]{12}", hostname), "unexpected sandbox hostname"
    completed = subprocess.run(
        ["podman", "inspect", "--type", "container", hostname],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    inspected = json.loads(completed.stdout)
    assert len(inspected) == 1
    container = inspected[0]
    container_id = container["Id"]
    assert re.fullmatch(r"[0-9a-f]{64}", container_id)
    assert container_id.startswith(hostname)
    assert container["Config"]["Hostname"] == hostname
    assert container["Name"].removeprefix("/").startswith("apollo_pod_")
    return container_id


def _container_exists(container_id: str) -> bool:
    completed = subprocess.run(
        ["podman", "container", "exists", container_id],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode in (0, 1), completed.stderr
    return completed.returncode == 0


@pytest.mark.parametrize("invalid", [None, "id", "hostname", "name", "multiple"])
def test_sigterm_cleanup_resolves_only_the_sandbox_container(monkeypatch, invalid):
    hostname = "123456789abc"
    container_id = hostname + "0" * 52
    inspected = {"Id": container_id, "Name": "apollo_pod_owned", "Config": {"Hostname": hostname}}
    if invalid == "id":
        inspected["Id"] = "f" * 64
    elif invalid == "hostname":
        inspected["Config"]["Hostname"] = "other-task"
    elif invalid == "name":
        inspected["Name"] = "other-task"
    payload = [inspected, inspected] if invalid == "multiple" else [inspected]
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    monkeypatch.setattr(subprocess, "run", run)
    if invalid is None:
        assert _sandbox_container_id(hostname) == container_id
    else:
        with pytest.raises(AssertionError):
            _sandbox_container_id(hostname)
    assert calls == [["podman", "inspect", "--type", "container", hostname]]


def test_sigterm_cleanup_rejects_non_container_hostnames_before_effects(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid ownership evidence must not invoke Podman")

    monkeypatch.setattr(subprocess, "run", unexpected)
    with pytest.raises(AssertionError, match="unexpected sandbox hostname"):
        _sandbox_container_id("other-user-task")


def _process_with_marker(marker: str) -> int:
    matches: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        except (OSError, UnicodeDecodeError):
            continue
        if marker in command and BRIDGE_MODULE in command:
            matches.append(int(entry.name))
    if len(matches) != 1:
        raise AssertionError(f"expected one MCP process for {marker!r}, found {matches}")
    return matches[0]


def test_the_environment_entrypoint_serves_tools_over_real_stdio(tmp_path: Path) -> None:
    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME

    class Environment:
        def step(self, _action: object) -> EnvironmentTransition:
            return EnvironmentTransition(observation="unused", reward=0, done=False)

    owner = RuntimeEnvironmentSocket(Environment(), endpoint)

    async def _run() -> list[str]:
        async with _stdio_client(
            "--tools", "bash", "--environment-socket", str(endpoint)
        ) as client:
            return [tool.name for tool in (await client.list_tools()).tools]

    try:
        assert anyio.run(_run) == ["bash"]
    finally:
        owner.close()


# --- the wiring: how each CLI is told about it -------------------------------


def test_the_bridge_declaration_names_this_interpreter_and_its_limits() -> None:
    assert alphaapollo_bridge(tool_ids=("read", "bash"), timeout_s=30, max_tool_calls=4) == {
        # sys.executable, not `python`: the CLI inherits the operator's PATH.
        "command": sys.executable,
        "args": [
            "-m",
            BRIDGE_MODULE,
            "--tools",
            "read,bash",
            "--tool-result-feedback",
            "guided",
            "--timeout-s",
            "30.0",
            "--max-tool-calls",
            "4",
        ],
        "env": {"PYTHONPATH": str(Path(__file__).resolve().parents[3])},
    }


def test_a_malformed_declaration_fails_before_any_agent_starts() -> None:
    with pytest.raises(ValueError, match="tool_result_feedback must be one of"):
        alphaapollo_bridge(tool_ids=("bash",), tool_result_feedback="verbose")
    with pytest.raises(ValueError, match="unknown keys"):
        normalize_mcp_servers({"s": {"command": "python", "transport": "stdio"}})
    for spec in ({}, {"command": "python", "url": "https://x.invalid"}):
        with pytest.raises(ValueError, match="exactly one"):
            normalize_mcp_servers({"s": spec})
    with pytest.raises(TypeError, match="must be a string"):
        normalize_mcp_servers({"s": {"command": "python", "args": [7]}})


def test_an_http_server_survives_normalization_for_the_clients_that_can_use_one() -> None:
    assert normalize_mcp_servers({"s": {"url": "https://x.invalid", "headers": {"A": "b"}}}) == {
        "s": {"url": "https://x.invalid", "headers": {"A": "b"}}
    }


def test_claude_argv_pins_the_run_to_the_declared_servers() -> None:
    argv = ClaudeCodeSession(
        safe_mode=False, mcp_servers={"alphaapollo": alphaapollo_bridge(tool_ids=("bash",))}
    ).argv(TASK)

    document = json.loads(argv[argv.index("--mcp-config") + 1])
    assert document["mcpServers"]["alphaapollo"]["command"] == sys.executable
    assert "--strict-mcp-config" in argv
    # Bridging forfeits --safe-mode, so isolation is bought back where it can be.
    assert argv[argv.index("--setting-sources") + 1] == ""


def test_codex_argv_appends_bridge_overrides_after_explicit_ones() -> None:
    argv = CodexSession(
        config_overrides=("model_provider=oss",),
        mcp_servers={"alphaapollo": {"command": "python", "args": ["-m", BRIDGE_MODULE]}},
        mcp_auto_approve_tools={"alphaapollo": ("bash",)},
    ).argv()

    assert argv[argv.index("model_provider=oss") + 1] == "-c"
    assert 'mcp_servers.alphaapollo.command="python"' in argv
    assert f'mcp_servers.alphaapollo.args=["-m", "{BRIDGE_MODULE}"]' in argv
    assert 'mcp_servers.alphaapollo.tools.bash.approval_mode="approve"' in argv
    assert "--approve-for-me" not in argv
    assert argv[argv.index("-s") + 1] == "read-only"


def test_each_agent_refuses_the_setting_that_would_silently_drop_the_bridge() -> None:
    stdio = {"s": {"command": "python"}}

    # --safe-mode disables MCP servers even when named on the command line.
    with pytest.raises(ValueError, match="safe_mode"):
        ClaudeCodeSession(safe_mode=True, mcp_servers=stdio)
    with pytest.raises(ValueError, match="explicit auto-approved tool ids"):
        CodexSession(mcp_servers=stdio)
    with pytest.raises(ValueError, match="sandbox must be"):
        CodexSession(sandbox=None)
    with pytest.raises(ValueError, match="undeclared servers"):
        CodexSession(mcp_auto_approve_tools={"s": ("bash",)})
    # --no-tools would disable extension tools too; the default mode would leave
    # pi's own tools beside ours.
    for mode in ("default", "none"):
        with pytest.raises(ValueError, match="bridged run must use"):
            PiSession(tool_mode=mode, mcp_servers=stdio)
    with pytest.raises(ValueError, match="stdio only"):
        PiSession(tool_mode="no_builtin", mcp_servers={"s": {"url": "https://x.invalid"}})


# --- live -------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_LIVE_BRIDGED_PI") != "1" or shutil.which("pi") is None,
    reason="needs ALPHAAPOLLO_LIVE_BRIDGED_PI=1, the pi CLI, and podman",
)
def test_live_pi_calls_the_bridged_tools_under_their_native_names(tmp_path: Path) -> None:
    from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime

    runtime = ExternalAgentRuntime(
        lambda: PiSession(
            tool_mode="no_builtin",
            mcp_servers={"alphaapollo": alphaapollo_bridge(tool_ids=("bash",), timeout_s=60)},
            timeout_s=300.0,
        ),
        agent="pi",
        model="default",
        workspace_root=tmp_path,
    )
    result = runtime.run(
        AgentTask(
            task_id="bridged-pi",
            system="End with exactly: Final answer: <number>",
            prompt="Run `python -c 'print(9//3*60 + 24)'` in the shell and report what it printed.",
        )
    )

    assert result.termination_reason == "final"
    assert "204" in result.final_text
    # A pi extension registers plain names, so the bridged surface is the same
    # one the AlphaApollo runtime shows its own model. No other agent can do it.
    called = [call.name for turn in result.turns for call in turn.generation_response.tool_calls]
    assert called == ["bash"]
    assert all(turn.generation_response.is_trainable is False for turn in result.turns)


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_LIVE_BRIDGED_CLAUDE") != "1" or shutil.which("claude") is None,
    reason="needs ALPHAAPOLLO_LIVE_BRIDGED_CLAUDE=1, the claude CLI, and podman",
)
def test_live_claude_code_solves_a_task_with_only_bridged_tools(tmp_path: Path) -> None:
    from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime

    runtime = ExternalAgentRuntime(
        lambda: ClaudeCodeSession(
            model="sonnet",
            safe_mode=False,
            tools=[],
            permission_mode="bypassPermissions",
            mcp_servers={"alphaapollo": alphaapollo_bridge(tool_ids=("bash",), timeout_s=60)},
            timeout_s=300.0,
        ),
        agent="claude_code",
        model="sonnet",
        workspace_root=tmp_path,
    )
    result = runtime.run(
        AgentTask(
            task_id="bridged-claude",
            system="End with exactly: Final answer: <number>",
            prompt="Run `python -c 'print(9//3*60 + 24)'` in the shell and report what it printed.",
        )
    )

    assert result.termination_reason == "final"
    assert "204" in result.final_text
    # Built-ins are off and MCP config is strict, so this was the only tool the
    # model had: the answer came out of AlphaApollo's sandbox, not Claude's.
    called = [call.name for turn in result.turns for call in turn.generation_response.tool_calls]
    assert called == ["mcp__alphaapollo__bash"]
    assert all(turn.generation_response.is_trainable is False for turn in result.turns)


# --- Environment-owned tools over the bridge (#353 section 6b) ---------------


def _robotics_spec(tool_id: str) -> Any:
    from alphaapollo.common.execution.tools.robotics import ROBOTICS_TOOL_SPECS

    for spec in ROBOTICS_TOOL_SPECS:
        if spec.tool_id == tool_id:
            return spec
    raise AssertionError(f"no robotics spec named {tool_id!r}")


@pytest.mark.parametrize("environment_owned", [False, True])
def test_robotics_tools_require_a_published_or_explicit_catalog(environment_owned) -> None:
    with pytest.raises(KeyError, match="vla_act"):
        tool_bridge.build_server(
            FakeToolBridge(()), CONTEXT, tool_ids=("vla_act",), environment_owned=environment_owned
        )


def test_an_internal_environment_tool_is_never_bridged() -> None:
    from dataclasses import replace as dataclass_replace

    hidden = dataclass_replace(_robotics_spec("vla_act"), model_visible=False)

    class Bridge:
        def tool_specs(self):
            return (hidden,)

    with pytest.raises(ValueError, match="internal"):
        tool_bridge.build_server(Bridge(), CONTEXT, tool_ids=("vla_act",), environment_owned=True)


def test_a_robotics_tool_call_reaches_the_runtime_owned_environment(tmp_path: Path) -> None:
    """End to end: the call the agent makes must step the real Environment.

    Config validation already passed for such a run before this fix, so the
    only thing that ever proved the path works is exercising it.
    """

    class _Environment:
        def __init__(self) -> None:
            self.actions: list[object] = []

        def tool_specs(self):
            return (_robotics_spec("vla_act"), _robotics_spec("finish"))

        def step(self, action: object) -> EnvironmentTransition:
            self.actions.append(action)
            return EnvironmentTransition(
                observation=(
                    "<tool_response>\n"
                    '{"ok": true, "environment_success": null, "turns_used": 1}\n'
                    "</tool_response>"
                ),
                reward=0.0,
                done=False,
                metadata={"tool_request": {"tool_id": "vla_act"}},
            )

    environment = _Environment()
    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
    owner = RuntimeEnvironmentSocket(environment, endpoint)
    try:
        result = _call(
            EnvironmentSocketToolBridge(endpoint),
            "vla_act",
            {"instruction": "pick up the bowl", "max_actions": 25},
            tool_ids=("vla_act", "finish"),
            environment_owned=True,
        )
    finally:
        owner.close()

    assert result.structuredContent == {
        "ok": True,
        "environment_success": None,
        "turns_used": 1,
    }
    action = environment.actions[0]
    assert isinstance(action, dict)
    assert action["function"]["name"] == "vla_act"
    assert action["function"]["arguments"] == {
        "instruction": "pick up the bowl",
        "max_actions": 25,
    }


# --- the model-visible boundary across the bridge (#292 method, #353 6b path) --


_BRIDGE_CANARIES = (
    "PRIVATE-BDDL-CANARY",
    "PRIVATE-INITIAL-STATE-CANARY",
    "PRIVATE-ORACLE-CANARY",
    "PRIVATE-TIMESTAMP-CANARY",
)


def _canary_robot_environment() -> tuple[Any, Any]:
    """A real RobotEnvironment whose Backend is full of private material.

    The native path already proves its own projection drops this. The bridge
    re-projects the same transition a second time in ``_tool_payload``, and that
    surface has never been crossed by a canary.
    """

    from alphaapollo.common.environment.default.bridge import ToolBridgeResult
    from alphaapollo.common.environment.robotics import RobotEnvironment
    from alphaapollo.common.execution import ToolRequest, ToolResponse
    from alphaapollo.common.execution.robotics import (
        BackendRobotEpisode,
        EpisodeResetContext,
        RobotObservation,
        RobotTask,
        RobotTransition,
    )
    from alphaapollo.common.execution.robotics.backends.fake import FakeBackend
    from alphaapollo.common.execution.tools import ToolCatalog
    from alphaapollo.common.execution.tools.robotics import ROBOTICS_TOOL_SPECS

    private = RobotObservation(
        state={"oracle": "PRIVATE-ORACLE-CANARY"},
        timestamp="PRIVATE-TIMESTAMP-CANARY",
        backend_metadata={
            "environment": {
                "bddl_file": "PRIVATE-BDDL-CANARY",
                "init_states_file": "PRIVATE-INITIAL-STATE-CANARY",
            },
            "oracle_state": "PRIVATE-ORACLE-CANARY",
        },
    )
    backend = FakeBackend(
        initial_observation=private,
        transitions=[
            RobotTransition(
                observation=private,
                steps_used=1,
                terminated=False,
                truncated=False,
                success=None,
            )
        ],
    )
    episode = BackendRobotEpisode(
        backend=backend,
        task=RobotTask(
            task_id="t1",
            benchmark="fake",
            instruction="pick up the cup",
            environment_version="test-v1",
            backend_metadata={},
        ),
        reset_context=EpisodeResetContext(episode_id="s1", initial_state_index=0, simulator_seed=7),
    )

    class _ToolBridge:
        """Answer vla_act with a result that also carries private material."""

        def dispatch(self, action: Any, _context: Any) -> ToolBridgeResult:
            call_id = str(action.get("id") or "call")
            request = ToolRequest(
                call_id=call_id,
                tool_id="vla_act",
                arguments={"instruction": "pick up the cup", "max_actions": 1},
            )
            response = ToolResponse(
                call_id=call_id,
                tool_id="vla_act",
                stdout=json.dumps(
                    {
                        "actions_requested": 1,
                        "actions_executed": 1,
                        "simulator_steps_executed": 1,
                        "vla_inference_calls": 1,
                        "action_chunks": 1,
                        # A provider that leaks: the projection must drop it.
                        "inference_metadata": {"provider": "PRIVATE-ORACLE-CANARY"},
                    }
                ),
            )
            return ToolBridgeResult(
                request=request,
                response=response,
                record=ToolCallRecord(tool_id="vla_act", stdout=response.stdout),
            )

        def close(self) -> None:
            return None

    environment = RobotEnvironment(
        episode=episode,
        instruction="pick up the cup",
        task_id="t1",
        benchmark="fake",
        tool_bridge=_ToolBridge(),
        catalog=ToolCatalog(
            tuple(
                spec
                for spec in ROBOTICS_TOOL_SPECS
                if spec.tool_id not in {"control_arm", "control_body", "navigate_to"}
            )
        ),
    )
    return environment, backend


def _canary_context() -> Any:
    from alphaapollo.common.environment.base import EnvironmentContext

    return EnvironmentContext(
        session_id="s1",
        actor="solver",
        task_id="t1",
        user_prompt="pick up the cup",
    )


def _assert_the_episode_really_ran(owner: Any, backend: Any, result: Any) -> None:
    """Positive control: prove the tool succeeded before trusting any absence.

    An episode that failed on an internal error also contains none of the
    canaries, so without this an absence assertion passes while proving nothing.
    This caught exactly that: an invalid tool result made the Environment
    terminate before it ever projected anything.
    """

    assert backend.task is not None, "the Backend never reset"
    assert owner.transitions, "no tool call reached the Environment"
    payload = json.loads(result.structuredContent["content"])
    assert "error" not in payload, f"the episode failed instead of running: {payload.get('error')}"
    assert payload["tool"]["tool_id"] == "vla_act"
    assert payload["tool"]["result"]["actions_executed"] == 1
    assert "PRIVATE-BDDL-CANARY" in json.dumps(backend.observe().to_dict(), default=str), (
        "the Backend was supposed to hold the private material the agent must not see"
    )


def test_private_backend_material_does_not_cross_the_bridge(tmp_path: Path) -> None:
    """The bridge re-projects the transition; the canaries must not survive it.

    Four surfaces are checked, because a leak on any one of them reaches the
    agent: the MCP ``structuredContent``, the MCP content blocks, the decoded
    ``_tool_payload`` dict, and the observation the transition carries.
    """

    environment, backend = _canary_robot_environment()
    environment.init(_canary_context())
    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
    owner = RuntimeEnvironmentSocket(environment, endpoint)
    try:
        result = _call(
            EnvironmentSocketToolBridge(endpoint),
            "vla_act",
            {"instruction": "pick up the cup", "max_actions": 1},
            tool_ids=("vla_act", "finish"),
            environment_owned=True,
        )
    finally:
        owner.close()

    surfaces = json.dumps(
        {
            "structured": result.structuredContent,
            "content": [block.model_dump(mode="json") for block in result.content],
        },
        default=str,
        sort_keys=True,
    )
    transitions = json.dumps(
        [transition.observation for transition in owner.transitions], default=str
    )

    for canary in _BRIDGE_CANARIES:
        assert canary not in surfaces, f"{canary} reached the agent through the bridge"
        assert canary not in transitions

    # Positive control. Without it this test would also pass if the episode had
    # simply never run, which is the failure mode an absence-only assertion hides.
    _assert_the_episode_really_ran(owner, backend, result)


def test_structural_private_keys_never_appear_in_a_bridged_result(tmp_path: Path) -> None:
    """Names, not just values. A key can leak a shape even with an empty value."""

    environment, _ = _canary_robot_environment()
    environment.init(_canary_context())
    endpoint = tmp_path / ENVIRONMENT_SOCKET_NAME
    owner = RuntimeEnvironmentSocket(environment, endpoint)
    try:
        result = _call(
            EnvironmentSocketToolBridge(endpoint),
            "vla_act",
            {"instruction": "pick up the cup", "max_actions": 1},
            tool_ids=("vla_act", "finish"),
            environment_owned=True,
        )
    finally:
        owner.close()

    encoded = json.dumps(
        {
            "structured": result.structuredContent,
            "content": [block.model_dump(mode="json") for block in result.content],
        },
        default=str,
    )
    for private_key in (
        "backend_metadata",
        "artifact_refs",
        "timestamp",
        "provider_metadata",
        "backend_info",
        "oracle_state",
        "bddl_file",
        "init_states_file",
        "inference_metadata",
        "vla_inference_calls",
    ):
        assert private_key not in encoded, f"{private_key} reached the agent through the bridge"


def test_explicit_robotics_catalog_is_supported_without_an_environment_capability() -> None:
    selected = (_robotics_spec("finish"), _robotics_spec("vla_act"))
    server = tool_bridge.build_server(
        FakeToolBridge(()),
        CONTEXT,
        tool_ids=("vla_act", "finish"),
        specs=selected,
        environment_owned=True,
    )

    assert [tool.name for tool in _list_tools(server).tools] == ["vla_act", "finish"]


def test_mcp_catalog_uses_runtime_environment_schema_and_refuses_ungranted_tools(
    tmp_path: Path,
) -> None:
    from alphaapollo.common.execution.tools.robotics import vla_act_spec

    narrowed = vla_act_spec(max_actions_limit=3)

    reads = []

    class Environment:
        def tool_specs(self) -> tuple[Any, ...]:
            reads.append("catalog")
            return (narrowed,)

        def step(self, action: Any) -> Any:
            raise AssertionError("catalog discovery must not execute an action")

    owner = RuntimeEnvironmentSocket(Environment(), tmp_path / ENVIRONMENT_SOCKET_NAME)
    bridge = EnvironmentSocketToolBridge(tmp_path / ENVIRONMENT_SOCKET_NAME)
    try:
        server = tool_bridge.build_server(
            bridge,
            CONTEXT,
            tool_ids=("vla_act",),
            environment_owned=True,
            specs=(_robotics_spec("vla_act"),),
        )

        listed = _list_tools(server)
        assert listed.tools[0].inputSchema == narrowed.to_openai_tool()["function"]["parameters"]
        assert _list_tools(server).tools == listed.tools
        assert reads == ["catalog"]
        assert owner.transitions == ()
        with pytest.raises(KeyError, match="finish"):
            tool_bridge.build_server(bridge, CONTEXT, tool_ids=("finish",), environment_owned=True)
    finally:
        owner.close()


@pytest.mark.parametrize("timeout_s", [0, -1, True, float("nan"), float("inf")])
def test_environment_proxy_rejects_invalid_timeout(tmp_path, timeout_s):
    with pytest.raises(ValueError, match="finite and positive"):
        EnvironmentSocketToolBridge(tmp_path / ENVIRONMENT_SOCKET_NAME, timeout_s=timeout_s)


def test_environment_proxy_timeout_does_not_repeat_an_in_flight_action(tmp_path):
    import threading

    released = threading.Event()
    calls = []

    class Environment:
        def step(self, action):
            calls.append(action)
            assert released.wait(5), "test must release the blocked environment"
            return EnvironmentTransition(observation="finished", reward=0.0, done=True)

    owner = RuntimeEnvironmentSocket(Environment(), tmp_path / ENVIRONMENT_SOCKET_NAME)
    bridge = EnvironmentSocketToolBridge(tmp_path / ENVIRONMENT_SOCKET_NAME, timeout_s=0.05)
    try:
        with pytest.raises(TimeoutError):
            bridge.dispatch({"command": "single-attempt"}, CONTEXT)
        assert calls == [{"command": "single-attempt"}]
    finally:
        released.set()
        owner.close()
    assert not owner.is_alive


def test_environment_proxy_close_unblocks_waiter_without_replaying_action(tmp_path):
    import threading

    entered = threading.Event()
    released = threading.Event()
    calls = []
    errors = []

    class Environment:
        def step(self, action):
            calls.append(action)
            entered.set()
            assert released.wait(5), "test must release the blocked environment"
            return EnvironmentTransition(observation="finished", reward=0.0, done=True)

    owner = RuntimeEnvironmentSocket(Environment(), tmp_path / ENVIRONMENT_SOCKET_NAME)
    bridge = EnvironmentSocketToolBridge(tmp_path / ENVIRONMENT_SOCKET_NAME, timeout_s=5)

    def dispatch():
        try:
            bridge.dispatch({"command": "single-attempt"}, CONTEXT)
        except (OSError, EOFError) as exc:
            errors.append(exc)
        except ValueError as exc:
            # A local shutdown can return EOF before any JSON newline is read.
            assert str(exc) == "Environment bridge requires exactly one JSON line"
            errors.append(exc)

    waiter = threading.Thread(target=dispatch)
    waiter.start()
    try:
        assert entered.wait(1)
        bridge.close()
        waiter.join(timeout=1)
        assert not waiter.is_alive()
        assert len(errors) == 1
        assert calls == [{"command": "single-attempt"}]
        with pytest.raises(RuntimeError, match="closed"):
            bridge.dispatch({"command": "must-not-execute"}, CONTEXT)
    finally:
        released.set()
        bridge.close()
        owner.close()
        waiter.join(timeout=1)
