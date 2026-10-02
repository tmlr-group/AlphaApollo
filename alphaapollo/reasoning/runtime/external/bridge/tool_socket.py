# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Own Workflow-granted workspace tools outside the external CLI process group.

Each Agent invocation owns one Gateway, including when its conversation or
workspace continues. The MCP child only relays actions and canonical payloads;
these tools are not projected as a task-owned Environment.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.common.environment.default.bridge import ToolBridge
from alphaapollo.common.execution import ExecutionContext
from alphaapollo.common.execution.sandbox.base import CancellationToken
from alphaapollo.reasoning.runtime.external.bridge._action_socket import ActionSocket

TOOL_SOCKET_NAME = ".alphaapollo-tools.json"


class RuntimeToolSocket(ActionSocket):
    def __init__(
        self,
        bridge: ToolBridge,
        path: Path,
        context: ExecutionContext,
        *,
        cancellation: CancellationToken | None = None,
    ) -> None:
        self._bridge = bridge
        self._context = context
        self._cancellation = cancellation
        self._released = False
        self._release_error: BaseException | None = None
        self._release_error_reported = False
        self._release_lock = threading.Lock()
        self._owner_close_lock = threading.Lock()
        try:
            # A slow tool still owns cleanup after close's bounded wait. Keep
            # the worker alive until its bounded execution and release finish.
            super().__init__(path, daemon=False)
        except BaseException:
            self._release()
            raise

    def _dispatch(self, action: Mapping[str, Any]) -> dict[str, Any]:
        result = self._bridge.dispatch(action, self._context)
        return {"payload": result.observation_payload()}

    def _serve(self) -> None:
        try:
            super()._serve()
        finally:
            # Never release a backend concurrently with an in-flight dispatch.
            self._release()

    def _release(self) -> None:
        with self._release_lock:
            if self._released:
                return
            try:
                self._bridge.close()
            except BaseException as exc:  # noqa: BLE001 - retained for the owning Runtime
                self._release_error = exc
            else:
                self._released = True
                self._release_error = None

    def close(self) -> None:
        with self._owner_close_lock:
            if self._cancellation is not None:
                self._cancellation.cancel()
            super().close()
            if self._release_error is not None and self._release_error_reported:
                self._release()
            if self._release_error is not None:
                self._release_error_reported = True
                raise self._release_error


def open_runtime_tool_socket(tool_ids: Sequence[str], workspace: Path) -> RuntimeToolSocket:
    from alphaapollo.common.execution.tools.math import math_bridge_limits
    from alphaapollo.reasoning.runtime.external.bridge.local_tools import (
        build_tool_bridge,
        tool_specs,
    )

    timeout_s, max_tool_calls = math_bridge_limits(tool_ids)
    cancellation = CancellationToken()
    bridge = build_tool_bridge(
        tool_ids,
        specs=tool_specs(tool_ids),
        max_tool_calls=max_tool_calls,
        workspace=workspace,
        cancellation=cancellation,
    )
    context = ExecutionContext(session_id=f"runtime-tools-{uuid.uuid4().hex}", timeout_s=timeout_s)
    return RuntimeToolSocket(
        bridge, workspace / TOOL_SOCKET_NAME, context, cancellation=cancellation
    )
