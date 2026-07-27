"""Policy-free runtime tool execution seam.

Requests, responses, and pre-execution errors are short-lived runtime records.
Persisted audit data uses :class:`alphaapollo.schema.ToolCallRecord` so backend
handles and arbitrary execution objects do not leak into the durable Schema bus.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from alphaapollo.schema import ArtifactRef
from alphaapollo.schema.json_value import require_json_value

_TOOL_ERROR_STAGES = frozenset({"parse", "catalog", "policy", "acquire"})


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    """System-owned context for one atomic tool invocation.

    The upper layer supplies these values. They must never be accepted from the
    model-controlled tool arguments. ``timeout_s`` is the system/policy hard
    upper bound. A tool may request a shorter timeout, but never a longer one.
    Policy must fail closed when an execution profile requires a timeout and
    the selected backend cannot enforce it.
    """

    session_id: str
    branch_id: str = "main"
    workspace_snapshot_ref: str | None = None
    actor: str = "solver"
    mode: str = "default"
    timeout_s: float | None = None

    def __post_init__(self) -> None:
        for field_name in ("session_id", "branch_id", "actor", "mode"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be non-empty")
        if self.workspace_snapshot_ref is not None and (
            not isinstance(self.workspace_snapshot_ref, str)
            or not self.workspace_snapshot_ref.strip()
        ):
            raise ValueError("workspace_snapshot_ref must be non-empty when provided")
        if self.timeout_s is not None:
            if (
                isinstance(self.timeout_s, bool)
                or not isinstance(self.timeout_s, (int, float))
                or not math.isfinite(self.timeout_s)
                or self.timeout_s <= 0
            ):
                raise ValueError("timeout_s must be a finite positive number when provided")

    def effective_timeout_s(self, requested_s: float | None = None) -> float | None:
        """Return the smaller applicable system and tool-requested timeout."""
        if requested_s is not None and (
            isinstance(requested_s, bool)
            or not isinstance(requested_s, (int, float))
            or not math.isfinite(requested_s)
            or requested_s <= 0
        ):
            raise ValueError("requested_s must be a finite positive number when provided")
        if self.timeout_s is None:
            return requested_s
        if requested_s is None:
            return self.timeout_s
        return min(self.timeout_s, requested_s)


@dataclass(frozen=True, slots=True)
class ToolRequest:
    """Canonical runtime request for one atomic tool call.

    ``call_id`` and ``source`` are provider/ingress metadata. Only ``arguments``
    are model-controlled tool parameters.
    """

    call_id: str
    tool_id: str
    arguments: dict[str, Any] = field(default_factory=dict)
    source: str = "direct"

    def __post_init__(self) -> None:
        for field_name in ("call_id", "tool_id", "source"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be non-empty")
        if not isinstance(self.arguments, dict):
            raise TypeError("arguments must be a dict")
        arguments = deepcopy(self.arguments)
        require_json_value(arguments, path="$.arguments")
        object.__setattr__(self, "arguments", arguments)


@dataclass(frozen=True, slots=True)
class ToolError:
    """Typed failure raised before a backend execution attempt begins."""

    stage: str
    code: str
    message: str
    call_id: str | None = None
    tool_id: str | None = None

    def __post_init__(self) -> None:
        if self.stage not in _TOOL_ERROR_STAGES:
            allowed = ", ".join(sorted(_TOOL_ERROR_STAGES))
            raise ValueError(f"stage must be one of: {allowed}")
        for field_name in ("code", "message"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be non-empty")
        for field_name in ("call_id", "tool_id"):
            value = getattr(self, field_name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field_name} must be non-empty when provided")


@dataclass(frozen=True, slots=True)
class ToolResponse:
    call_id: str
    tool_id: str
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    artifacts: tuple[ArtifactRef, ...] = ()

    def __post_init__(self) -> None:
        if not self.call_id.strip() or not self.tool_id.strip():
            raise ValueError("call_id and tool_id must be non-empty")
        if isinstance(self.exit_code, bool) or not isinstance(self.exit_code, int):
            raise TypeError("exit_code must be an int")


@runtime_checkable
class ToolExecutor(Protocol):
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse: ...


__all__ = [
    "ExecutionContext",
    "ToolError",
    "ToolExecutor",
    "ToolRequest",
    "ToolResponse",
]
