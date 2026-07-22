"""Policy-free runtime tool execution seam.

Requests/responses are short-lived runtime records. Persisted audit data uses
``schema.ToolCallRecord`` so backend handles and arbitrary execution objects do
not leak into the durable Schema bus.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from alphaapollo.schema import ArtifactRef


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    session_id: str
    branch_id: str = "main"
    workspace_snapshot_ref: str | None = None

    def __post_init__(self) -> None:
        if not self.session_id.strip():
            raise ValueError("session_id must be non-empty")
        if not self.branch_id.strip():
            raise ValueError("branch_id must be non-empty")


@dataclass(frozen=True, slots=True)
class ToolRequest:
    call_id: str
    tool_id: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.call_id.strip():
            raise ValueError("call_id must be non-empty")
        if not self.tool_id.strip():
            raise ValueError("tool_id must be non-empty")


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


__all__ = ["ExecutionContext", "ToolExecutor", "ToolRequest", "ToolResponse"]
