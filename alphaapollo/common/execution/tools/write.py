"""Atomic file-write adapter for the isolated workspace."""

from __future__ import annotations

from dataclasses import dataclass

from alphaapollo.common.execution.protocols import ToolRequest
from alphaapollo.common.execution.tools.workspace import WorkspaceTool, non_empty_string_problem


@dataclass(frozen=True, slots=True)
class WriteTool(WorkspaceTool):
    tool_id: str = "write"

    def validate_request(self, request: ToolRequest) -> str | None:
        problem = non_empty_string_problem(request.arguments.get("path"), "path")
        if problem is not None:
            return problem
        if not isinstance(request.arguments.get("content"), str):
            return "content must be a string"
        return None


__all__ = ["WriteTool"]
