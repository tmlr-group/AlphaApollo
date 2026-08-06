"""Text-file read adapter for the isolated workspace."""

from __future__ import annotations

from dataclasses import dataclass

from alphaapollo.common.execution.protocols import ToolRequest
from alphaapollo.common.execution.tools.workspace import (
    WorkspaceTool,
    non_empty_string_problem,
    optional_integer_problem,
)


@dataclass(frozen=True, slots=True)
class ReadTool(WorkspaceTool):
    tool_id: str = "read"

    def validate_request(self, request: ToolRequest) -> str | None:
        return (
            non_empty_string_problem(request.arguments.get("path"), "path")
            or optional_integer_problem(request.arguments, "offset")
            or optional_integer_problem(request.arguments, "limit")
        )


__all__ = ["ReadTool"]
