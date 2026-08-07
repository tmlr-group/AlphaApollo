"""Sorted directory-listing adapter for the isolated workspace."""

from __future__ import annotations

from dataclasses import dataclass

from alphaapollo.common.execution.protocols import ToolRequest
from alphaapollo.common.execution.tools.workspace import (
    WorkspaceTool,
    non_empty_string_problem,
    optional_integer_problem,
)


@dataclass(frozen=True, slots=True)
class LsTool(WorkspaceTool):
    tool_id: str = "ls"

    def validate_request(self, request: ToolRequest) -> str | None:
        arguments = request.arguments
        if "path" in arguments:
            problem = non_empty_string_problem(arguments["path"], "path")
            if problem is not None:
                return problem
        return optional_integer_problem(arguments, "limit")


__all__ = ["LsTool"]
