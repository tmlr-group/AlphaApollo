"""Gitignore-aware content-search adapter for the isolated workspace."""

from __future__ import annotations

from dataclasses import dataclass

from alphaapollo.common.execution.protocols import ToolRequest
from alphaapollo.common.execution.tools.workspace import (
    WorkspaceTool,
    non_empty_string_problem,
    optional_integer_problem,
)


@dataclass(frozen=True, slots=True)
class GrepTool(WorkspaceTool):
    tool_id: str = "grep"

    def validate_request(self, request: ToolRequest) -> str | None:
        arguments = request.arguments
        problem = non_empty_string_problem(arguments.get("pattern"), "pattern")
        if problem is not None:
            return problem
        if "path" in arguments:
            problem = non_empty_string_problem(arguments["path"], "path")
            if problem is not None:
                return problem
        if "glob" in arguments:
            problem = non_empty_string_problem(arguments["glob"], "glob")
            if problem is not None:
                return problem
        return optional_integer_problem(
            arguments, "context", minimum=0
        ) or optional_integer_problem(arguments, "limit")


__all__ = ["GrepTool"]
