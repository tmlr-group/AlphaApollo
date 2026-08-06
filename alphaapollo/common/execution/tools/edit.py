"""Atomic exact-replacement edit adapter for the isolated workspace."""

from __future__ import annotations

from dataclasses import dataclass

from alphaapollo.common.execution.protocols import ToolRequest
from alphaapollo.common.execution.tools.workspace import WorkspaceTool, non_empty_string_problem


@dataclass(frozen=True, slots=True)
class EditTool(WorkspaceTool):
    tool_id: str = "edit"

    def validate_request(self, request: ToolRequest) -> str | None:
        problem = non_empty_string_problem(request.arguments.get("path"), "path")
        if problem is not None:
            return problem
        edits = request.arguments.get("edits")
        if not isinstance(edits, list) or not edits:
            return "edits must contain at least one replacement"
        for index, edit in enumerate(edits):
            if not isinstance(edit, dict):
                return f"edits[{index}] must be an object"
            if not isinstance(edit.get("oldText"), str) or not edit["oldText"]:
                return f"edits[{index}].oldText must be a non-empty string"
            if not isinstance(edit.get("newText"), str):
                return f"edits[{index}].newText must be a string"
        return None


__all__ = ["EditTool"]
