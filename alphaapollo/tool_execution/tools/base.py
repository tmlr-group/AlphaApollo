# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Apollo tool catalog using the canonical Core invocation contracts."""

from __future__ import annotations

from typing import Any

from alphacore.execution.tools.base import PI_SOURCE as PI_SOURCE
from alphacore.execution.tools.base import PI_SOURCE_COMMIT as PI_SOURCE_COMMIT
from alphacore.execution.tools.base import ExecutionContext as ExecutionContext
from alphacore.execution.tools.base import ToolError as ToolError
from alphacore.execution.tools.base import ToolExecutor as ToolExecutor
from alphacore.execution.tools.base import ToolRequest as ToolRequest
from alphacore.execution.tools.base import ToolResponse as ToolResponse
from alphacore.execution.tools.base import ToolSpec as ToolSpec
from alphacore.execution.tools.base import _freeze_json as _freeze_json
from alphacore.execution.tools.base import _thaw_json as _thaw_json

PUBLIC_TOOL_IDS = ("read", "bash", "edit", "write", "grep", "find", "ls")
INTERNAL_PYTHON_TOOL_ID = "python"
TOOL_RESULT_FEEDBACK_MODES = ("raw", "guided")


def _object_schema(
    properties: dict[str, dict[str, Any]],
    *,
    required: tuple[str, ...] = (),
) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = list(required)
    return schema


def _string(description: str) -> dict[str, Any]:
    return {"type": "string", "description": description}


def _number(description: str) -> dict[str, Any]:
    return {"type": "number", "description": description}


def _integer(description: str, *, minimum: int) -> dict[str, Any]:
    return {"type": "integer", "minimum": minimum, "description": description}


def _boolean(description: str) -> dict[str, Any]:
    return {"type": "boolean", "description": description}


_TOOL_SPECS = {
    "read": ToolSpec(
        tool_id="read",
        description=(
            "Read the contents of a text file. Output is truncated to 2000 lines or 50KB "
            "(whichever is hit first). Use offset/limit for large files and continue with "
            "offset when the full file is needed."
        ),
        parameters=_object_schema(
            {
                "path": _string("Path to the file to read (relative or absolute)"),
                "offset": _integer("Line number to start reading from (1-indexed)", minimum=1),
                "limit": _integer("Maximum number of lines to read", minimum=1),
            },
            required=("path",),
        ),
        adaptations=("Apollo v1 read is text-only; Pi image attachment behavior is deferred.",),
    ),
    "bash": ToolSpec(
        tool_id="bash",
        description=(
            "Execute a bash command in the current working directory. Returns stdout and "
            "stderr. Output is truncated to the last 2000 lines or 50KB (whichever is hit "
            "first). Optionally request a timeout in seconds; Apollo always enforces a "
            "wall-clock timeout, using the smaller of the requested timeout and the "
            "system-owned ExecutionContext timeout, or the 30-second Podman default when "
            "neither specifies a shorter timeout."
        ),
        parameters=_object_schema(
            {
                "command": _string("Bash command to execute"),
                "timeout": _number("Timeout in seconds (optional, no default timeout)"),
            },
            required=("command",),
        ),
    ),
    "edit": ToolSpec(
        tool_id="edit",
        description=(
            "Edit a single file using exact text replacement. Every edits[].oldText must "
            "match a unique, non-overlapping region of the original file."
        ),
        parameters=_object_schema(
            {
                "path": _string("Path to the file to edit (relative or absolute)"),
                "edits": {
                    "type": "array",
                    "description": (
                        "One or more targeted replacements. Each edit is matched against the "
                        "original file, not incrementally. Overlapping or nested edits are invalid."
                    ),
                    "minItems": 1,
                    "items": _object_schema(
                        {
                            "oldText": _string(
                                "Exact text for one targeted replacement. It must be unique in "
                                "the original file and must not overlap another edit."
                            ),
                            "newText": _string("Replacement text for this targeted edit."),
                        },
                        required=("oldText", "newText"),
                    ),
                },
            },
            required=("path", "edits"),
        ),
        adaptations=(
            "Apollo makes Pi's documented one-or-more edits requirement explicit with minItems=1.",
        ),
    ),
    "write": ToolSpec(
        tool_id="write",
        description=(
            "Write content to a file. Creates the file if it does not exist, overwrites it "
            "if it does, and automatically creates parent directories."
        ),
        parameters=_object_schema(
            {
                "path": _string("Path to the file to write (relative or absolute)"),
                "content": _string("Content to write to the file"),
            },
            required=("path", "content"),
        ),
    ),
    "grep": ToolSpec(
        tool_id="grep",
        description=(
            "Search file contents for a pattern. Returns matching lines with file paths and "
            "line numbers, respects .gitignore, and truncates output to 100 matches or 50KB."
        ),
        parameters=_object_schema(
            {
                "pattern": _string("Search pattern (regex or literal string)"),
                "path": _string("Directory or file to search (default: current directory)"),
                "glob": _string("Filter files by glob pattern, e.g. '*.ts' or '**/*.spec.ts'"),
                "ignoreCase": _boolean("Case-insensitive search (default: false)"),
                "literal": _boolean(
                    "Treat pattern as literal string instead of regex (default: false)"
                ),
                "context": _integer(
                    "Number of lines to show before and after each match (default: 0)",
                    minimum=0,
                ),
                "limit": _integer("Maximum number of matches to return (default: 100)", minimum=1),
            },
            required=("pattern",),
        ),
    ),
    "find": ToolSpec(
        tool_id="find",
        description=(
            "Search for files by glob pattern. Returns matching paths relative to the search "
            "directory, respects .gitignore, and truncates output to 1000 results or 50KB."
        ),
        parameters=_object_schema(
            {
                "pattern": _string(
                    "Glob pattern to match files, e.g. '*.ts', '**/*.json', or 'src/**/*.spec.ts'"
                ),
                "path": _string("Directory to search in (default: current directory)"),
                "limit": _integer("Maximum number of results (default: 1000)", minimum=1),
            },
            required=("pattern",),
        ),
    ),
    "ls": ToolSpec(
        tool_id="ls",
        description=(
            "List directory contents sorted alphabetically, with '/' suffixes for directories "
            "and dotfiles included. Output is truncated to 500 entries or 50KB."
        ),
        parameters=_object_schema(
            {
                "path": _string("Directory to list (default: current directory)"),
                "limit": _integer("Maximum number of entries to return (default: 500)", minimum=1),
            }
        ),
    ),
    INTERNAL_PYTHON_TOOL_ID: ToolSpec(
        tool_id=INTERNAL_PYTHON_TOOL_ID,
        description="Internal Apollo v2 <python_code> compatibility entry.",
        parameters=_object_schema(
            {"code": _string("Python source extracted from <python_code>")},
            required=("code",),
        ),
        model_visible=False,
        source="AlphaApollo v2 compatibility contract",
        adaptations=(
            "Not exported to the model; public Python execution is performed through bash.",
        ),
    ),
}


def get_tool_spec(tool_id: str) -> ToolSpec:
    """Return the canonical public or internal tool definition."""
    try:
        return _TOOL_SPECS[tool_id]
    except KeyError as exc:
        raise KeyError(f"unknown tool id: {tool_id}") from exc


def list_tool_specs(*, include_internal: bool = False) -> tuple[ToolSpec, ...]:
    """List canonical specs in stable model-prompt order."""
    specs = tuple(_TOOL_SPECS[tool_id] for tool_id in PUBLIC_TOOL_IDS)
    if include_internal:
        specs += (_TOOL_SPECS[INTERNAL_PYTHON_TOOL_ID],)
    return specs


def export_openai_tools() -> list[dict[str, Any]]:
    """Export exactly the seven public tools as OpenAI function schemas."""
    return [spec.to_openai_tool() for spec in list_tool_specs()]
