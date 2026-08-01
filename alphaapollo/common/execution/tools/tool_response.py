"""V2-compatible model observation formatting for canonical tool results."""

from __future__ import annotations

import json
from typing import Any

from alphaapollo.common.execution.protocols import ToolError, ToolRequest, ToolResponse


def tool_response_payload(
    result: ToolResponse | ToolError,
    *,
    request: ToolRequest | None = None,
) -> dict[str, Any]:
    """Return the governed JSON payload placed inside ``<tool_response>``."""
    if isinstance(result, ToolResponse):
        return {
            "ok": result.exit_code == 0,
            "call_id": result.call_id,
            "tool_id": result.tool_id,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exit_code": result.exit_code,
            "artifacts": [ref.model_dump(mode="json") for ref in result.artifacts],
        }
    if not isinstance(result, ToolError):
        raise TypeError("result must be ToolResponse or ToolError")

    call_id = result.call_id or (request.call_id if request is not None else None)
    tool_id = result.tool_id or (request.tool_id if request is not None else None)
    return {
        "ok": False,
        "call_id": call_id,
        "tool_id": tool_id,
        "error": {
            "stage": result.stage,
            "code": result.code,
            "message": result.message,
            "attempted": False,
        },
    }


def format_tool_response_payload(payload: dict[str, Any]) -> str:
    """Encode one JSON payload with the v2 model–Environment response tags."""
    if not isinstance(payload, dict):
        raise TypeError("tool response payload must be a dict")
    encoded = json.dumps(payload, sort_keys=True)
    # Tool output is untrusted. Escaping tag delimiters prevents stdout/stderr
    # containing ``</tool_response>`` from terminating the observation early;
    # JSON decoders restore the original text.
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e")
    return f"<tool_response>\n{encoded}\n</tool_response>"


def format_tool_response(
    result: ToolResponse | ToolError,
    *,
    request: ToolRequest | None = None,
) -> str:
    """Format a canonical response or pre-execution error for the next model turn."""
    return format_tool_response_payload(tool_response_payload(result, request=request))


__all__ = [
    "format_tool_response",
    "format_tool_response_payload",
    "tool_response_payload",
]
