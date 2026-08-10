"""V2-compatible model observation formatting for canonical tool results."""

from __future__ import annotations

import json
from typing import Any, Literal

from alphaapollo.common.execution.protocols import ToolError, ToolRequest, ToolResponse
from alphaapollo.common.execution.tools.specs import INTERNAL_PYTHON_TOOL_ID

FeedbackMode = Literal["differentiated", "generic", "missing"]
FEEDBACK_MODES = frozenset({"differentiated", "generic", "missing"})


def _validate_feedback_mode(feedback_mode: str) -> FeedbackMode:
    if feedback_mode not in FEEDBACK_MODES:
        raise ValueError(
            f"unknown feedback_mode {feedback_mode!r}; expected one of {sorted(FEEDBACK_MODES)}"
        )
    return feedback_mode  # type: ignore[return-value]


def _mode_for_tool(feedback_mode: FeedbackMode, tool_id: str | None) -> FeedbackMode:
    """Apply the #170 ablation only to the internal Python tool.

    A workflow may grant Python alongside public tools such as Bash or read. Those
    tools keep their production differentiated failures in every ablation arm;
    otherwise a Bash failure could be mislabeled as ``Python execution failed``.
    """
    if tool_id == INTERNAL_PYTHON_TOOL_ID:
        return feedback_mode
    return "differentiated"


def execution_failure(exit_code: int) -> tuple[str, str] | None:
    """Classify an attempted process result for the model-facing protocol."""
    if exit_code == 0:
        return None
    if exit_code == 124:
        return "timeout", "execution_timeout"
    if exit_code == 130:
        return "execute", "execution_cancelled"
    return "execute", "nonzero_exit"


def tool_response_payload(
    result: ToolResponse | ToolError,
    *,
    request: ToolRequest | None = None,
    feedback_mode: FeedbackMode = "differentiated",
) -> dict[str, Any]:
    """Return the governed JSON payload placed inside ``<tool_response>``.

    ``differentiated`` is the production contract. For Python failures only, the
    ``generic`` and ``missing`` modes intentionally redact details for the #170
    ablation, where the tool and retry budget must remain identical across arms.
    Failures from every other tool always retain the differentiated contract.
    """
    feedback_mode = _validate_feedback_mode(feedback_mode)
    if isinstance(result, ToolResponse):
        feedback_mode = _mode_for_tool(feedback_mode, result.tool_id)
        payload: dict[str, Any] = {
            "ok": result.exit_code == 0,
            "call_id": result.call_id,
            "tool_id": result.tool_id,
            "artifacts": [ref.model_dump(mode="json") for ref in result.artifacts],
        }
        failure = execution_failure(result.exit_code)
        if failure is None or feedback_mode == "differentiated":
            payload.update(
                {
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "exit_code": result.exit_code,
                }
            )
        if failure is not None:
            stage, code = failure
            if feedback_mode == "differentiated":
                payload.update(
                    {
                        "status": "timeout" if stage == "timeout" else "failed",
                        "error": {
                            "stage": stage,
                            "code": code,
                            "attempted": True,
                        },
                    }
                )
            elif feedback_mode == "generic":
                payload.update(
                    {
                        "status": "failed",
                        "error": {
                            "stage": "execute",
                            "code": "generic_failure",
                            "message": "Python execution failed",
                            "attempted": True,
                        },
                    }
                )
            else:
                # Keep the envelope and identity so the model can continue the
                # episode, while withholding any actionable failure signal.
                payload["attempted"] = True
        return payload
    if not isinstance(result, ToolError):
        raise TypeError("result must be ToolResponse or ToolError")

    call_id = result.call_id or (request.call_id if request is not None else None)
    tool_id = result.tool_id or (request.tool_id if request is not None else None)
    feedback_mode = _mode_for_tool(feedback_mode, tool_id)
    if feedback_mode == "missing":
        return {"ok": False, "call_id": call_id, "tool_id": tool_id}
    if feedback_mode == "generic":
        return {
            "ok": False,
            "call_id": call_id,
            "tool_id": tool_id,
            "status": "failed",
            "error": {
                "stage": "execute",
                "code": "generic_failure",
                "message": "Python execution failed",
                "attempted": False,
            },
        }
    return {
        "ok": False,
        "call_id": call_id,
        "tool_id": tool_id,
        "status": "rejected",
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
    feedback_mode: FeedbackMode = "differentiated",
) -> str:
    """Format a canonical response or pre-execution error for the next model turn."""
    return format_tool_response_payload(
        tool_response_payload(result, request=request, feedback_mode=feedback_mode)
    )


__all__ = [
    "format_tool_response",
    "format_tool_response_payload",
    "FeedbackMode",
    "FEEDBACK_MODES",
    "execution_failure",
    "tool_response_payload",
]
