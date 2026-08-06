"""Model-agnostic single-call ingress for coding tools and v2 Python tokens."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.common.execution.protocols import ToolError, ToolRequest
from alphaapollo.common.execution.tools.specs import INTERNAL_PYTHON_TOOL_ID
from alphaapollo.schema.json_value import require_json_value

_PYTHON_CODE_BLOCK_RE = re.compile(
    r"<python_code\s*>(?P<code>.*?)</python_code\s*>",
    re.IGNORECASE | re.DOTALL,
)
_PYTHON_CODE_OPEN_RE = re.compile(r"<python_code\s*>", re.IGNORECASE)
_PYTHON_CODE_CLOSE_RE = re.compile(r"</python_code\s*>", re.IGNORECASE)

ToolNormalizationResult = ToolRequest | ToolError | None


def normalize(payload: Any) -> ToolNormalizationResult:
    """Normalize exactly one tool request, or bypass ordinary non-tool output.

    Supported structured shapes are an OpenAI-compatible response, message,
    ``tool_calls`` envelope, or one direct function call. SDK response objects
    are accepted through a provider-neutral ``model_dump()`` boundary, so
    provider packages are deliberately not imported.
    """
    if isinstance(payload, str):
        return _normalize_python_code(payload)
    raw = _as_mapping(payload)
    if raw is None:
        return _parse_error(
            "unsupported_payload",
            "tool input must be text, a mapping, or expose model_dump() returning a mapping",
        )

    message_or_error = _extract_message(raw)
    if isinstance(message_or_error, ToolError):
        return message_or_error
    message = message_or_error

    calls_or_error = _extract_tool_calls(message)
    if isinstance(calls_or_error, ToolError):
        return calls_or_error
    calls = calls_or_error

    content = message.get("content")
    content_result: ToolNormalizationResult = None
    if isinstance(content, str):
        content_result = _normalize_python_code(content)

    if calls and content_result is not None:
        return _parse_error(
            "multiple_tool_calls",
            "structured tool_calls and <python_code> cannot appear in the same response",
        )
    if not calls:
        return content_result
    if len(calls) != 1:
        return _parse_error(
            "multiple_tool_calls",
            "single-turn execution accepts exactly one tool call",
        )
    return _normalize_function_call(calls[0])


def _extract_message(payload: Mapping[str, Any]) -> Mapping[str, Any] | ToolError:
    choices = payload.get("choices")
    if choices is not None:
        if isinstance(choices, (str, bytes)) or not isinstance(choices, Sequence):
            return _parse_error("invalid_choices", "choices must be a sequence")
        if len(choices) != 1:
            return _parse_error(
                "multiple_choices",
                "single-turn execution accepts exactly one model choice",
            )
        choice = choices[0]
        if not isinstance(choice, Mapping) or not isinstance(choice.get("message"), Mapping):
            return _parse_error("invalid_message", "choice.message must be a mapping")
        return choice["message"]

    message = payload.get("message")
    if message is not None:
        if not isinstance(message, Mapping):
            return _parse_error("invalid_message", "message must be a mapping")
        return message
    return payload


def _extract_tool_calls(message: Mapping[str, Any]) -> list[Mapping[str, Any]] | ToolError:
    if "function" in message:
        return [message]
    calls = message.get("tool_calls")
    if calls is None:
        return []
    if isinstance(calls, (str, bytes)) or not isinstance(calls, Sequence):
        return _parse_error("invalid_tool_calls", "tool_calls must be a sequence")
    normalized: list[Mapping[str, Any]] = []
    for call in calls:
        if not isinstance(call, Mapping):
            return _parse_error("invalid_tool_call", "each tool call must be a mapping")
        normalized.append(call)
    return normalized


def _normalize_function_call(call: Mapping[str, Any]) -> ToolRequest | ToolError:
    call_id = call.get("id")
    if not isinstance(call_id, str) or not call_id.strip():
        return _parse_error("missing_call_id", "provider tool call id must be non-empty")
    call_type = call.get("type", "function")
    if call_type != "function":
        return _parse_error(
            "unsupported_tool_call_type",
            "only function tool calls are supported",
            call_id=call_id,
        )

    function = call.get("function")
    if not isinstance(function, Mapping):
        return _parse_error(
            "invalid_function", "tool call function must be a mapping", call_id=call_id
        )
    tool_id = function.get("name")
    if not isinstance(tool_id, str) or not tool_id.strip():
        return _parse_error("missing_tool_id", "function name must be non-empty", call_id=call_id)

    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError):
            return _parse_error(
                "invalid_arguments_json",
                "function arguments must be strict JSON",
                call_id=call_id,
                tool_id=tool_id,
            )
    if not isinstance(arguments, dict):
        return _parse_error(
            "invalid_arguments",
            "function arguments must decode to an object",
            call_id=call_id,
            tool_id=tool_id,
        )
    try:
        require_json_value(arguments, path="$.arguments")
    except ValueError as exc:
        return _parse_error(
            "invalid_arguments_json_value",
            str(exc),
            call_id=call_id,
            tool_id=tool_id,
        )
    return ToolRequest(
        call_id=call_id,
        tool_id=tool_id,
        arguments=arguments,
        source="openai_tool_call",
    )


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-standard JSON constant: {value}")


def _as_mapping(payload: Any) -> Mapping[str, Any] | None:
    if isinstance(payload, Mapping):
        return payload
    model_dump = getattr(payload, "model_dump", None)
    if not callable(model_dump):
        return None
    try:
        dumped = model_dump()
    except (TypeError, ValueError):
        return None
    return dumped if isinstance(dumped, Mapping) else None


def _normalize_python_code(text: str) -> ToolNormalizationResult:
    matches = list(_PYTHON_CODE_BLOCK_RE.finditer(text))
    open_count = len(_PYTHON_CODE_OPEN_RE.findall(text))
    close_count = len(_PYTHON_CODE_CLOSE_RE.findall(text))

    if not matches and open_count == 0 and close_count == 0:
        return None
    if open_count != close_count or len(matches) != open_count:
        return _parse_error(
            "malformed_python_code",
            "<python_code> must have exactly one matching closing tag",
        )
    if len(matches) != 1:
        return _parse_error(
            "multiple_tool_calls",
            "single-turn execution accepts exactly one <python_code> block",
        )

    code = matches[0].group("code").strip()
    if not code:
        return _parse_error("empty_python_code", "<python_code> must contain source code")
    raw_block = matches[0].group(0)
    digest = hashlib.sha256(raw_block.encode("utf-8")).hexdigest()[:16]
    return ToolRequest(
        call_id=f"python-code-{digest}",
        tool_id=INTERNAL_PYTHON_TOOL_ID,
        arguments={"code": code},
        source="python_code",
    )


def _parse_error(
    code: str,
    message: str,
    *,
    call_id: str | None = None,
    tool_id: str | None = None,
) -> ToolError:
    return ToolError(
        stage="parse",
        code=code,
        message=message,
        call_id=call_id,
        tool_id=tool_id,
    )


# Descriptive compatibility name for callers that prefer an explicit verb phrase.
normalize_tool_input = normalize


__all__ = ["ToolNormalizationResult", "normalize", "normalize_tool_input"]
