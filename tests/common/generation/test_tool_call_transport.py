"""Structured tool calls must survive the OpenAI-compatible transport intact.

#143 M3-Z: the model's call identity, tool name, and raw argument JSON are what
the tool ingress needs. Anything the transport drops or rewrites here cannot be
recovered downstream.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from alphaapollo.common.environment.default.projection import normalize
from alphaapollo.common.execution.tools import PUBLIC_TOOL_IDS, export_openai_tools
from alphaapollo.common.execution.tools.base import ToolError, ToolRequest
from alphaapollo.common.generation import (
    GenerationError,
    GenerationRequest,
    OpenAICompatibleBackend,
    SamplingOptions,
    ToolCallRequest,
)


class _Completions:
    def __init__(self, response: object) -> None:
        self.response = response
        self.kwargs: dict[str, object] = {}

    def create(self, **kwargs: object) -> object:
        self.kwargs = kwargs
        return self.response


class _Client:
    def __init__(self, completions: _Completions) -> None:
        self.chat = SimpleNamespace(completions=completions)


def _tool_call(
    *,
    call_id: str = "call_abc123",
    name: str = "bash",
    arguments: str = '{"command": "ls /workspace"}',
    call_type: str = "function",
) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        type=call_type,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _response(
    *,
    content: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
    finish_reason: str | None = "tool_calls",
) -> SimpleNamespace:
    message = SimpleNamespace(content=content, reasoning_content=None, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(
        id="response-1",
        model="qwen3.5-27b",
        choices=[choice],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
    )


def _backend(completions: _Completions) -> OpenAICompatibleBackend:
    return OpenAICompatibleBackend(
        base_url="http://127.0.0.1:18901/v1",
        client_factory=lambda **_: _Client(completions),
    )


def _request(**overrides: object) -> GenerationRequest:
    defaults: dict[str, object] = {
        "model": "qwen3.5-27b",
        "messages": [{"role": "user", "content": "list the workspace"}],
        "sampling": SamplingOptions(temperature=0.7, max_tokens=4096),
    }
    defaults.update(overrides)
    return GenerationRequest(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# sending schemas
# ---------------------------------------------------------------------------


def test_tool_schemas_reach_the_provider_when_the_role_may_use_tools() -> None:
    completions = _Completions(_response(content="hi", finish_reason="stop"))
    schemas = export_openai_tools()

    _backend(completions).generate(_request(tools=schemas))

    assert [tool["function"]["name"] for tool in completions.kwargs["tools"]] == list(
        PUBLIC_TOOL_IDS
    )
    assert "tool_choice" not in completions.kwargs


def test_no_tool_key_is_sent_when_the_role_has_no_tools() -> None:
    completions = _Completions(_response(content="hi", finish_reason="stop"))

    _backend(completions).generate(_request())

    # Absent must stay absent: an empty list is a different request to some
    # providers than offering no tool surface at all.
    assert "tools" not in completions.kwargs


def test_tool_choice_rides_along_only_with_tools() -> None:
    completions = _Completions(_response(content="hi", finish_reason="stop"))

    _backend(completions).generate(_request(tools=export_openai_tools(), tool_choice="auto"))

    assert completions.kwargs["tool_choice"] == "auto"

    with pytest.raises(ValueError, match="tool_choice requires"):
        _request(tool_choice="auto")


def test_provider_options_cannot_smuggle_a_conflicting_tool_surface() -> None:
    completions = _Completions(_response(content="hi", finish_reason="stop"))

    with pytest.raises(GenerationError, match="cannot override standard keys"):
        _backend(completions).generate(_request(provider_options={"tools": []}))


# ---------------------------------------------------------------------------
# receiving structured calls
# ---------------------------------------------------------------------------


def test_a_tool_only_response_is_no_longer_an_error() -> None:
    """A structured call carries no prose; that used to raise GenerationError."""
    completions = _Completions(_response(tool_calls=[_tool_call()]))

    response = _backend(completions).generate(_request(tools=export_openai_tools()))

    assert response.first.content == ""
    assert response.first.has_tool_calls is True
    assert response.first.finish_reason == "tool_calls"


def test_call_id_name_and_raw_arguments_survive_unchanged() -> None:
    arguments = '{"command": "grep -n \\"value\\" /workspace/a.py", "timeout": 5}'
    completions = _Completions(
        _response(tool_calls=[_tool_call(call_id="call_9f", arguments=arguments)])
    )

    call = _backend(completions).generate(_request(tools=export_openai_tools())).first.tool_calls[0]

    assert call == ToolCallRequest(id="call_9f", name="bash", arguments=arguments, type="function")
    # The raw string is kept, not a re-encoding of a decoded object.
    assert call.arguments is arguments


def test_prose_alongside_a_tool_call_is_retained() -> None:
    completions = _Completions(_response(content="Let me look.", tool_calls=[_tool_call()]))

    candidate = _backend(completions).generate(_request(tools=export_openai_tools())).first

    assert candidate.content == "Let me look."
    assert candidate.tool_calls[0].name == "bash"


def test_several_calls_are_all_retained_for_the_ingress_to_judge() -> None:
    completions = _Completions(
        _response(tool_calls=[_tool_call(call_id="call_1"), _tool_call(call_id="call_2")])
    )

    candidate = _backend(completions).generate(_request(tools=export_openai_tools())).first

    # Transport does not enforce the one-call-at-a-time rule; the ingress does,
    # and it must see what the model actually asked for to type the failure.
    assert [call.id for call in candidate.tool_calls] == ["call_1", "call_2"]


def test_a_silent_choice_is_still_an_error() -> None:
    completions = _Completions(_response(content=None, tool_calls=None))

    with pytest.raises(GenerationError, match="no text content"):
        _backend(completions).generate(_request())


def _raw_call(call_id: Any, name: Any, arguments: Any) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (_raw_call(None, "bash", "{}"), "without an id or name"),
        (_raw_call("c1", None, "{}"), "without an id or name"),
        (_raw_call("c1", "bash", {"a": 1}), "non-string tool call arguments"),
    ],
)
def test_a_malformed_tool_call_fails_loudly(call: SimpleNamespace, match: str) -> None:
    completions = _Completions(_response(tool_calls=[call]))

    with pytest.raises(GenerationError, match=match):
        _backend(completions).generate(_request(tools=export_openai_tools()))


def test_a_non_sequence_tool_calls_field_fails_loudly() -> None:
    completions = _Completions(_response(tool_calls="bash"))  # type: ignore[arg-type]

    with pytest.raises(GenerationError, match="malformed tool_calls"):
        _backend(completions).generate(_request(tools=export_openai_tools()))


# ---------------------------------------------------------------------------
# the seam to the tool ingress
# ---------------------------------------------------------------------------


def test_a_retained_call_normalizes_into_the_same_tool_request() -> None:
    """The transport record renders back into exactly what the ingress accepts."""
    completions = _Completions(_response(content="checking", tool_calls=[_tool_call()]))
    candidate = _backend(completions).generate(_request(tools=export_openai_tools())).first

    message = {
        "role": "assistant",
        "content": candidate.content,
        "tool_calls": [call.to_openai_tool_call() for call in candidate.tool_calls],
    }
    normalized = normalize(message)

    assert isinstance(normalized, ToolRequest)
    assert normalized.call_id == "call_abc123"
    assert normalized.tool_id == "bash"
    assert normalized.arguments == {"command": "ls /workspace"}
    assert normalized.source == "openai_tool_call"


def test_a_bad_argument_payload_becomes_a_typed_parse_error_not_a_crash() -> None:
    completions = _Completions(_response(tool_calls=[_tool_call(arguments="{not json")]))
    candidate = _backend(completions).generate(_request(tools=export_openai_tools())).first

    normalized = normalize(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [call.to_openai_tool_call() for call in candidate.tool_calls],
        }
    )

    assert isinstance(normalized, ToolError)
    assert normalized.stage == "parse"
    assert normalized.code == "invalid_arguments_json"
    assert normalized.call_id == "call_abc123"


def test_several_calls_become_the_existing_typed_multiple_call_error() -> None:
    completions = _Completions(
        _response(tool_calls=[_tool_call(call_id="call_1"), _tool_call(call_id="call_2")])
    )
    candidate = _backend(completions).generate(_request(tools=export_openai_tools())).first

    normalized = normalize(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [call.to_openai_tool_call() for call in candidate.tool_calls],
        }
    )

    assert isinstance(normalized, ToolError)
    assert normalized.code == "multiple_tool_calls"


def test_every_exported_schema_round_trips_through_json() -> None:
    """A schema that cannot be serialized cannot be sent to a real endpoint."""
    for tool in export_openai_tools():
        assert json.loads(json.dumps(tool)) == tool
