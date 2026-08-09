from __future__ import annotations

from alphaapollo.common.environment import ToolBridgeResult
from alphaapollo.common.execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.common.generation import (
    GenerationCandidate,
    GenerationResponse,
    ToolCallRequest,
)
from alphaapollo.reasoning.runtimes import AgentResult, TokenUsage
from alphaapollo.schema.models import ToolCallRecord
from scripts.run_m4_tool_acceptance import (
    CASES,
    PUBLIC_TOOL_IDS,
    _generation_response_payload,
    _redacted_argv,
    classify_attempt,
    parse_seeds,
)


def _agent_result(final_text: str) -> AgentResult:
    return AgentResult(
        final_text=final_text,
        turns=(),
        termination_reason="final",
        usage=TokenUsage(),
    )


def _executed(tool_id: str, *, exit_code: int = 0) -> ToolBridgeResult:
    request = ToolRequest(
        call_id=f"call-{tool_id}",
        tool_id=tool_id,
        arguments={},
        source="openai_tool_call",
    )
    response = ToolResponse(
        call_id=request.call_id,
        tool_id=tool_id,
        exit_code=exit_code,
    )
    record = ToolCallRecord(tool_id=tool_id, exit_code=exit_code)
    return ToolBridgeResult(request=request, response=response, record=record)


def test_acceptance_matrix_covers_each_public_tool_once() -> None:
    assert len(CASES) == len(PUBLIC_TOOL_IDS)
    assert {case.target for case in CASES} == set(PUBLIC_TOOL_IDS)
    assert all(case.target in case.tools for case in CASES)
    assert all(set(case.tools) <= set(PUBLIC_TOOL_IDS) for case in CASES)


def test_parse_seeds_supports_ranges_lists_and_stable_deduplication() -> None:
    assert parse_seeds("0-3,2,7") == (0, 1, 2, 3, 7)


def test_classification_distinguishes_required_m4_buckets() -> None:
    case = CASES[0]
    assert classify_attempt(case, _agent_result(""), [], cleanup_clean=True) == "no_call"

    parse_error = ToolBridgeResult(
        error=ToolError(stage="parse", code="invalid_arguments_json", message="bad JSON")
    )
    assert (
        classify_attempt(case, _agent_result(""), [parse_error], cleanup_clean=True)
        == "parse_failure"
    )

    assert (
        classify_attempt(
            case,
            _agent_result(case.expected_final),
            [_executed(case.target, exit_code=1)],
            cleanup_clean=True,
        )
        == "execution_failure"
    )
    assert (
        classify_attempt(
            case,
            _agent_result("forgot the result"),
            [_executed(case.target)],
            cleanup_clean=True,
        )
        == "result_not_consumed"
    )
    assert (
        classify_attempt(
            case,
            _agent_result(case.expected_final),
            [_executed(case.target)],
            cleanup_clean=True,
        )
        == "success"
    )
    assert (
        classify_attempt(
            case,
            _agent_result(case.expected_final),
            [_executed(case.target)],
            cleanup_clean=False,
        )
        == "cleanup_failure"
    )


def test_generation_evidence_preserves_provider_argument_json_verbatim() -> None:
    arguments = '{ "command" : "printf 42" }'
    response = GenerationResponse(
        candidates=(
            GenerationCandidate(
                content="",
                finish_reason="tool_calls",
                tool_calls=(
                    ToolCallRequest(
                        id="provider-call-id",
                        name="bash",
                        arguments=arguments,
                    ),
                ),
            ),
        ),
        backend_metadata={"response_id": "response-id"},
    )

    payload = _generation_response_payload(response)

    tool_call = payload["candidates"][0]["tool_calls"][0]
    assert tool_call["id"] == "provider-call-id"
    assert tool_call["function"]["arguments"] == arguments
    assert payload["backend_metadata"]["response_id"] == "response-id"


def test_recorded_command_redacts_api_key_forms() -> None:
    assert _redacted_argv(["runner", "--api-key", "secret", "--model", "qwen"]) == [
        "runner",
        "--api-key",
        "<redacted>",
        "--model",
        "qwen",
    ]
    assert _redacted_argv(["runner", "--api-key=secret"]) == [
        "runner",
        "--api-key=<redacted>",
    ]
