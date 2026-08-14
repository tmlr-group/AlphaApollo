from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from alphaapollo.reasoning.runtime import AgentResult, AgentTask
from scripts.run_m4_tool_acceptance import (
    CASES,
    PUBLIC_TOOL_IDS,
    _generation_response_payload,
    _redacted_argv,
    _run_agent,
    classify_attempt,
    parse_seeds,
)


def _agent_result(final_text: str) -> AgentResult:
    return AgentResult(
        task_id="acceptance-task",
        final_text=final_text,
        turns=(),
        termination_reason="final",
    )


def _bridge_result(
    tool_id: str | None = None,
    *,
    exit_code: int | None = None,
    error: object | None = None,
) -> SimpleNamespace:
    request = None if tool_id is None else SimpleNamespace(tool_id=tool_id)
    response = (
        None
        if tool_id is None or exit_code is None
        else SimpleNamespace(tool_id=tool_id, exit_code=exit_code)
    )
    return SimpleNamespace(request=request, response=response, error=error)


@dataclass(frozen=True)
class _ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class _Response:
    request_id: str
    content: str
    group_id: str = ""
    sample_id: int = 0
    finish_reason: str | None = None
    tool_calls: tuple[_ToolCall, ...] = ()
    usage: dict[str, int] = field(default_factory=dict)
    backend_metadata: dict[str, Any] = field(default_factory=dict)


class _EchoRuntime:
    def __init__(self) -> None:
        self.tasks: list[AgentTask] = []

    def run_batch(self, tasks: tuple[AgentTask, ...] | list[AgentTask]) -> list[AgentResult]:
        self.tasks.extend(tasks)
        return [
            AgentResult(
                task_id=task.task_id,
                final_text=task.prompt,
                termination_reason="final",
            )
            for task in tasks
        ]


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

    parse_error = _bridge_result(error=SimpleNamespace(stage="parse"))
    assert (
        classify_attempt(case, _agent_result(""), [parse_error], cleanup_clean=True)
        == "parse_failure"
    )

    assert (
        classify_attempt(
            case,
            _agent_result(case.expected_final),
            [_bridge_result(case.target, exit_code=1)],
            cleanup_clean=True,
        )
        == "execution_failure"
    )
    assert (
        classify_attempt(
            case,
            _agent_result("forgot the result"),
            [_bridge_result(case.target, exit_code=0)],
            cleanup_clean=True,
        )
        == "result_not_consumed"
    )
    assert (
        classify_attempt(
            case,
            _agent_result(case.expected_final),
            [_bridge_result(case.target, exit_code=0)],
            cleanup_clean=True,
        )
        == "success"
    )
    assert (
        classify_attempt(
            case,
            _agent_result(case.expected_final),
            [_bridge_result(case.target, exit_code=0)],
            cleanup_clean=False,
        )
        == "cleanup_failure"
    )


def test_generation_evidence_preserves_provider_argument_json_verbatim() -> None:
    arguments = '{ "command" : "printf 42" }'
    response = _Response(
        request_id="request-id",
        content="",
        finish_reason="tool_calls",
        tool_calls=(
            _ToolCall(
                id="provider-call-id",
                name="bash",
                arguments=arguments,
            ),
        ),
        backend_metadata={"response_id": "response-id"},
    )

    payload = _generation_response_payload(response)

    tool_call = payload["candidates"][0]["tool_calls"][0]
    assert tool_call["id"] == "provider-call-id"
    assert tool_call["function"]["arguments"] == arguments
    assert payload["request_id"] == "request-id"
    assert payload["backend_metadata"]["response_id"] == "response-id"


def test_single_agent_acceptance_uses_top_level_workflow_contract() -> None:
    runtime = _EchoRuntime()

    result = _run_agent(
        runtime,  # type: ignore[arg-type]
        input_id="m4-bash-seed-0",
        actor="solver",
        system="use the granted tool",
        prompt="compute it",
        model="model-id",
        tool_ids=("bash",),
    )

    assert result.final_text == "compute it"
    assert len(runtime.tasks) == 1
    task = runtime.tasks[0]
    assert task.model == "model-id"
    assert task.tools == ("bash",)
    assert task.metadata["session_id"] == "m4-bash-seed-0"
    assert task.metadata["actor"] == "solver"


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
