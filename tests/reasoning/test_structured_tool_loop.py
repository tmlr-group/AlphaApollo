"""The agent loop must carry a structured tool call end to end.

#143 M3-Z: a real model answers with an OpenAI-compatible ``tool_call``. It has
to reach the Environment as the provider's own message, come back as a ``tool``
message keyed by the same call id, and let the model continue to a final answer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.common.execution.tools import export_openai_tools
from alphaapollo.common.execution.tools.base import ExecutionContext
from alphaapollo.common.generation import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
    ToolCallRequest,
)
from alphaapollo.reasoning.runtimes import AgentTask, AlphaApolloAgentRuntime, PythonToolEnvironment
from alphaapollo.reasoning.runtimes.agent_runtime import (
    ENV_META_TOOL_ERROR,
    ENV_META_TOOL_REQUEST,
    ENV_META_TOOL_RESPONSE,
)
from alphaapollo.reasoning.workflows.fakes import FakeToolExecutor


class ScriptedToolCallBackend:
    """Return canned turns, each either plain text or a structured tool call."""

    def __init__(self, turns: Sequence[str | GenerationCandidate]) -> None:
        self._turns = list(turns)
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        turn = self._turns[min(len(self.requests) - 1, len(self._turns) - 1)]
        candidate = (
            GenerationCandidate(content=turn, finish_reason="stop")
            if isinstance(turn, str)
            else turn
        )
        return GenerationResponse(
            candidates=(candidate,),
            usage={"prompt_tokens": 5, "completion_tokens": 3},
        )


class RecordingEnv:
    """Capture the exact action the runtime hands to ``step``."""

    def __init__(self, outcomes: Sequence[dict[str, Any]]) -> None:
        self.actions: list[Any] = []
        self._outcomes = list(outcomes)
        self.closed = False

    def init(self, *args: Any, **kwargs: Any) -> tuple[Any, dict]:
        return None, {}

    def step(self, action: Any) -> dict[str, Any]:
        self.actions.append(action)
        return self._outcomes[min(len(self.actions) - 1, len(self._outcomes) - 1)]

    def close(self) -> None:
        self.closed = True


def _call(
    *,
    call_id: str = "call_abc",
    name: str = "bash",
    arguments: str = '{"command": "echo 42"}',
) -> GenerationCandidate:
    return GenerationCandidate(
        content="",
        finish_reason="tool_calls",
        tool_calls=(ToolCallRequest(id=call_id, name=name, arguments=arguments),),
    )


def _tool_step(call_id: str = "call_abc", observation: str = "<tool_response>42</tool_response>"):
    return {
        "observations": observation,
        "done": False,
        "metadata": {
            ENV_META_TOOL_REQUEST: {
                "call_id": call_id,
                "tool_id": "bash",
                "arguments": {"command": "echo 42"},
            },
            ENV_META_TOOL_RESPONSE: {"stdout": "42\n", "exit_code": 0},
        },
    }


def _final_step(text: str = "done"):
    return {"observations": text, "done": True, "metadata": {}}


def _task() -> AgentTask:
    return AgentTask(system="be brief", prompt="what is 6*7?")


def _runtime(backend: object, env: RecordingEnv, **kwargs: Any) -> AlphaApolloAgentRuntime:
    return AlphaApolloAgentRuntime(
        backend,  # type: ignore[arg-type]
        model="qwen3.5-27b",
        env_factory=lambda round_index=0: env,  # type: ignore[arg-type,return-value]
        max_turns=kwargs.pop("max_turns", 4),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# schema attachment
# ---------------------------------------------------------------------------


def test_schemas_are_sent_only_when_the_role_was_granted_tools() -> None:
    granted = ScriptedToolCallBackend(["\\boxed{42}"])
    ungranted = ScriptedToolCallBackend(["\\boxed{42}"])
    schemas = export_openai_tools()

    _runtime(granted, RecordingEnv([_final_step()]), tools=schemas).run(_task())
    _runtime(ungranted, RecordingEnv([_final_step()])).run(_task())

    assert [tool["function"]["name"] for tool in granted.requests[0].tools] == [
        tool["function"]["name"] for tool in schemas
    ]
    assert ungranted.requests[0].tools == ()


def test_the_granted_schema_list_is_resent_on_every_turn() -> None:
    backend = ScriptedToolCallBackend([_call(), "\\boxed{42}"])
    env = RecordingEnv([_tool_step(), _final_step()])

    _runtime(backend, env, tools=export_openai_tools()).run(_task())

    assert len(backend.requests) == 2
    assert all(request.tools for request in backend.requests)


# ---------------------------------------------------------------------------
# handing the call to the Environment
# ---------------------------------------------------------------------------


def test_a_structured_call_reaches_the_env_as_the_providers_own_message() -> None:
    backend = ScriptedToolCallBackend([_call(), "\\boxed{42}"])
    env = RecordingEnv([_tool_step(), _final_step()])

    _runtime(backend, env, tools=export_openai_tools()).run(_task())

    action = env.actions[0]
    assert isinstance(action, Mapping)
    assert action["role"] == "assistant"
    assert action["tool_calls"] == [
        {
            "id": "call_abc",
            "type": "function",
            "function": {"name": "bash", "arguments": '{"command": "echo 42"}'},
        }
    ]


def test_plain_text_still_reaches_the_env_as_text() -> None:
    """The v2 <python_code> path must be byte-identical to before."""
    backend = ScriptedToolCallBackend(["<python_code>print(6*7)</python_code>", "\\boxed{42}"])
    env = RecordingEnv([_tool_step(), _final_step()])

    _runtime(backend, env).run(_task())

    assert env.actions[0] == "<python_code>print(6*7)</python_code>"


# ---------------------------------------------------------------------------
# feeding the result back
# ---------------------------------------------------------------------------


def test_the_result_returns_as_a_tool_message_keyed_by_the_same_call_id() -> None:
    backend = ScriptedToolCallBackend([_call(), "\\boxed{42}"])
    env = RecordingEnv([_tool_step(), _final_step()])

    _runtime(backend, env, tools=export_openai_tools()).run(_task())

    second_turn = backend.requests[1].messages
    assistant, tool_message = second_turn[-2], second_turn[-1]
    assert assistant["role"] == "assistant"
    assert assistant["tool_calls"][0]["id"] == "call_abc"
    assert tool_message == {
        "role": "tool",
        "tool_call_id": "call_abc",
        "content": "<tool_response>42</tool_response>",
    }


def test_a_refused_call_is_fed_back_without_an_unanswered_tool_call() -> None:
    """A declared call with no matching tool message is an invalid transcript."""
    backend = ScriptedToolCallBackend([_call(arguments="{not json"), "\\boxed{42}"])
    env = RecordingEnv(
        [
            {
                "observations": "<tool_response>parse error</tool_response>",
                "done": False,
                "metadata": {ENV_META_TOOL_ERROR: "invalid_arguments_json"},
            },
            _final_step(),
        ]
    )

    result = _runtime(backend, env, tools=export_openai_tools()).run(_task())

    second_turn = backend.requests[1].messages
    assistant, feedback = second_turn[-2], second_turn[-1]
    assert "tool_calls" not in assistant
    assert feedback["role"] == "user"
    assert feedback["content"] == "<tool_response>parse error</tool_response>"
    # The loop keeps going and still reaches a final answer.
    assert result.termination_reason == "final"
    assert result.final_text == "\\boxed{42}"


def test_a_call_id_mismatch_falls_back_instead_of_misattributing_the_result() -> None:
    backend = ScriptedToolCallBackend([_call(call_id="call_model"), "\\boxed{42}"])
    env = RecordingEnv([_tool_step(call_id="call_other"), _final_step()])

    _runtime(backend, env, tools=export_openai_tools()).run(_task())

    second_turn = backend.requests[1].messages
    assert "tool_calls" not in second_turn[-2]
    assert second_turn[-1]["role"] == "user"


def test_the_recorded_turn_keeps_the_canonical_tool_exchange() -> None:
    backend = ScriptedToolCallBackend([_call(), "\\boxed{42}"])
    env = RecordingEnv([_tool_step(), _final_step()])

    result = _runtime(backend, env, tools=export_openai_tools()).run(_task())

    assert result.tool_calls == 1
    assert result.tool_failures == 0
    exchange = result.turns[0].tool
    assert exchange is not None
    assert exchange.ok is True
    assert exchange.request["call_id"] == "call_abc"
    assert env.closed is True


def test_a_tool_turn_does_not_end_the_run_and_the_final_answer_wins() -> None:
    backend = ScriptedToolCallBackend([_call(), "the answer is \\boxed{42}"])
    env = RecordingEnv([_tool_step(), _final_step()])

    result = _runtime(backend, env, tools=export_openai_tools()).run(_task())

    assert len(result.turns) == 2
    assert result.termination_reason == "final"
    assert result.final_text == "the answer is \\boxed{42}"


# ---------------------------------------------------------------------------
# v2 regression through the reference Environment
# ---------------------------------------------------------------------------


def test_python_code_still_round_trips_through_the_reference_environment() -> None:
    backend = ScriptedToolCallBackend(["<python_code>print(6*7)</python_code>", "so \\boxed{42}"])

    def env_factory(round_index: int = 0) -> PythonToolEnvironment:
        return PythonToolEnvironment(
            FakeToolExecutor(),
            ExecutionContext(session_id="m3z-regression", actor="solver"),
            max_tool_calls=2,
        )

    runtime = AlphaApolloAgentRuntime(
        backend,  # type: ignore[arg-type]
        model="local",
        env_factory=env_factory,
        max_turns=4,
    )
    result = runtime.run(_task())

    assert result.tool_calls == 1
    assert result.termination_reason == "final"
    assert "\\boxed{42}" in result.final_text
    # No schema was granted, so the tag path was the only tool surface offered.
    assert all(request.tools == () for request in backend.requests)
