# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""AlphaApolloAgentRuntime: the model<->Environment agent loop."""

from __future__ import annotations

import pytest

from alphaapollo.common.environment import (
    DefaultEnvironment,
    EnvironmentRuntimeError,
    EnvironmentState,
    FakeToolBridge,
    RuntimeEnvironmentAdapter,
    ToolBridgeResult,
)
from alphaapollo.common.execution.tools.base import ExecutionContext, ToolError, ToolResponse
from alphaapollo.reasoning.runtimes import (
    AgentResult,
    AgentTask,
    AgentTurn,
    AlphaApolloAgentRuntime,
    PythonToolEnvironment,
    TextEnvironment,
    TokenUsage,
    ToolExchange,
)
from alphaapollo.reasoning.workflows.fakes import FakeToolExecutor, ScriptedBackend


def _task() -> AgentTask:
    return AgentTask(system="be brief", prompt="what is 2+2?")


def test_no_tool_env_is_single_turn() -> None:
    runtime = AlphaApolloAgentRuntime(
        ScriptedBackend("the answer is \\boxed{4}"),
        model="local",
        env_factory=lambda round_index=0: TextEnvironment(),
        max_turns=6,
    )
    result = runtime.run(_task())
    assert result.termination_reason == "final"
    assert len(result.turns) == 1
    assert result.tool_calls == 0
    assert "\\boxed{4}" in result.final_text
    assert result.usage.total_tokens > 0


def test_runtime_uses_nonempty_environment_initial_observation() -> None:
    seen: dict[str, str] = {}

    class BenchmarkEnv(TextEnvironment):
        def init(self, *args, **kwargs):  # noqa: ANN002, ANN003
            return "benchmark-generated prompt", {"data_source": "benchmark"}

    def respond(messages):  # noqa: ANN001
        seen["prompt"] = messages[-1]["content"]
        return "done"

    runtime = AlphaApolloAgentRuntime(
        ScriptedBackend(respond),
        model="local",
        env_factory=lambda round_index=0: BenchmarkEnv(),
    )

    result = runtime.run(_task())

    assert seen["prompt"] == "benchmark-generated prompt"
    assert result.final_text == "done"


def test_python_code_env_runs_tool_then_finalizes() -> None:
    turns = iter(
        [
            "let me compute\n<python_code>print(2+2)</python_code>",
            "so the answer is \\boxed{4}",
        ]
    )

    def env_factory(round_index: int = 0) -> PythonToolEnvironment:
        return PythonToolEnvironment(
            FakeToolExecutor(),
            ExecutionContext(session_id="s1", actor="solver"),
            max_tool_calls=4,
        )

    runtime = AlphaApolloAgentRuntime(
        ScriptedBackend(lambda _messages: next(turns)),
        model="local",
        env_factory=env_factory,
        max_turns=6,
    )
    result = runtime.run(_task())

    assert result.termination_reason == "final"
    assert len(result.turns) == 2
    assert result.tool_calls == 1
    assert result.tool_failures == 0
    # The tool round-trip is recorded on the first turn.
    assert result.turns[0].tool is not None
    assert result.turns[0].tool.request["source"] == "python_code"
    # The second turn's input carries the tool observation fed back to the model.
    second_input = "".join(m["content"] for m in result.turns[1].model_input)
    assert "<tool_response>" in second_input


def test_failed_python_call_is_visible_and_model_repairs_on_next_turn() -> None:
    seen_feedback: list[str] = []
    calls = 0

    def execute(request):  # noqa: ANN001
        nonlocal calls
        calls += 1
        if calls == 2:
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stdout="4\n",
                stderr="",
                exit_code=0,
            )
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout="",
            stderr="NameError: missing variable",
            exit_code=1,
        )

    def respond(messages):  # noqa: ANN001
        joined = "\n".join(str(message.get("content", "")) for message in messages)
        if '"stdout": "4\\n"' in joined:
            return "fixed after feedback: \\boxed{4}"
        if "nonzero_exit" in joined:
            seen_feedback.append(joined)
            return "second attempt\n<python_code>print(2 + 2)</python_code>"
        return "first attempt\n<python_code>print(undefined)</python_code>"

    runtime = AlphaApolloAgentRuntime(
        ScriptedBackend(respond),
        model="local",
        env_factory=lambda round_index=0: PythonToolEnvironment(
            FakeToolExecutor(execute),
            ExecutionContext(session_id="repair", actor="solver"),
            max_tool_calls=3,
        ),
        max_turns=4,
    )

    result = runtime.run(_task())

    assert result.termination_reason == "final"
    assert result.tool_calls == 2
    assert result.tool_failures == 1
    assert result.python_tool_failures == 1
    assert result.python_tool_repairs == 1
    assert calls == 2
    assert len(seen_feedback) == 1
    assert '"stderr": "NameError: missing variable"' in seen_feedback[0]
    assert '"exit_code": 1' in seen_feedback[0]
    assert result.final_text == "fixed after feedback: \\boxed{4}"


def test_python_repair_metric_ignores_public_tool_transitions() -> None:
    def turn(index: int, tool_id: str, *, ok: bool) -> AgentTurn:
        return AgentTurn(
            index=index,
            model_input=(),
            model_output="",
            tool=ToolExchange(
                request={"tool_id": tool_id},
                response=None,
                ok=ok,
            ),
            usage=TokenUsage(),
        )

    public_only = AgentResult(
        final_text="done",
        turns=(turn(0, "read", ok=False), turn(1, "bash", ok=True)),
        termination_reason="final",
        usage=TokenUsage(),
    )
    mixed = AgentResult(
        final_text="done",
        turns=(
            turn(0, "python", ok=False),
            turn(1, "read", ok=True),
            turn(2, "python", ok=True),
        ),
        termination_reason="final",
        usage=TokenUsage(),
    )

    assert public_only.tool_failures == 1
    assert public_only.python_tool_failures == 0
    assert public_only.python_tool_repairs == 0
    assert mixed.tool_failures == 1
    assert mixed.python_tool_failures == 1
    assert mixed.python_tool_repairs == 1


def test_malformed_tool_call_is_recorded_as_failure() -> None:
    turns = iter(
        [
            "<python_code>print(1)</python_code><python_code>print(2)</python_code>",
            "done \\boxed{0}",
        ]
    )

    def env_factory(round_index: int = 0) -> PythonToolEnvironment:
        return PythonToolEnvironment(
            FakeToolExecutor(), ExecutionContext(session_id="s1", actor="solver")
        )

    runtime = AlphaApolloAgentRuntime(
        ScriptedBackend(lambda _m: next(turns)),
        model="local",
        env_factory=env_factory,
        max_turns=6,
    )
    result = runtime.run(_task())
    assert result.tool_failures == 1
    assert result.turns[0].tool is not None
    assert result.turns[0].tool.ok is False


def test_reference_environment_rejects_an_ungranted_python_tag() -> None:
    def must_not_execute(_request):  # noqa: ANN001
        raise AssertionError("ungranted tool reached the executor")

    env = PythonToolEnvironment(
        FakeToolExecutor(must_not_execute),
        ExecutionContext(session_id="restricted", actor="solver"),
        allowed_tool_ids={"bash"},
    )
    env.init()

    result = env.step("<python_code>print(2+2)</python_code>")

    assert result["done"] is False
    assert result["metadata"]["tool_request"]["tool_id"] == "python"
    assert "not granted" in result["metadata"]["tool_error"]
    assert "rejected at policy" in result["observations"]


def test_max_turns_terminates_without_final() -> None:
    # A model that never stops emitting tool calls still terminates on the budget.
    terminated = {"reason": None}

    class TrackingEnvironment(PythonToolEnvironment):
        def terminate(self, reason: str) -> None:
            terminated["reason"] = reason

    def env_factory(round_index: int = 0) -> PythonToolEnvironment:
        return TrackingEnvironment(
            FakeToolExecutor(),
            ExecutionContext(session_id="s1", actor="solver"),
            max_tool_calls=99,
        )

    runtime = AlphaApolloAgentRuntime(
        ScriptedBackend("<python_code>print(1)</python_code>"),
        model="local",
        env_factory=env_factory,
        max_turns=3,
    )
    result = runtime.run(_task())
    assert result.termination_reason == "max_turns"
    assert len(result.turns) == 3
    assert terminated["reason"] == "max_turns"


def test_env_is_closed_even_on_backend_error() -> None:
    closed = {"value": False}

    class TrackingEnv(TextEnvironment):
        def close(self) -> None:
            closed["value"] = True

    class Boom:
        def generate(self, request):  # noqa: ANN001
            raise RuntimeError("backend down")

    runtime = AlphaApolloAgentRuntime(
        Boom(), model="local", env_factory=lambda round_index=0: TrackingEnv()
    )
    with pytest.raises(RuntimeError, match="backend down"):
        runtime.run(_task())
    assert closed["value"] is True


def test_close_error_persists_completed_model_turn() -> None:
    observed: list[AgentResult] = []

    class CloseFailureEnv(TextEnvironment):
        def close(self) -> None:
            raise RuntimeError("close failed")

    runtime = AlphaApolloAgentRuntime(
        ScriptedBackend("the answer is \\boxed{4}"),
        model="local",
        env_factory=lambda round_index=0: CloseFailureEnv(),
        partial_result_observer=lambda _task, result: observed.append(result),
    )

    with pytest.raises(RuntimeError, match="close failed"):
        runtime.run(_task())

    assert len(observed) == 1
    assert observed[0].termination_reason == "error"
    assert len(observed[0].turns) == 1
    assert observed[0].turns[0].model_output == "the answer is \\boxed{4}"
    assert observed[0].usage.total_tokens > 0


def test_environment_internal_error_is_not_returned_as_final_answer() -> None:
    environment: DefaultEnvironment | None = None

    def env_factory(round_index: int = 0) -> RuntimeEnvironmentAdapter:
        nonlocal environment
        environment = DefaultEnvironment(tool_bridge=FakeToolBridge([]))
        return RuntimeEnvironmentAdapter(
            environment,
            session_id="runtime-internal-error",
            actor="solver",
            round_index=round_index,
        )

    runtime = AlphaApolloAgentRuntime(
        ScriptedBackend("<python_code>print(42)</python_code>"),
        model="local",
        env_factory=env_factory,
        max_turns=1,
    )

    with pytest.raises(EnvironmentRuntimeError, match="internal_error"):
        runtime.run(_task())
    assert environment is not None
    assert environment.state is EnvironmentState.CLOSED


def test_runtime_preserves_environment_max_steps_termination() -> None:
    def env_factory(round_index: int = 0) -> RuntimeEnvironmentAdapter:
        return RuntimeEnvironmentAdapter(
            DefaultEnvironment(
                tool_bridge=FakeToolBridge(
                    [
                        ToolBridgeResult(
                            error=ToolError(
                                stage="acquire",
                                code="sandbox_unavailable",
                                message="sandbox unavailable",
                            )
                        )
                    ]
                ),
                max_steps=1,
            ),
            session_id="runtime-max-steps",
            actor="solver",
            round_index=round_index,
        )

    runtime = AlphaApolloAgentRuntime(
        ScriptedBackend("<python_code>print(42)</python_code>"),
        model="local",
        env_factory=env_factory,
        max_turns=2,
    )

    result = runtime.run(_task())

    assert result.termination_reason == "max_steps"
