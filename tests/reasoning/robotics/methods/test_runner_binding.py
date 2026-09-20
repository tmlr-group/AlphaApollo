"""Episode binding recovery with constructed memory faults and the real Runtime."""

from __future__ import annotations

import pytest

from alphaapollo.reasoning.robotics import (
    RuntimeAgentEpisodeRunner,
    WorkflowAgentEpisodeRunner,
)
from alphaapollo.reasoning.robotics.methods.agentic import AgenticRunFailure
from alphaapollo.reasoning.runtime import AlphaApolloAgentRuntime
from tests.reasoning.robotics.methods.test_workflow_runner import (
    _Adapter,
    _call,
    _Generation,
    _interaction,
)


@pytest.mark.parametrize("runner_type", [RuntimeAgentEpisodeRunner, WorkflowAgentEpisodeRunner])
@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt])
def test_recall_failure_releases_episode_before_next_runtime_run(runner_type, error_type):
    first, first_backend = _interaction()
    following, following_backend = _interaction(success_after=1)
    error = error_type("constructed recall failure")
    recalled = []
    staged = []

    class Memory:
        def recall(self, **kwargs):
            recalled.append(kwargs)
            # A callback cannot replace the in-progress Episode, including
            # while preparation has not yet reached the Runtime.
            with pytest.raises(RuntimeError, match="single-consumer"):
                runner(following)
            if len(recalled) == 1:
                raise error
            return ""

        def stage(self, **kwargs):
            staged.append(kwargs)

        def settle(self, **kwargs):
            pytest.fail("the controller, not the runner, settles episode memory")

    adapter = _Adapter()
    runner = runner_type(
        adapter=adapter,
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=2,
        replan_steps=1,
        max_vla_actions=1,
        tool_timeout_s=None,
        runtime_max_turns=4,
        quarantine=lambda _error: None,
        tool_ids=("vla_act", "finish"),
        memory=Memory(),
    )
    constructed_for = []

    def environment_factory(task):
        constructed_for.append(task)
        return runner.environment_factory(task)

    generation = _Generation([_call("vla_act", instruction="place the cup", max_actions=1)])
    runtime = AlphaApolloAgentRuntime(
        generation,
        model="fake",
        environment_factory=environment_factory,
        max_turns=4,
        tools=tuple(spec.to_openai_tool() for spec in runner.tool_specs()),
    )
    runner.bind_runtime(runtime)
    expected = AgenticRunFailure if isinstance(error, Exception) else error_type
    try:
        with pytest.raises(expected, match="constructed recall failure") as caught:
            runner(first)
        cause = caught.value
        while isinstance(cause, AgenticRunFailure):
            cause = cause.__cause__
        assert cause is error
        if isinstance(caught.value, AgenticRunFailure):
            assert caught.value.evidence == {"vla_inferences": []}
        assert constructed_for == generation.requests == adapter.calls == staged == []
        assert first.policy_steps == following.policy_steps == 0
        assert first_backend.steps_used == following_backend.steps_used == 0

        outcome = runner(following)

        assert outcome.usage["agent_turns"] == 1
        assert len(constructed_for) == len(generation.requests) == len(adapter.calls) == 1
        assert len(recalled) == 2
        assert len(staged) == 1
        assert staged[0]["result"].task_id == following.task.task_id
        # Execute through the actual factory and tool path to prove the new
        # Episode is bound, rather than inspecting the runner's private field.
        assert first.policy_steps == first_backend.steps_used == 0
        assert following.policy_steps == following_backend.steps_used == 1
        assert following.success is True
    finally:
        first_backend.close()
        following_backend.close()


def test_single_agent_failure_keeps_original_evidence_cause_and_c_requests():
    from alphaapollo.common.environment import EnvironmentContext
    from alphaapollo.reasoning.runtime import AgentRuntime

    interaction, backend = _interaction()
    root_error = TimeoutError("remote generation failed")
    runner = RuntimeAgentEpisodeRunner(
        adapter=None,
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=2,
        replan_steps=1,
        max_vla_actions=1,
        tool_timeout_s=None,
        runtime_max_turns=4,
        tool_ids=("finish",),
        quarantine=None,
    )

    class FailingRuntime(AgentRuntime):
        def run_batch(self, tasks):
            task = tasks[0]
            env = runner.environment_factory(task)
            env.init(
                EnvironmentContext(
                    session_id="test", actor="test", task_id=task.task_id, user_prompt=task.prompt
                )
            )
            try:
                env.step("inspect before deciding")
                raise AgenticRunFailure(
                    "remote failed",
                    evidence={"vla_inferences": ["runtime-owned"], "remote": "kept"},
                ) from root_error
            finally:
                env.close()

    runner.bind_runtime(FailingRuntime())
    with pytest.raises(AgenticRunFailure, match="remote failed") as caught:
        runner(interaction)
    assert caught.value.__cause__ is root_error
    assert caught.value.evidence["vla_inferences"] == ["runtime-owned"]
    assert caught.value.evidence["remote"] == "kept"
    turns = caught.value.evidence["robotics_execution"]["turns"]
    assert len(turns) == 1 and turns[0]["normalization"] == "prose"
    assert turns[0]["scope"] is None
    assert backend.close_calls == 0
