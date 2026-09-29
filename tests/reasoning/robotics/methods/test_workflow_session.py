"""Execute and release stage views without a root Runtime or runner callback."""

from __future__ import annotations

import threading
from dataclasses import replace

import pytest

from alphaapollo.common.environment import EnvironmentContext, EnvironmentLifecycleError
from alphaapollo.common.environment.robotics import RobotEnvironment
from alphaapollo.reasoning.robotics.methods.agentic import (
    AgenticRunFailure,
    WorkflowEpisodeSession,
)
from alphaapollo.reasoning.runtime import AgentResult, AlphaApolloAgentRuntime
from tests.reasoning.robotics.methods.test_workflow_runner import (
    _Adapter,
    _call,
    _Generation,
    _interaction,
)


def _session(*, adapter=None, memory=None, budget=3, tools=("review_history",)):
    return WorkflowEpisodeSession(
        adapter=adapter,
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=2,
        replan_steps=1,
        max_vla_actions=1,
        tool_timeout_s=None,
        runtime_max_turns=budget,
        quarantine=None,
        memory=memory,
        tool_ids=tools,
    )


def _stage_context(task):
    return EnvironmentContext(
        session_id="stage-session",
        actor="robotics-agent",
        task_id=task.task_id,
        system_prompt=task.system,
        user_prompt=task.prompt,
    )


def test_session_executes_reused_stage_runtime_and_settles_shared_memory():
    recalled, staged, settled = [], [], []

    class Memory:
        def recall(self, **kwargs):
            recalled.append(kwargs)
            return "Recall the earlier grasp."

        def stage(self, **kwargs):
            staged.append(kwargs)

        def settle(self, **kwargs):
            settled.append(kwargs)

    adapter = _Adapter()
    session = _session(adapter=adapter, memory=Memory(), tools=("vla_act",))
    generation = _Generation([_call("vla_act", instruction="place cup", max_actions=1)] * 2)
    runtime = AlphaApolloAgentRuntime(
        generation,
        model="fake",
        environment_factory=session.environment_factory,
        max_turns=3,
        tools=tuple(spec.to_openai_tool() for spec in session.tool_specs()),
    )
    contexts = []
    assert session.tool_specs() is session.tool_specs()
    assert not callable(session) and not hasattr(session, "bind_runtime")
    for _ in range(2):
        interaction, backend = _interaction(success_after=1)
        try:
            with session.episode(interaction) as episode:
                contexts.append(episode)
                assert episode.task.metadata["agent_memory_context"] == "Recall the earlier grasp."
                assert session.remaining_environment_turns() == 3
                result = runtime.run(episode.task)
                outcome = episode.complete(result)
                assert episode.controller_terminated() and session.controller_terminated()
                assert outcome.usage["environment_turns"] == 1
                assert len(outcome.evidence["vla_inferences"]) == 1
            session.settle_episode_memory(
                episode_id=interaction.reset_context.episode_id, accepted=True
            )
            assert backend.reset_calls == 1 and backend.close_calls == 0
        finally:
            backend.close()
    assert contexts[0] is not contexts[1]
    assert len(recalled) == len(staged) == len(settled) == len(adapter.calls) == 2
    assert all(call["accepted"] for call in settled)
    with pytest.raises(RuntimeError, match="outside a bound Episode"):
        session.environment_factory(contexts[-1].task)


@pytest.mark.parametrize("failure", [OSError("recall failed"), KeyboardInterrupt("recall failed")])
def test_session_recall_failure_unbinds_without_requiring_a_runtime(failure):
    interaction, backend = _interaction()
    calls = []

    class Memory:
        def recall(self, **kwargs):
            calls.append(kwargs)
            with pytest.raises(RuntimeError, match="single-consumer"):
                with session.episode(interaction):
                    pytest.fail("a recall callback reentered its session")
            if len(calls) == 1:
                raise failure
            return ""

        def stage(self, **kwargs):
            pytest.fail("no result was completed")

        def settle(self, **kwargs):
            pytest.fail("the evaluator must settle memory")

    session = _session(memory=Memory())
    expected = AgenticRunFailure if isinstance(failure, Exception) else KeyboardInterrupt
    try:
        with pytest.raises(expected, match="recall failed") as caught:
            with session.episode(interaction):
                pytest.fail("recall should fail before yielding a task")
        if isinstance(caught.value, AgenticRunFailure):
            assert caught.value.__cause__ is failure
            assert caught.value.evidence == {"vla_inferences": []}
        with session.episode(interaction) as episode:
            assert episode.task.task_id == interaction.task.task_id
    finally:
        backend.close()


def test_deferred_stage_release_cannot_mutate_the_following_episode(monkeypatch):
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    errors, closed_environments, transitions = [], [], []
    original_step, original_close = RobotEnvironment.step, RobotEnvironment.close

    def delayed_step(environment, action, **kwargs):
        if action == "wait for review":
            entered.set()
            assert release.wait(5)
        return original_step(environment, action, **kwargs)

    def close(environment):
        original_close(environment)
        closed_environments.append(environment)
        closed.set()

    monkeypatch.setattr(RobotEnvironment, "step", delayed_step)
    monkeypatch.setattr(RobotEnvironment, "close", close)
    session = _session(budget=1)
    first, first_backend = _interaction()
    following, following_backend = _interaction()
    worker = None
    try:
        with session.episode(first) as old_episode:
            task = replace(old_episode.task, task_id="old-review", tools=())
            old_stage = session.environment_factory(task)
            old_stage.init(_stage_context(task))

            def finish_old_stage():
                try:
                    transitions.append(old_stage.step("wait for review"))
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    old_stage.close()

            worker = threading.Thread(target=finish_old_stage)
            worker.start()
            assert entered.wait(2)
        assert not closed.is_set()

        with session.episode(following) as episode:
            task = replace(episode.task, task_id="next-review", tools=())
            next_stage = session.environment_factory(task)
            next_stage.init(_stage_context(task))
            release.set()
            worker.join(2)
            assert not worker.is_alive()
            assert closed.wait(2) and len(closed_environments) == 1
            assert errors == [] and transitions[0].done
            assert session.remaining_environment_turns() == 1
            assert not episode.episode_done() and not episode.controller_terminated()
            # The old stage's release must not clear this stage's ownership.
            with pytest.raises(RuntimeError, match="one active Workflow stage"):
                session.environment_factory(task)
            with pytest.raises(EnvironmentLifecycleError, match="active invocation"):
                old_stage.step("late call")
            next_stage.step("next plan")
            next_stage.close()
            outcome = episode.complete(
                AgentResult(task_id=episode.task.task_id, final_text="next plan")
            )
            assert outcome.usage["environment_turns"] == 1
            assert len(outcome.evidence["robotics_execution"]["turns"]) == 1
        assert len(closed_environments) == 2
        assert closed_environments[0] is not closed_environments[1]
        assert first_backend.close_calls == following_backend.close_calls == 0
    finally:
        release.set()
        if worker is not None:
            worker.join(2)
        first_backend.close()
        following_backend.close()
