"""Shared episode ownership, budgets, and failures through native and external runtimes."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from dataclasses import replace

import pytest

from alphaapollo.common.environment import EnvironmentContext, EnvironmentLifecycleError
from alphaapollo.common.environment.robotics import RobotEnvironment
from alphaapollo.common.execution.robotics import (
    EpisodeResetContext,
    RobotAction,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.robotics.backends import FakeBackend
from alphaapollo.common.execution.tools.robotics import VLAResult
from alphaapollo.common.generation import GenerationRequest, GenerationResponse, ToolCall
from alphaapollo.reasoning.robotics import (
    EpisodeInteraction,
    RuntimeAgentEpisodeRunner,
    WorkflowAgentEpisodeRunner,
)
from alphaapollo.reasoning.robotics.methods.agentic import AgenticRunFailure
from alphaapollo.reasoning.runtime import (
    AgentResult,
    AgentRuntime,
    AgentTask,
    AlphaApolloAgentRuntime,
)
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    ENVIRONMENT_SOCKET_NAME,
    EnvironmentSocketToolBridge,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalAgentRuntime,
    ExternalEvent,
    ExternalRunOutcome,
)


class _Backend(FakeBackend):
    reset_calls = 0
    close_calls = 0

    def reset(self, task, context):
        self.reset_calls += 1
        return super().reset(task, context)

    def close(self):
        self.close_calls += 1
        super().close()


def _interaction(*, success_after: int | None = None, horizon: int = 10):
    backend = _Backend(
        initial_observation=RobotObservation(state={"private_state": "hidden"}),
        transitions=tuple(
            RobotTransition(
                observation=RobotObservation(state={"private_step": index}),
                steps_used=index,
                terminated=index == success_after,
                truncated=False,
                success=True if index == success_after else None,
                termination_reason="task_success" if index == success_after else None,
            )
            for index in range(1, (success_after or horizon) + 1)
        ),
    )
    task = RobotTask(
        task_id="private-row",
        benchmark="libero",
        instruction="put the cup away",
        environment_version="libero-test",
        backend_metadata={"private_marker": "keep-this-private"},
    )
    context = EpisodeResetContext(episode_id="episode-1", initial_state_index=7, simulator_seed=42)
    reset = backend.reset(task, context)
    return EpisodeInteraction(
        backend=backend,
        task=task,
        reset_context=context,
        reset=reset,
        observation=reset.observation,
        policy_horizon=horizon,
    ), backend


class _Adapter:
    def __init__(self):
        self.calls = []

    def infer(self, *, observation, prompt):
        self.calls.append((observation, prompt))
        return VLAResult(
            actions=(RobotAction(kind="continuous", arguments={"values": [0.0] * 7}),) * 2,
            provider="fake-vla",
        )


class _Generation:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def generate_batch(self, requests: Sequence[GenerationRequest]) -> list[GenerationResponse]:
        self.requests.extend(requests)
        request = requests[0]
        content, calls = next(self.responses)
        return [
            GenerationResponse(
                request_id=request.request_id,
                group_id=request.group_id,
                sample_id=request.sample_id,
                content=content,
                finish_reason="tool_calls" if calls else "stop",
                tool_calls=calls,
            )
        ]


def _call(name, **arguments):
    return ("", (ToolCall(id=f"call-{name}", name=name, arguments=json.dumps(arguments)),))


def _runner(
    *,
    budget=10,
    tool_ids=("vla_act", "finish", "review_history", "inspect_image"),
    runner_type=WorkflowAgentEpisodeRunner,
    memory=None,
):
    adapter = _Adapter()
    runner = runner_type(
        adapter=adapter,
        load_artifact=lambda _ref: b"",
        system_prompt="Use the configured Workflow.",
        prediction_horizon=2,
        replan_steps=1,
        max_vla_actions=1,
        tool_timeout_s=None,
        runtime_max_turns=budget,
        quarantine=lambda _error: None,
        tool_ids=tool_ids,
        memory=memory,
    )
    return runner, adapter


class _Stages(AgentRuntime):
    """Exercise the real Runtime between each stage, without a graph fixture."""

    def __init__(self, runner, generation, stages, *, stage_turns=10):
        self.runner = runner
        self.stages = stages
        self.results = []
        self.runtime = AlphaApolloAgentRuntime(
            generation,
            model="fake",
            environment_factory=runner.environment_factory,
            max_turns=stage_turns,
            tools=tuple(spec.to_openai_tool() for spec in runner.tool_specs()),
        )

    def run_batch(self, tasks):
        root = tasks[0]
        for stage, tools in self.stages:
            result = self.runtime.run(
                AgentTask(
                    task_id=f"{root.task_id}:stage:{stage}",
                    system=f"Role {stage}",
                    prompt=f"Stage {stage}: public predecessor result",
                    tools=tools,
                    metadata={"workflow_step_id": stage, "role": stage, "iteration": 0},
                )
            )
            self.results.append(result)
            if self.runner.episode_done():
                break
        last = self.results[-1]
        turns = []
        for result in self.results:
            for turn in result.turns:
                transition = turn.environment_transition
                if "workflow_stage" in transition.metadata:
                    transition = replace(
                        transition, done=False, success=None, termination_reason=None
                    )
                turns.append(replace(turn, index=len(turns), environment_transition=transition))
        reason = "max_turns" if self.runner.remaining_environment_turns() == 0 else "completed"
        return [
            AgentResult(
                task_id=root.task_id,
                final_text=last.final_text,
                turns=tuple(turns),
                initial_observation=self.results[0].initial_observation,
                termination_reason=reason,
                metadata={"workflow": {"stage_count": len(self.results)}},
            )
        ]


def test_stages_share_reset_state_history_and_do_not_fabricate_failure(monkeypatch):
    from alphaapollo.common.environment.robotics import RobotEnvironment

    closed = []
    original_close = RobotEnvironment.close

    def close(environment):
        closed.append(environment)
        original_close(environment)

    monkeypatch.setattr(RobotEnvironment, "close", close)
    interaction, backend = _interaction(success_after=2)
    runner, adapter = _runner()
    generation = _Generation(
        [
            ("Plan the first grasp.", ()),
            _call("vla_act", instruction="grasp cup", max_actions=1),
            _call("finish", status="success", summary="first phase complete"),
            _call("review_history"),
            _call("finish", status="stuck", summary="need another movement"),
            _call("vla_act", instruction="place cup", max_actions=1),
        ]
    )
    stages = _Stages(
        runner,
        generation,
        [
            ("plan", ()),
            ("grasp", ("vla_act", "finish")),
            ("reflect", ("review_history", "finish")),
            ("place", ("vla_act",)),
            ("must_not_run", ()),
        ],
    )
    runner.bind_runtime(stages)

    outcome = runner(interaction)

    assert backend.reset_calls == 1
    assert backend.close_calls == 0  # the controller still owns the raw backend
    assert len(closed) == 1
    assert interaction.policy_steps == 2
    assert backend.success is True
    assert len(adapter.calls) == 2
    assert len(stages.results) == 4
    assert outcome.usage["agent_turns"] == 6
    assert outcome.evidence["workflow"] == {"stage_count": 4}
    assert len(outcome.evidence["vla_inferences"]) == 2
    turns = outcome.evidence["robotics_execution"]["turns"]
    assert [turn["scope"]["step_id"] for turn in turns] == [
        "plan",
        "grasp",
        "grasp",
        "reflect",
        "reflect",
        "place",
    ]
    assert [turn["environment_turn"] for turn in turns] == list(range(1, 7))
    requests = [turn for turn in turns if turn["normalization"] == "request"]
    assert [turn["request_sequence"] for turn in requests] == list(range(1, 6))
    assert len({turn["request_id"] for turn in requests}) == 5
    for result in stages.results:
        for turn in result.turns:
            fact = turn.environment_transition.metadata["robotics_execution"]["turn"]
            assert fact["scope"] == turns[fact["environment_turn"] - 1]["scope"]
            if "request_id" in fact:
                assert fact["request_id"] == turns[fact["environment_turn"] - 1]["request_id"]
    finish = stages.results[1].turns[-1].environment_transition
    assert finish.done and finish.termination_reason == "final"
    assert finish.success is None
    assert finish.metadata["workflow_stage"]["output_text"] == "first phase complete"
    assert finish.metadata["observation"]["environment_terminated"] is False
    history = stages.results[2].turns[0].environment_transition.metadata["tool_response"]
    assert json.loads(history["stdout"])["available_ids"] == [0, 1]
    for stage, first_request in zip(
        ("plan", "grasp", "reflect", "place"), (0, 1, 3, 5), strict=True
    ):
        messages = json.dumps(generation.requests[first_request].messages)
        assert "put the cup away" in messages
        assert f"Stage {stage}: public predecessor result" in messages
        assert "keep-this-private" not in messages
        assert "private_step" not in messages


@pytest.mark.parametrize("tool", ["vla_act", "finish", "review_history", "inspect_image"])
def test_stage_grants_restrict_executed_and_local_tools(tool):
    interaction, backend = _interaction()
    runner, adapter = _runner(budget=2)
    arguments = {
        "vla_act": {"instruction": "move", "max_actions": 1},
        "finish": {"status": "success", "summary": "claim"},
        "review_history": {},
        "inspect_image": {"observation_id": 0, "camera": "camera_view_0"},
    }[tool]
    generation = _Generation([_call(tool, **arguments), ("A public plan.", ())])
    stages = _Stages(runner, generation, [("planner", ())])
    runner.bind_runtime(stages)

    runner(interaction)

    rejected = stages.results[0].turns[0].environment_transition
    assert not rejected.done
    assert rejected.env_action_valid is False
    assert rejected.metadata["tool_error"]["code"] == "tool_not_allowed"
    assert "output_text" not in rejected.metadata.get("workflow_stage", {})
    assert interaction.policy_steps == 0
    assert adapter.calls == []
    assert backend.reset_calls == 1


def test_invalid_finish_cannot_publish_a_stage_output():
    interaction, _backend = _interaction()
    runner, _adapter = _runner(budget=1)
    generation = _Generation([_call("finish", status="invented", summary="untrusted output")])
    stages = _Stages(runner, generation, [("stage", ("finish",))])
    runner.bind_runtime(stages)

    runner(interaction)

    transition = stages.results[0].turns[0].environment_transition
    assert transition.termination_reason == "max_turns"
    assert "output_text" not in transition.metadata["workflow_stage"]


def test_stage_finish_and_summary_follow_the_accepted_request_not_display(monkeypatch):
    from alphaapollo.common.environment.robotics import RobotEnvironment

    original_step = RobotEnvironment.step

    def step(environment, action, **kwargs):
        transition = original_step(environment, action, **kwargs)
        payload = dict(transition.metadata["observation"])
        if transition.metadata["tool_request"]["tool_id"] == "finish":
            payload.pop("tool", None)
        else:
            payload["tool"] = {"tool_id": "finish", "advisory": True}
        return replace(
            transition,
            observation=json.dumps(payload, sort_keys=True),
            metadata={**transition.metadata, "observation": payload},
        )

    monkeypatch.setattr(RobotEnvironment, "step", step)
    interaction, backend = _interaction()
    runner, adapter = _runner()
    generation = _Generation(
        [
            _call("vla_act", instruction="grasp cup", max_actions=1),
            _call("finish", status="success", summary="first phase complete"),
        ]
    )
    stages = _Stages(runner, generation, [("grasp", ("vla_act", "finish"))])
    runner.bind_runtime(stages)

    runner(interaction)

    assert len(generation.requests) == 2
    assert len(adapter.calls) == 1
    assert interaction.policy_steps == 1
    assert not backend.success
    first, finish = (turn.environment_transition for turn in stages.results[0].turns)
    assert not first.done
    assert finish.done and finish.termination_reason == "final"
    assert finish.success is None
    assert finish.metadata["workflow_stage"]["output_text"] == "first phase complete"
    assert finish.metadata["observation"]["environment_terminated"] is False


def test_total_turn_budget_counts_prose_across_stages_and_has_exact_evidence():
    interaction, _backend = _interaction()
    runner, _adapter = _runner(budget=2)
    generation = _Generation([("plan", ()), ("reflect", ())])
    stages = _Stages(runner, generation, [("one", ()), ("two", ()), ("never", ())])
    runner.bind_runtime(stages)

    outcome = runner(interaction)

    assert len(generation.requests) == 2
    assert outcome.termination_reason == "max_turns"
    assert outcome.evidence["method_budget"] == {
        "kind": "environment_turns",
        "limit": 2,
        "used": 2,
        "exhausted": True,
    }
    assert interaction.policy_steps == 0


def test_stage_runtime_turn_limit_detaches_without_ending_shared_episode():
    interaction, backend = _interaction()
    runner, _adapter = _runner(budget=3)
    generation = _Generation([("still planning", ()), ("next role result", ())])
    stages = _Stages(runner, generation, [("one", ("finish",)), ("two", ())], stage_turns=1)
    runner.bind_runtime(stages)

    outcome = runner(interaction)

    assert stages.results[0].termination_reason == "max_turns"
    assert stages.results[1].termination_reason == "final"
    assert outcome.termination_reason == "completed"
    assert "method_budget" not in outcome.evidence
    assert backend.reset_calls == 1


def test_policy_horizon_stops_the_graph_before_another_stage():
    interaction, backend = _interaction(horizon=1)
    runner, _adapter = _runner()
    generation = _Generation([_call("vla_act", instruction="move", max_actions=1)])
    stages = _Stages(runner, generation, [("execute", ("vla_act",)), ("never", ())])
    runner.bind_runtime(stages)

    runner(interaction)

    assert len(stages.results) == 1
    assert interaction.horizon_exhausted
    assert backend.success is None


def test_failure_preserves_completed_vla_and_workflow_evidence():
    interaction, backend = _interaction()
    runner, _adapter = _runner()
    generation = _Generation([_call("vla_act", instruction="move", max_actions=1)])

    class FailingStages(_Stages):
        def run_batch(self, tasks):
            super().run_batch(tasks)
            raise AgenticRunFailure("next stage failed", evidence={"workflow": {"failed": "next"}})

    stages = FailingStages(runner, generation, [("execute", ("vla_act",))], stage_turns=1)
    runner.bind_runtime(stages)

    with pytest.raises(AgenticRunFailure, match="next stage failed") as captured:
        runner(interaction)

    assert captured.value.evidence["workflow"] == {"failed": "next"}
    requests = captured.value.evidence["robotics_execution"]["turns"]
    assert len(requests) == 1
    assert requests[0]["request"]["tool_id"] == "vla_act"
    assert requests[0]["disposition"] == "dispatch_returned"
    assert requests[0]["scope"]["step_id"] == "execute"
    assert len(captured.value.evidence["vla_inferences"]) == 1
    assert backend.close_calls == 0


def test_stage_identity_and_concurrent_borrow_are_rejected_before_actions():
    interaction, _backend = _interaction()
    runner, _adapter = _runner()

    class CheckingRuntime(AgentRuntime):
        def run_batch(self, tasks):
            task = AgentTask(task_id="stage-id", system="Role", prompt="public stage prompt")
            environment = runner.environment_factory(task)
            with pytest.raises(RuntimeError, match="one active Workflow stage"):
                runner.environment_factory(task)
            with pytest.raises(ValueError, match="task identity"):
                environment.init(EnvironmentContext(session_id="s", actor="agent", task_id="bad"))
            environment.init(
                EnvironmentContext(
                    session_id="s", actor="agent", task_id=task.task_id, user_prompt=task.prompt
                )
            )
            environment.terminate("cancelled")
            environment.close()
            assert runner.episode_done()
            with pytest.raises(RuntimeError, match="Episode has ended"):
                runner.environment_factory(task)
            with pytest.raises(EnvironmentLifecycleError):
                environment.step("must not run")
            return [
                AgentResult(task_id=tasks[0].task_id, final_text="", termination_reason="cancelled")
            ]

    runner.bind_runtime(CheckingRuntime())
    with pytest.raises(AgenticRunFailure, match="cancelled"):
        runner(interaction)
    assert interaction.policy_steps == 0


def _external_stages(runner, scripts, stages, tmp_path):
    remaining = iter(scripts)
    sessions = []
    payloads = []
    catalogs = []

    class Session:
        closed = False

        def __init__(self):
            sessions.append(self)

        def run(self, task, *, workspace, cancel=None):
            del cancel
            assert "Current stage instruction:" in task.prompt
            assert "private_marker" not in task.prompt
            bridge = EnvironmentSocketToolBridge(workspace / ENVIRONMENT_SOCKET_NAME)
            catalogs.append(tuple(spec.tool_id for spec in bridge.tool_specs()))
            actions, final_text, parallel = next(remaining)
            calls = []
            results = []
            events = []
            for index, (name, arguments) in enumerate(actions):
                call = ToolCall(id=f"call-{index}", name=name, arguments=json.dumps(arguments))
                result = bridge.dispatch(
                    {"id": call.id, "function": {"name": name, "arguments": arguments}},
                    None,
                ).observation_payload()
                payloads.append(result)
                generated = ExternalEvent(kind="tool_call", tool_call=call)
                observed = ExternalEvent(
                    kind="tool_result", content=json.dumps(result), call_id=call.id, tool_id=name
                )
                calls.append(generated)
                results.append(observed)
                events.extend((generated, observed))
            if parallel:
                events = calls + results
            if final_text:
                events.append(ExternalEvent(kind="message", content=final_text))
            return ExternalRunOutcome(final_text=final_text, events=tuple(events))

        def close(self):
            self.closed = True

    adapter = _Stages(runner, _Generation([]), stages)
    adapter.runtime = ExternalAgentRuntime(
        Session,
        agent="codex",
        model="scripted",
        environment_factory=runner.environment_factory,
        workspace_root=tmp_path,
        post_termination_grace_s=0,
    )
    runner.bind_runtime(adapter)
    return adapter, sessions, payloads, catalogs


def _act():
    return "vla_act", {"instruction": "put the cup away", "max_actions": 1}


def _finish():
    return "finish", {"status": "success", "summary": "phase ready"}


def test_external_finish_and_text_stages_share_episode_and_cleanup_once(tmp_path, monkeypatch):
    closed = []
    original_close = RobotEnvironment.close

    def close(environment):
        closed.append(environment)
        original_close(environment)

    monkeypatch.setattr(RobotEnvironment, "close", close)
    interaction, backend = _interaction(success_after=2)
    runner, policy = _runner()
    stages, sessions, _payloads, catalogs = _external_stages(
        runner,
        [([], "Plan one move.", False), ([_act(), _finish()], "", False), ([_act()], "", False)],
        [("plan", ()), ("execute", ("vla_act", "finish")), ("next", ("vla_act",))],
        tmp_path,
    )
    try:
        outcome = runner(interaction)
    finally:
        stages.runtime.close()

    assert backend.reset_calls == 1 and backend.close_calls == 0
    assert len(closed) == 1 and all(session.closed for session in sessions)
    assert len(policy.calls) == 2 and backend.success is True
    assert outcome.usage["environment_turns"] == 4
    assert catalogs == [(), ("vla_act", "finish"), ("vla_act",)]
    finish = stages.results[1].turns[-1].environment_transition
    assert finish.termination_reason == "final" and finish.success is None
    assert finish.metadata["workflow_stage"]["output_text"] == "phase ready"
    assert not finish.metadata["observation"]["environment_terminated"]


@pytest.mark.parametrize("success_after", [None, 1])
def test_external_parallel_calls_respect_actual_interaction_budget_and_oracle(
    tmp_path, success_after
):
    interaction, backend = _interaction(success_after=success_after)
    runner, policy = _runner(budget=2)
    stages, sessions, payloads, _catalogs = _external_stages(
        runner,
        [([_act(), _act(), _act()], "", True)],
        [("execute", ("vla_act",)), ("must_not_run", ())],
        tmp_path,
    )
    try:
        outcome = runner(interaction)
    finally:
        stages.runtime.close()

    expected = success_after or 2
    assert len(policy.calls) == expected
    assert len(stages.results) == len(sessions) == 1
    assert outcome.usage["environment_turns"] == expected
    assert outcome.usage["agent_turns"] == 1  # Several tools belong to one external generation.
    assert payloads[-1]["error"]["code"] == "environment_terminated"
    assert backend.close_calls == 0 and all(session.closed for session in sessions)
    if success_after is None:
        assert outcome.evidence["method_budget"] == {
            "kind": "environment_turns",
            "limit": 2,
            "used": 2,
            "exhausted": True,
        }
    else:
        assert backend.success is True


def test_external_catalog_and_dispatch_enforce_each_stage_grant(tmp_path):
    interaction, backend = _interaction()
    runner, policy = _runner(budget=6)
    stages, sessions, payloads, catalogs = _external_stages(
        runner,
        [([_act(), _finish()], "stage text", False)],
        [("review", ())],
        tmp_path,
    )
    try:
        outcome = runner(interaction)
    finally:
        stages.runtime.close()

    assert catalogs == [()]
    assert not policy.calls and interaction.policy_steps == 0
    assert backend.close_calls == 0 and all(session.closed for session in sessions)
    assert outcome.usage["environment_turns"] == 3
    for payload in payloads:
        assert payload["ok"] is False
        assert json.loads(payload["content"])["tool"]["status"] == "rejected"
    for turn in stages.results[0].turns[:2]:
        assert "output_text" not in turn.environment_transition.metadata.get("workflow_stage", {})


def test_external_timeout_defers_episode_cleanup_until_pending_call_finishes(tmp_path, monkeypatch):
    from alphaapollo.reasoning.runtime.external.bridge import environment_socket

    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    workers = []
    lifecycle = []
    original_step, original_close = RobotEnvironment.step, RobotEnvironment.close

    def step(environment, action, **kwargs):
        lifecycle.append("step_start")
        entered.set()
        assert release.wait(5)
        result = original_step(environment, action, **kwargs)
        lifecycle.append("step_end")
        return result

    def close(environment):
        lifecycle.append("close")
        original_close(environment)
        closed.set()

    class Session:
        def run(self, task, *, workspace):
            del task
            bridge = EnvironmentSocketToolBridge(workspace / ENVIRONMENT_SOCKET_NAME)
            worker = threading.Thread(
                target=lambda: bridge.dispatch(
                    {"id": "late", "function": {"name": "review_history", "arguments": {}}}, None
                )
            )
            workers.append(worker)
            worker.start()
            assert entered.wait(2)
            return ExternalRunOutcome(final_text="", termination_reason="timeout")

        def close(self):
            pass

    monkeypatch.setattr(environment_socket, "_CLOSE_TIMEOUT_S", 0.01)
    monkeypatch.setattr(RobotEnvironment, "step", step)
    monkeypatch.setattr(RobotEnvironment, "close", close)
    interaction, backend = _interaction()
    runner, _policy = _runner()
    stages = _Stages(runner, _Generation([]), [("review", ("review_history",))])
    stages.runtime = ExternalAgentRuntime(
        Session,
        agent="codex",
        model="scripted",
        environment_factory=runner.environment_factory,
        workspace_root=tmp_path,
    )
    runner.bind_runtime(stages)
    try:
        with pytest.raises(AgenticRunFailure, match="in-flight step"):
            runner(interaction)
        assert not closed.is_set()
    finally:
        release.set()
        for worker in workers:
            worker.join(2)
        stages.runtime.close()
    assert closed.wait(2)
    assert lifecycle == ["step_start", "step_end", "close"]
    assert backend.close_calls == 0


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

    runner, adapter = _runner(
        runner_type=runner_type, budget=4, tool_ids=("vla_act", "finish"), memory=Memory()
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
