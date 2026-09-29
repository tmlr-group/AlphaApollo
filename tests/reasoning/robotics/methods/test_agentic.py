from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.common.environment import EnvironmentContext
from alphaapollo.common.environment.robotics import RobotEnvironment
from alphaapollo.common.execution.robotics import (
    EpisodeResetContext,
    PublicRobotObservation,
    PublicRobotProprioception,
    RobotAction,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.robotics.backends import FakeBackend
from alphaapollo.common.execution.tools import ToolCatalog
from alphaapollo.common.execution.tools.robotics import (
    FINISH_SPEC,
    VLA_ACT_SPEC,
    VLARequest,
    VLAResult,
)
from alphaapollo.common.generation import GenerationRequest, GenerationResponse, ToolCall
from alphaapollo.reasoning.robotics import (
    EVALUATION_TOOL_IDS,
    AgenticEvaluationMethod,
    AgenticRunOutcome,
    AgenticVLAProvider,
    EpisodeInteraction,
    EpisodeSpec,
    EpisodeValidity,
    RuntimeAgentEpisodeRunner,
    run_robot_episode,
    validate_evaluation_tool_ids,
)
from alphaapollo.reasoning.runtime import (
    AgentResult,
    AgentRuntime,
    AgentTask,
    AlphaApolloAgentRuntime,
)


def _public_observation(position: float = 0.0) -> PublicRobotObservation:
    return PublicRobotObservation(
        proprioception=PublicRobotProprioception(joint_positions_rad=(position,))
    )


def _action(index: int) -> RobotAction:
    return RobotAction(
        kind="continuous",
        arguments={"values": [float(index)] * 7},
        provenance={"provider": "openpi", "chunk_index": index},
    )


def _result(call: int = 0) -> VLAResult:
    return VLAResult(
        actions=tuple(_action(index) for index in range(10)),
        provider="openpi",
        model="pi05",
        metadata={"adapter": {"revision": "test-v1"}, "call": call},
    )


class _Adapter:
    def __init__(self) -> None:
        self.calls: list[tuple[PublicRobotObservation, str]] = []

    def infer(self, *, observation: PublicRobotObservation, prompt: str) -> VLAResult:
        self.calls.append((observation, prompt))
        return _result(len(self.calls) - 1)


def _request(
    *,
    observation: PublicRobotObservation | None = None,
    max_actions: int = 25,
    timeout_s: float | None = None,
) -> VLARequest:
    return VLARequest(
        instruction="move toward the cup",
        observation=observation or _public_observation(),
        max_actions=max_actions,
        timeout_s=timeout_s,
    )


def _interaction(backend_type: type[FakeBackend] = FakeBackend) -> EpisodeInteraction:
    task = RobotTask(
        task_id="row-0",
        benchmark="libero",
        instruction="put the cup away",
        environment_version="libero-v1",
    )
    context = EpisodeResetContext(
        episode_id="run:suite:000:000",
        initial_state_index=0,
        simulator_seed=7,
    )
    backend = backend_type(
        initial_observation=RobotObservation(state={"step": 0}),
        transitions=(
            RobotTransition(
                observation=RobotObservation(state={"step": 1}),
                steps_used=1,
                terminated=False,
                truncated=False,
                success=None,
            ),
        ),
    )
    reset = backend.reset(task, context)
    return EpisodeInteraction(
        backend=backend,
        task=task,
        reset_context=context,
        reset=reset,
        observation=reset.observation,
        policy_horizon=10,
    )


def _episode_spec(*, policy_horizon: int) -> EpisodeSpec:
    return EpisodeSpec(
        episode_id="run:suite:000:000",
        profile_id="profile-v1",
        profile_digest="a" * 64,
        suite="suite",
        task_uid="suite:0:task",
        task_index=0,
        rollout_index=0,
        initial_state_index=0,
        reset_seed=7,
        simulator_seed_scope="task_environment",
        settling_action=_action(-1),
        settling_steps=1,
        prediction_horizon=10,
        replan_steps=5,
        policy_horizon=policy_horizon,
        requested_scope="diagnostic",
        formal_scope=False,
        run_manifest_digest="a" * 64,
        driver_identity="fake-v1",
        task=RobotTask(
            task_id="row-0",
            benchmark="libero",
            instruction="put the cup away",
            environment_version="libero-v1",
            backend_metadata={"source_revision": "b" * 40},
        ),
    )


def test_agentic_provider_keeps_native_evidence_and_exposes_only_replan_budget() -> None:
    adapter = _Adapter()
    provider = AgenticVLAProvider(
        adapter=adapter,
        prediction_horizon=10,
        replan_steps=5,
    )

    first = provider.predict(_request(max_actions=12))
    second_observation = _public_observation(1.0)
    second = provider.predict(_request(observation=second_observation, max_actions=3))

    assert len(first.actions) == 5
    assert len(second.actions) == 3
    assert adapter.calls == [
        (_public_observation(), "move toward the cup"),
        (second_observation, "move toward the cup"),
    ]
    assert first.metadata["replanning"] == {
        "prediction_horizon": 10,
        "replan_steps": 5,
        "request_max_actions": 12,
        "native_action_count": 10,
        "exposed_action_count": 5,
    }
    assert provider.evidence[0]["metadata"] == {
        "adapter": {"revision": "test-v1"},
        "call": 0,
    }
    assert provider.evidence[1]["native_action_count"] == 10
    assert provider.evidence[1]["exposed_action_count"] == 3


def test_agentic_provider_caps_actions_at_the_live_policy_horizon() -> None:
    adapter = _Adapter()
    remaining = 2
    provider = AgenticVLAProvider(
        adapter=adapter,
        prediction_horizon=10,
        replan_steps=5,
        remaining_policy_steps=lambda: remaining,
    )

    result = provider.predict(_request(max_actions=8))

    assert len(result.actions) == 2
    assert len(adapter.calls) == 1
    assert provider.evidence[0]["native_action_count"] == 10
    assert provider.evidence[0]["remaining_policy_steps"] == 2
    assert result.metadata["replanning"]["remaining_policy_steps"] == 2


def test_agentic_provider_timeout_poison_closes_once_and_never_retries() -> None:
    entered = threading.Event()
    released = threading.Event()
    poison_errors: list[BaseException] = []
    close_calls = 0

    class BlockingAdapter:
        calls = 0

        def infer(self, *, observation: PublicRobotObservation, prompt: str) -> VLAResult:
            del observation, prompt
            self.calls += 1
            entered.set()
            released.wait(timeout=1.0)
            return _result()

    adapter = BlockingAdapter()

    def close() -> None:
        nonlocal close_calls
        close_calls += 1
        released.set()

    provider = AgenticVLAProvider(
        adapter=adapter,
        prediction_horizon=10,
        replan_steps=5,
        poison=poison_errors.append,
        close_on_fatal=close,
    )
    try:
        with pytest.raises(TimeoutError, match="no retry"):
            provider.predict(_request(timeout_s=0.01))
        assert entered.is_set()
        assert isinstance(provider.fatal_error, TimeoutError)
        assert len(poison_errors) == 1
        assert close_calls == 1

        with pytest.raises(RuntimeError, match="permanently fatal"):
            provider.predict(_request())
        provider.close()

        assert adapter.calls == 1
        assert close_calls == 1
    finally:
        released.set()


def test_agentic_provider_timeout_does_not_wait_for_blocked_cleanup() -> None:
    release_inference = threading.Event()
    release_close = threading.Event()
    close_started = threading.Event()

    class BlockingAdapter:
        def infer(self, *, observation: PublicRobotObservation, prompt: str) -> VLAResult:
            del observation, prompt
            release_inference.wait(timeout=1.0)
            return _result()

    def blocked_close() -> None:
        close_started.set()
        release_close.wait(timeout=1.0)

    provider = AgenticVLAProvider(
        adapter=BlockingAdapter(),
        prediction_horizon=10,
        replan_steps=5,
        close_on_fatal=blocked_close,
    )
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="no retry"):
            provider.predict(_request(timeout_s=0.01))
        elapsed = time.monotonic() - started

        assert elapsed < 0.08
        assert close_started.wait(timeout=0.2)
        assert provider.evidence == (
            {
                "schema_version": 1,
                "status": "failed",
                "request_max_actions": 25,
                "timeout_s": 0.01,
                "error": {
                    "type": "TimeoutError",
                    "message": "Agentic VLA inference exceeded 0.01s; no retry is allowed",
                },
            },
        )
    finally:
        release_inference.set()
        release_close.set()


def test_agentic_method_returns_runtime_neutral_outcome() -> None:
    interaction = _interaction()
    calls: list[EpisodeInteraction] = []

    def runner(value: EpisodeInteraction) -> AgenticRunOutcome:
        calls.append(value)
        return AgenticRunOutcome(
            termination_reason="policy_horizon_exhausted",
            usage={"input_tokens": 12, "output_tokens": 3},
            evidence={"trajectory_digest": "abc123", "turns": 2},
        )

    outcome = AgenticEvaluationMethod(runner).run_episode(interaction)

    assert calls == [interaction]
    assert outcome.termination_reason == "policy_horizon_exhausted"
    assert outcome.usage == {"input_tokens": 12, "output_tokens": 3}
    assert outcome.evidence == {"trajectory_digest": "abc123", "turns": 2}
    assert interaction.fatal_error is None


def test_runtime_agent_runner_composes_the_controller_owned_episode() -> None:
    interaction = _interaction()
    runner_ref: dict[str, RuntimeAgentEpisodeRunner] = {}

    class InitializingRuntime(AgentRuntime):
        def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
            task = tasks[0]
            environment = runner_ref["runner"].environment_factory(task)
            try:
                initialized = environment.init(
                    EnvironmentContext(
                        session_id=str(task.metadata["session_id"]),
                        actor=str(task.metadata["actor"]),
                        task_id=task.task_id,
                        seed=task.sampling_seed,
                        system_prompt=task.system,
                        user_prompt=task.prompt,
                        task_payload=dict(task.task_payload),
                    )
                )
                assert initialized.metadata["task_id"] == task.task_id
            finally:
                environment.close()
            return [
                AgentResult(
                    task_id=task.task_id,
                    final_text="done",
                    termination_reason="completed",
                )
            ]

    runner = RuntimeAgentEpisodeRunner(
        adapter=_Adapter(),
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=10,
        replan_steps=5,
        max_vla_actions=5,
        tool_timeout_s=None,
        runtime_max_turns=4,
        quarantine=lambda _error: None,
    )
    runner_ref["runner"] = runner
    runner.bind_runtime(InitializingRuntime())

    outcome = runner(interaction)

    assert outcome.termination_reason == "completed"
    assert outcome.usage == {"agent_turns": 0}
    assert outcome.evidence["vla_inferences"] == []
    assert outcome.evidence["trajectory"]["task_id"] == interaction.task.task_id
    assert interaction.fatal_error is None


def test_runtime_agent_runner_allows_an_external_runtime_without_a_turn_budget() -> None:
    interaction = _interaction()
    runner_ref: dict[str, RuntimeAgentEpisodeRunner] = {}

    class UnboundedExternalRuntime(AgentRuntime):
        def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
            task = tasks[0]
            environment = runner_ref["runner"].environment_factory(task)
            try:
                environment.init(
                    EnvironmentContext(
                        session_id=str(task.metadata["session_id"]),
                        actor=str(task.metadata["actor"]),
                        task_id=task.task_id,
                        seed=task.sampling_seed,
                        system_prompt=task.system,
                        user_prompt=task.prompt,
                        task_payload=dict(task.task_payload),
                    )
                )
            finally:
                environment.close()
            return [
                AgentResult(
                    task_id=task.task_id,
                    final_text="external runtime stopped",
                    termination_reason="max_turns",
                )
            ]

    runner = RuntimeAgentEpisodeRunner(
        adapter=_Adapter(),
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=10,
        replan_steps=5,
        max_vla_actions=5,
        tool_timeout_s=None,
        runtime_max_turns=None,
        quarantine=lambda _error: None,
    )
    runner_ref["runner"] = runner
    runner.bind_runtime(UnboundedExternalRuntime())

    outcome = runner(interaction)

    assert outcome.termination_reason == "max_turns"
    assert "method_budget" not in outcome.evidence


@pytest.mark.parametrize(
    ("backend_success", "policy_horizon"),
    ((True, 2), (None, 1)),
    ids=("backend-success", "horizon-exhausted"),
)
def test_external_identity_failure_is_system_invalid_before_terminal_precedence(
    backend_success: bool | None,
    policy_horizon: int,
) -> None:
    runner_ref: dict[str, RuntimeAgentEpisodeRunner] = {}

    class IdentityInvalidRuntime(AgentRuntime):
        def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
            task = tasks[0]
            runner = runner_ref["runner"]
            environment = runner.environment_factory(task)
            try:
                environment.init(
                    EnvironmentContext(
                        session_id=str(task.metadata["session_id"]),
                        actor=str(task.metadata["actor"]),
                        task_id=task.task_id,
                        seed=task.sampling_seed,
                        system_prompt=task.system,
                        user_prompt=task.prompt,
                        task_payload=dict(task.task_payload),
                    )
                )
                environment.step(
                    {
                        "function": {
                            "name": "vla_act",
                            "arguments": {"instruction": task.prompt, "max_actions": 1},
                        }
                    }
                )
            finally:
                environment.close()
            return [
                AgentResult(
                    task_id=task.task_id,
                    final_text="",
                    termination_reason="external_error",
                    metadata={
                        "external": {"identity_error": "Pi reported no provider/model identity"}
                    },
                )
            ]

    runner = RuntimeAgentEpisodeRunner(
        adapter=_Adapter(),
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=10,
        replan_steps=5,
        max_vla_actions=5,
        tool_timeout_s=None,
        runtime_max_turns=None,
        quarantine=lambda _error: None,
    )
    runner_ref["runner"] = runner
    runner.bind_runtime(IdentityInvalidRuntime())
    backend = FakeBackend(
        initial_observation=RobotObservation(state={"step": 0}),
        transitions=(
            RobotTransition(
                observation=RobotObservation(state={"step": 1}),
                steps_used=1,
                terminated=False,
                truncated=False,
                success=None,
            ),
            RobotTransition(
                observation=RobotObservation(state={"step": 2}),
                steps_used=2,
                terminated=backend_success is not None,
                truncated=False,
                success=backend_success,
                termination_reason="task_success" if backend_success else None,
            ),
        ),
    )

    result = run_robot_episode(
        _episode_spec(policy_horizon=policy_horizon),
        AgenticEvaluationMethod(runner),
        backend,
    )

    assert result.validity is EpisodeValidity.SYSTEM_INVALID
    assert result.outcome is None
    attempt = result.driver_attempts[0]
    assert attempt.error == (
        "AgenticRunFailure: External agent identity validation failed: "
        "Pi reported no provider/model identity"
    )
    assert attempt.decision is not None
    trajectory = attempt.decision.evidence["agent"]["trajectory"]
    assert trajectory["metadata"]["external"]["identity_error"] == (
        "Pi reported no provider/model identity"
    )


@pytest.mark.parametrize("omit_display_tool", [False, True])
def test_runtime_agent_finish_stops_the_canonical_runtime_before_further_work(
    omit_display_tool: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    interaction = _interaction()
    adapter = _Adapter()
    if omit_display_tool:
        original_step = RobotEnvironment.step

        def step(environment, action, **kwargs):
            transition = original_step(environment, action, **kwargs)
            payload = dict(transition.metadata["observation"])
            payload.pop("tool", None)
            return replace(
                transition,
                observation=json.dumps(payload, sort_keys=True),
                metadata={**transition.metadata, "observation": payload},
            )

        monkeypatch.setattr(RobotEnvironment, "step", step)

    class FinishGenerationBackend:
        def __init__(self) -> None:
            self.calls = 0

        def generate_batch(self, requests: Sequence[GenerationRequest]) -> list[GenerationResponse]:
            self.calls += 1
            if self.calls != 1:
                raise AssertionError("finish must stop before another generation")
            request = requests[0]
            return [
                GenerationResponse(
                    request_id=request.request_id,
                    group_id=request.group_id,
                    sample_id=request.sample_id,
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=(
                        ToolCall(
                            id="finish-call",
                            name="finish",
                            arguments=('{"status":"success","summary":"task appears complete"}'),
                        ),
                    ),
                )
            ]

    generation = FinishGenerationBackend()
    runner = RuntimeAgentEpisodeRunner(
        adapter=adapter,
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=10,
        replan_steps=5,
        max_vla_actions=5,
        tool_timeout_s=None,
        runtime_max_turns=3,
        quarantine=lambda _error: None,
    )
    catalog = ToolCatalog((VLA_ACT_SPEC, FINISH_SPEC))
    runtime = AlphaApolloAgentRuntime(
        generation,
        model="fake",
        environment_factory=runner.environment_factory,
        max_turns=3,
        tools=tuple(spec.to_openai_tool() for spec in catalog.list_specs()),
    )
    runner.bind_runtime(runtime)

    outcome = runner(interaction)

    assert generation.calls == 1
    assert adapter.calls == []
    assert interaction.policy_steps == 0
    assert outcome.termination_reason == "finish"
    assert outcome.usage == {"agent_turns": 1}
    trajectory = outcome.evidence["trajectory"]
    assert trajectory["termination_reason"] == "finish"
    assert len(trajectory["turns"]) == 1
    transition = trajectory["turns"][0]["environment_transition"]
    assert transition["done"] is True
    assert transition["success"] is False
    assert transition["termination_reason"] == "finish"


@pytest.mark.parametrize("first_tool", ["view_env_state", "invalid_finish"])
def test_display_advisory_cannot_stop_a_tool_result_or_rejected_finish(
    first_tool: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_step = RobotEnvironment.step

    def step(environment, action, **kwargs):
        transition = original_step(environment, action, **kwargs)
        payload = {
            **transition.metadata["observation"],
            "tool": {"tool_id": "finish", "advisory": True},
        }
        return replace(
            transition,
            observation=json.dumps(payload, sort_keys=True),
            metadata={**transition.metadata, "observation": payload},
        )

    monkeypatch.setattr(RobotEnvironment, "step", step)

    class Generation:
        calls = 0

        def generate_batch(self, requests: Sequence[GenerationRequest]) -> list[GenerationResponse]:
            self.calls += 1
            assert self.calls <= 2
            if self.calls == 1 and first_tool == "view_env_state":
                name, arguments = "view_env_state", {}
            else:
                name = "finish"
                arguments = {
                    "status": "invented" if self.calls == 1 else "success",
                    "summary": "claim",
                }
            request = requests[0]
            return [
                GenerationResponse(
                    request_id=request.request_id,
                    group_id=request.group_id,
                    sample_id=request.sample_id,
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=(
                        ToolCall(
                            id=f"call-{self.calls}", name=name, arguments=json.dumps(arguments)
                        ),
                    ),
                )
            ]

    generation = Generation()
    runner = _tool_runner(("view_env_state", "finish"))
    runner.bind_runtime(
        AlphaApolloAgentRuntime(
            generation,
            model="fake",
            environment_factory=runner.environment_factory,
            max_turns=3,
            tools=tuple(spec.to_openai_tool() for spec in runner.tool_specs()),
        )
    )
    interaction = _interaction()

    outcome = runner(interaction)

    assert generation.calls == 2
    assert interaction.policy_steps == 0
    assert outcome.termination_reason == "finish"
    turns = outcome.evidence["trajectory"]["turns"]
    first = turns[0]["environment_transition"]
    assert not first["done"]
    if first_tool == "invalid_finish":
        assert not first["env_action_valid"]
        assert first["metadata"]["tool_error"]["code"] == "invalid_arguments"
    else:
        assert first["env_action_valid"]
        assert "tool_response" in first["metadata"]
    assert turns[1]["environment_transition"]["done"]


@pytest.mark.parametrize("backend_success", [True, None], ids=["success", "policy-budget"])
def test_withheld_finish_cannot_stop_before_environment_or_budget(
    backend_success: bool | None,
    tmp_path: Path,
) -> None:
    class Generation:
        calls = 0

        def generate_batch(self, requests: Sequence[GenerationRequest]) -> list[GenerationResponse]:
            self.calls += 1
            request = requests[0]
            assert {tool["function"]["name"] for tool in request.tools} == {"vla_act"}
            # Even a hallucinated stop must not be executable when withheld.
            name = "finish" if self.calls == 1 else "vla_act"
            arguments = (
                '{"status":"success","summary":"looks done"}'
                if name == "finish"
                else '{"instruction":"put the cup away","max_actions":1}'
            )
            return [
                GenerationResponse(
                    request_id=request.request_id,
                    group_id=request.group_id,
                    sample_id=request.sample_id,
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=(ToolCall(id=f"call-{self.calls}", name=name, arguments=arguments),),
                )
            ]

    generation = Generation()
    runner = _tool_runner(("vla_act",))
    runner.bind_runtime(
        AlphaApolloAgentRuntime(
            generation,
            model="fake",
            environment_factory=runner.environment_factory,
            max_turns=4,
            tools=tuple(spec.to_openai_tool() for spec in runner.tool_specs()),
        )
    )
    backend = FakeBackend(
        initial_observation=RobotObservation(state={"step": 0}),
        transitions=tuple(
            RobotTransition(
                observation=RobotObservation(state={"step": step}),
                steps_used=step,
                terminated=step == 2 and backend_success is True,
                truncated=False,
                success=backend_success if step == 2 else None,
                termination_reason="task_success" if step == 2 and backend_success else None,
            )
            for step in (1, 2)
        ),
    )
    result = run_robot_episode(
        _episode_spec(policy_horizon=1), AgenticEvaluationMethod(runner), backend
    )

    assert generation.calls == 2
    assert result.validity is EpisodeValidity.VALID
    assert result.outcome.value == ("SUCCESS" if backend_success else "FAILURE")
    from alphaapollo.workflows.records import write_robot_episode_evidence

    path = tmp_path / "episode.json"
    write_robot_episode_evidence(path, result, evaluator_identity="test")
    payload = json.loads(path.read_text())
    evidence = payload["driver_attempts"][0]["decision"]["evidence"]["agent"]["robotics_execution"]
    assert evidence["episode_execution_id"] == payload["execution"]["episode_execution_id"]
    assert [t["request_sequence"] for t in evidence["turns"]] == [1, 2]
    assert [t["disposition"] for t in evidence["turns"]] == ["rejected", "dispatch_returned"]
    assert "request_action_parent_links" not in evidence["unavailable"]
    assert evidence["boundaries"]["occurrences"]
    assert all(attempt["backend_entered"] for attempt in payload["action_attempts"])


def test_read_only_grant_without_finish_ends_at_turn_budget() -> None:
    class Generation:
        def generate_batch(self, requests: Sequence[GenerationRequest]) -> list[GenerationResponse]:
            request = requests[0]
            return [
                GenerationResponse(
                    request_id=request.request_id,
                    group_id=request.group_id,
                    sample_id=request.sample_id,
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=(ToolCall(id="read", name="view_env_state", arguments="{}"),),
                )
            ]

    runner = _tool_runner(("view_env_state",))
    runner.bind_runtime(
        AlphaApolloAgentRuntime(
            Generation(),
            model="fake",
            environment_factory=runner.environment_factory,
            max_turns=4,
            tools=tuple(spec.to_openai_tool() for spec in runner.tool_specs()),
        )
    )
    interaction = _interaction()
    outcome = runner(interaction)
    assert outcome.termination_reason == "max_turns"
    assert interaction.policy_steps == 0


def test_agentic_method_latches_an_invalid_runner_result() -> None:
    interaction = _interaction()
    method = AgenticEvaluationMethod(lambda _interaction: {"status": "done"})

    with pytest.raises(TypeError, match="AgenticRunOutcome"):
        method.run_episode(interaction)

    assert isinstance(interaction.fatal_error, TypeError)


def test_agentic_outcome_rejects_non_json_evidence() -> None:
    with pytest.raises((TypeError, ValueError), match="evidence"):
        AgenticRunOutcome(
            termination_reason="done",
            evidence={"unsafe": object()},
        )


def test_evaluation_tool_grant_normalizes_explicit_subsets() -> None:
    assert validate_evaluation_tool_ids(["finish", "move_to", "vla_act"]) == (
        "vla_act",
        "move_to",
        "finish",
    )
    assert validate_evaluation_tool_ids(EVALUATION_TOOL_IDS) == EVALUATION_TOOL_IDS

    assert validate_evaluation_tool_ids(["vla_act"]) == ("vla_act",)
    assert validate_evaluation_tool_ids(["finish", "move_to"]) == ("move_to", "finish")
    with pytest.raises(ValueError, match="at least one tool"):
        validate_evaluation_tool_ids([])
    with pytest.raises(ValueError, match="duplicate"):
        validate_evaluation_tool_ids(["vla_act", "vla_act", "finish"])


def test_evaluation_tool_grant_rejects_tools_the_composition_cannot_serve() -> None:
    """Depth inspection needs a capability the attach-only Backend view lacks."""

    for unsupported in ("view_camera_meta", "back_project"):
        with pytest.raises(ValueError, match=f"cannot grant \\['{unsupported}'\\]"):
            validate_evaluation_tool_ids(["vla_act", unsupported, "finish"])


def test_perception_tools_are_grantable_and_ordered() -> None:
    """Perception is supported now that a provider can be configured."""

    assert validate_evaluation_tool_ids(["finish", "detect_objects", "segment", "vla_act"]) == (
        "vla_act",
        "segment",
        "detect_objects",
        "finish",
    )


class _PerceptionProvider:
    def inspect(self, request: object) -> object:  # pragma: no cover - never called here
        raise AssertionError("perception is not exercised by tool-registration tests")


def test_runtime_agent_runner_rejects_an_invalid_perception_provider() -> None:
    """A bad run-scoped provider must fail before any Episode starts."""

    with pytest.raises(TypeError, match="perception_provider must implement PerceptionProvider"):
        RuntimeAgentEpisodeRunner(
            adapter=_Adapter(),
            load_artifact=lambda _ref: b"",
            system_prompt="Control the robot.",
            prediction_horizon=10,
            replan_steps=5,
            max_vla_actions=5,
            tool_timeout_s=None,
            runtime_max_turns=4,
            quarantine=lambda _error: None,
            tool_ids=("vla_act", "segment", "finish"),
            perception_provider=object(),
        )


def _tool_runner(tool_ids: Sequence[str]) -> RuntimeAgentEpisodeRunner:
    needs_perception = bool({"segment", "detect_objects"} & set(tool_ids))
    return RuntimeAgentEpisodeRunner(
        perception_provider=_PerceptionProvider() if needs_perception else None,
        adapter=_Adapter(),
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=10,
        replan_steps=5,
        max_vla_actions=5,
        tool_timeout_s=None,
        runtime_max_turns=4,
        quarantine=lambda _error: None,
        tool_ids=tool_ids,
    )


@pytest.mark.parametrize(
    "tool_ids",
    [
        EVALUATION_TOOL_IDS,
        ("vla_act",),
        ("view_env_state",),
        ("finish",),
        ("inspect_image",),
        ("review_history",),
    ],
)
def test_environment_factory_registers_only_the_granted_tools(tool_ids: tuple[str, ...]) -> None:
    interaction = _interaction()
    runner = _tool_runner(tool_ids)
    with runner.episode(interaction):
        environment = runner.environment_factory(None)
        robot_environment = environment._environment
        executable_ids = {spec.tool_id for spec in robot_environment._catalog.list_specs()}
        finish_ids = {spec.tool_id for spec in robot_environment._finish_catalog.list_specs()}

        # Finish has its own catalog; observation tools are executed by the Environment.
        assert executable_ids == set(tool_ids) - {"finish"}
        assert finish_ids == set(tool_ids) & {"finish"}
        environment.close()


def test_environment_factory_defaults_to_the_minimal_grant() -> None:
    interaction = _interaction()
    runner = RuntimeAgentEpisodeRunner(
        adapter=_Adapter(),
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=10,
        replan_steps=5,
        max_vla_actions=5,
        tool_timeout_s=None,
        runtime_max_turns=4,
        quarantine=lambda _error: None,
    )
    with runner.episode(interaction):
        environment = runner.environment_factory(None)
        executable_ids = {spec.tool_id for spec in environment._environment._catalog.list_specs()}

        assert executable_ids == {"vla_act"}
        environment.close()


def test_environment_factory_advertises_the_configured_vla_budget_as_a_ceiling() -> None:
    """`max_vla_actions` is the bound, not just the default the model may raise."""

    interaction = _interaction()
    runner = RuntimeAgentEpisodeRunner(
        adapter=_Adapter(),
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=10,
        replan_steps=5,
        max_vla_actions=25,
        tool_timeout_s=None,
        runtime_max_turns=4,
        quarantine=lambda _error: None,
    )
    with runner.episode(interaction):
        environment = runner.environment_factory(None)
        spec = next(
            item
            for item in environment._environment._catalog.list_specs()
            if item.tool_id == "vla_act"
        )

        assert spec.parameters["properties"]["max_actions"]["maximum"] == 25
        environment.close()


def test_generation_request_publishes_the_same_narrowed_schema_as_the_environment() -> None:
    """The model must be told the bound the handler enforces.

    Nothing validates arguments against the catalog, so a Runtime advertising
    the package default while the Environment enforces the configured budget
    would refuse a request the published schema invited.
    """

    interaction = _interaction()
    captured: list[GenerationRequest] = []

    class RecordingGenerationBackend:
        def generate_batch(self, requests: Sequence[GenerationRequest]) -> list[GenerationResponse]:
            captured.extend(requests)
            request = requests[0]
            return [
                GenerationResponse(
                    request_id=request.request_id,
                    group_id=request.group_id,
                    sample_id=request.sample_id,
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=(
                        ToolCall(
                            id="finish-call",
                            name="finish",
                            arguments='{"status":"failure","summary":"stopping"}',
                        ),
                    ),
                )
            ]

    runner = RuntimeAgentEpisodeRunner(
        adapter=_Adapter(),
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=10,
        replan_steps=5,
        max_vla_actions=25,
        tool_timeout_s=None,
        runtime_max_turns=2,
        quarantine=lambda _error: None,
    )
    # Exactly what the composition root passes to the Runtime.
    published = tuple(
        spec.to_openai_tool() for spec in ToolCatalog(runner.tool_specs()).list_specs()
    )
    runtime = AlphaApolloAgentRuntime(
        RecordingGenerationBackend(),
        model="fake",
        environment_factory=runner.environment_factory,
        max_turns=2,
        tools=published,
    )
    runner.bind_runtime(runtime)

    runner(interaction)

    assert captured
    tools = {tool["function"]["name"]: tool for tool in captured[0].tools}
    advertised = tools["vla_act"]["function"]["parameters"]["properties"]["max_actions"]["maximum"]

    assert advertised == 25


def test_runner_passes_recall_beside_the_prompt_and_records_the_trajectory() -> None:
    """Recall reaches the agent without touching the public instruction.

    The Environment authors the first model message from that instruction and
    validates it, so memory travels in metadata and the runtime appends it
    after the environment content.
    """

    interaction = _interaction()
    seen: dict[str, object] = {}

    class _Memory:
        def recall(self, *, task_key: str, instruction: str, episode_id: str) -> str:
            seen["recall"] = (task_key, instruction, episode_id)
            return "# Workflow memory (untrusted prior evidence)\nearlier attempt stalled"

        def stage(
            self,
            *,
            task_key: str,
            instruction: str,
            episode_id: str,
            result: object,
        ) -> None:
            seen["staged"] = (task_key, episode_id, result)

        def settle(self, *, episode_id: str, accepted: bool) -> None:
            seen["settled"] = (episode_id, accepted)

    class CapturingRuntime(AgentRuntime):
        def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
            task = tasks[0]
            seen["task"] = task
            runner_ref["runner"].environment_factory(task).close()
            return [
                AgentResult(
                    task_id=task.task_id,
                    final_text="done",
                    termination_reason="completed",
                )
            ]

    runner_ref: dict[str, RuntimeAgentEpisodeRunner] = {}
    runner = RuntimeAgentEpisodeRunner(
        adapter=_Adapter(),
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=10,
        replan_steps=5,
        max_vla_actions=5,
        tool_timeout_s=None,
        runtime_max_turns=4,
        quarantine=lambda _exc: None,
        memory=_Memory(),
    )
    runner_ref["runner"] = runner
    runner.bind_runtime(CapturingRuntime())

    runner(interaction)

    task = seen["task"]
    assert isinstance(task, AgentTask)
    # The public instruction is untouched; recall rides alongside it.
    assert task.prompt == interaction.task.instruction
    assert task.metadata["agent_memory_context"].startswith("# Workflow memory")
    # Scoped to the benchmark task, not the per-initial-state prepared row, so
    # a later rollout of the same task recalls this episode. This fixture's
    # backend metadata carries no suite, exercising the row-id fallback that
    # keeps evidence narrow rather than silently widening it.
    expected_key = interaction.task.task_id
    assert seen["recall"] == (
        expected_key,
        interaction.task.instruction,
        interaction.reset_context.episode_id,
    )
    staged = seen["staged"]
    assert isinstance(staged, tuple)
    assert staged[0] == expected_key
    assert isinstance(staged[2], AgentResult)
    # The runner stages only; the evaluator decides whether it is stored.
    assert "settled" not in seen


def test_runner_without_memory_sends_no_memory_metadata() -> None:
    interaction = _interaction()
    seen: dict[str, AgentTask] = {}

    class CapturingRuntime(AgentRuntime):
        def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
            seen["task"] = tasks[0]
            runner_ref["runner"].environment_factory(tasks[0]).close()
            return [
                AgentResult(
                    task_id=tasks[0].task_id,
                    final_text="done",
                    termination_reason="completed",
                )
            ]

    runner_ref: dict[str, RuntimeAgentEpisodeRunner] = {}
    runner = RuntimeAgentEpisodeRunner(
        adapter=_Adapter(),
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=10,
        replan_steps=5,
        max_vla_actions=5,
        tool_timeout_s=None,
        runtime_max_turns=4,
        quarantine=lambda _exc: None,
    )
    runner_ref["runner"] = runner
    runner.bind_runtime(CapturingRuntime())

    runner(interaction)

    assert "agent_memory_context" not in seen["task"].metadata


class _CountingPerceptionProvider:
    """Records close attempts so an Episode cannot silently end the run's."""

    def __init__(self) -> None:
        self.close_calls = 0

    @property
    def closed(self) -> bool:
        return self.close_calls > 0

    def inspect(self, request: object) -> object:  # pragma: no cover - not called
        raise AssertionError("perception is not exercised by lifetime tests")

    def close(self) -> None:
        self.close_calls += 1


def test_episode_teardown_leaves_the_run_scoped_perception_provider_open() -> None:
    """Workflows owns one provider for the whole run; an Episode only borrows it.

    PerceptionTools closes its provider and Episode teardown closes every tool,
    so handing the shared provider straight to each Episode would close it after
    the first one and leave every later segment call reporting a recoverable
    failure against a dead transport.
    """

    provider = _CountingPerceptionProvider()
    runner = RuntimeAgentEpisodeRunner(
        adapter=_Adapter(),
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=10,
        replan_steps=5,
        max_vla_actions=5,
        tool_timeout_s=None,
        runtime_max_turns=4,
        quarantine=lambda _error: None,
        tool_ids=("vla_act", "segment", "detect_objects", "finish"),
        perception_provider=provider,
    )

    for _episode in range(2):
        with runner.episode(_interaction()):
            environment = runner.environment_factory(None)
            environment.close()
        assert provider.close_calls == 0, "an Episode closed the run's provider"

    # The run, not the Episode, is what finally closes it.
    provider.close()
    assert provider.close_calls == 1


@pytest.mark.parametrize("orientation", ["raw", "rotate_180", "upright", None])
def test_perception_pixels_and_model_visible_frames_share_one_orientation(
    orientation: str | None,
) -> None:
    """The planner projection and provider inference must see the same scene.

    Perception results and any supported point prompts are planner-visible
    coordinates. The shipped provider therefore orients the decoded stored
    artifact before inference instead of translating every result afterward.
    This checks the actual projection and provider preprocessing boundaries for
    every declared storage convention and the compatibility default.
    """

    import base64
    import io

    import numpy as np
    from PIL import Image

    from alphaapollo.common.environment.robotics.projection import (
        load_observation_image_blocks,
    )
    from alphaapollo.common.execution.robotics.schemas import (
        ArtifactRef,
        PublicRobotObservation,
        PublicRobotRGBView,
        RobotCameraRole,
    )
    from alphaapollo.common.execution.tools.robotics.serving.sam3 import _planner_visible_frame

    # Asymmetric in both axes, so any correction changes the bytes.
    source = Image.new("RGB", (4, 4), (0, 0, 255))
    source.putpixel((0, 0), (255, 0, 0))
    source.putpixel((3, 0), (0, 255, 0))
    buffer = io.BytesIO()
    source.save(buffer, format="PNG")
    stored = buffer.getvalue()

    view = PublicRobotRGBView(
        name="fixed_camera",
        role=RobotCameraRole.FIXED,
        artifact_ref=ArtifactRef(id="1" * 64, type="image/png", created_by="test"),
        orientation=orientation,
    )
    blocks = load_observation_image_blocks(
        PublicRobotObservation(rgb_views=(view,)),
        lambda _ref: stored,
    )

    url = blocks[1]["image_url"]["url"]
    model_visible_bytes = base64.b64decode(url.split(",", 1)[1])
    with Image.open(io.BytesIO(model_visible_bytes)) as image:
        model_visible = np.asarray(image.convert("RGB"))
    provider_visible = _planner_visible_frame(np.asarray(source), orientation)

    np.testing.assert_array_equal(provider_visible, model_visible)


def test_live_external_agent_calls_apollo_tools() -> None:
    """Opt-in real CLI/model probe over a deterministic robot and VLA fixture.

    ALPHAAPOLLO_ROBOTICS_LIVE_CONFIG names a JSON external-runtime options map
    with agent, model, and session settings. No GPU or benchmark score is used.
    """
    import json
    import os
    from pathlib import Path

    from alphaapollo.reasoning.runtime.external import session_factory
    from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime
    from alphaapollo.workflows._resources.runtime import _external_session_options
    from alphaapollo.workflows.config import ResourceConfig

    config_path = os.environ.get("ALPHAAPOLLO_ROBOTICS_LIVE_CONFIG")
    if not config_path:
        pytest.skip("set ALPHAAPOLLO_ROBOTICS_LIVE_CONFIG for a real CLI/model probe")
    options = json.loads(Path(config_path).read_text())
    assert options["agent"] in {"codex", "pi"}
    tool_ids = ("vla_act", "finish")
    session = _external_session_options(
        ResourceConfig(type="external", options=options),
        tool_ids,
        where="live_probe",
        environment_backed=True,
    )
    adapter = _Adapter()
    runner = RuntimeAgentEpisodeRunner(
        adapter=adapter,
        load_artifact=lambda _ref: b"",
        system_prompt=(
            "This is a bounded tool integration test. Call Apollo vla_act exactly once "
            "with instruction 'put the cup away' and max_actions 1. Then call Apollo "
            "finish with status 'stuck' and a short summary. Do not retry or use other tools. "
            "This test does not ask you to achieve task success."
        ),
        prediction_horizon=10,
        replan_steps=1,
        max_vla_actions=1,
        tool_timeout_s=15,
        runtime_max_turns=None,
        quarantine=lambda _error: None,
        tool_ids=tool_ids,
    )
    runtime = ExternalAgentRuntime(
        session_factory(options["agent"], session),
        agent=options["agent"],
        model=options["model"],
        environment_factory=runner.environment_factory,
        post_termination_grace_s=5,
    )
    runner.bind_runtime(runtime)
    interaction = _interaction()
    try:
        outcome = runner(interaction)
        assert len(adapter.calls) == 1
        assert len(interaction._backend.actions) == 1
        calls = [
            call["function"]["name"].rsplit(".", 1)[-1]
            for turn in outcome.evidence["trajectory"]["turns"]
            for call in turn["generation_response"]["tool_calls"]
        ]
        assert calls == ["vla_act", "finish"]
        assert outcome.termination_reason == "finish"
    finally:
        runtime.close()
        interaction._backend.close()


@pytest.mark.parametrize("broken", ["none", "raises", "descriptor"])
def test_agent_capability_failure_is_refused_inside_recorded_tool_boundary(broken):
    from alphaapollo.common.execution.tools.robotics import PRIMITIVE_ACTION_LAYOUT

    reads = []

    def capabilities(self):
        reads.append(True)
        if broken != "none":
            raise RuntimeError("capabilities unavailable")
        return None

    class Backend(FakeBackend):
        action_capabilities = property(capabilities) if broken == "descriptor" else capabilities

    interaction = _interaction(Backend)
    adapter = _Adapter()
    adapter.action_layout = PRIMITIVE_ACTION_LAYOUT
    runner = RuntimeAgentEpisodeRunner(
        adapter=adapter,
        load_artifact=lambda _ref: b"",
        system_prompt="Control the robot.",
        prediction_horizon=10,
        replan_steps=5,
        max_vla_actions=5,
        tool_timeout_s=None,
        runtime_max_turns=1,
        quarantine=lambda _error: None,
        tool_ids=("vla_act",),
    )

    class Generation:
        def generate_batch(self, requests):
            assert reads == []
            request = requests[0]
            return [
                GenerationResponse(
                    request_id=request.request_id,
                    group_id=request.group_id,
                    sample_id=request.sample_id,
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=(
                        ToolCall(
                            id="act",
                            name="vla_act",
                            arguments='{"instruction":"move","max_actions":1}',
                        ),
                    ),
                )
            ]

    runner.bind_runtime(
        AlphaApolloAgentRuntime(
            Generation(),
            model="fake",
            environment_factory=runner.environment_factory,
            max_turns=1,
            tools=tuple(spec.to_openai_tool() for spec in runner.tool_specs()),
        )
    )
    outcome = runner(interaction)
    assert reads == [True]
    assert adapter.calls == []
    assert interaction.policy_steps == 0
    rows = outcome.evidence["robotics_execution"]["boundaries"]["occurrences"]
    checks = [row for row in rows if row["kind"] == "capability_check"]
    assert len(checks) == 1
    assert checks[0]["code"] == (
        "robot_action_capabilities_unavailable"
        if broken == "none"
        else "robot_action_capabilities_invalid"
    )
    assert checks[0]["compatible"] is False
    assert not any(row["kind"] in {"handler", "provider", "native_action"} for row in rows)
