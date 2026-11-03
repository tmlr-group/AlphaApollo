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
    AgenticEvaluationMethod,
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


def _runtime_runner(**changes) -> RuntimeAgentEpisodeRunner:
    options = {
        "adapter": _Adapter(),
        "load_artifact": lambda _ref: b"",
        "system_prompt": "Control the robot.",
        "prediction_horizon": 10,
        "replan_steps": 5,
        "max_vla_actions": 5,
        "tool_timeout_s": None,
        "runtime_max_turns": 4,
        "quarantine": lambda _error: None,
    }
    options.update(changes)
    return RuntimeAgentEpisodeRunner(**options)


def _tool_response(request, tool_id, arguments, *, call_id):
    return [
        GenerationResponse(
            request_id=request.request_id,
            group_id=request.group_id,
            sample_id=request.sample_id,
            content="",
            finish_reason="tool_calls",
            tool_calls=(ToolCall(id=call_id, name=tool_id, arguments=arguments),),
        )
    ]


def _bind_generation(runner, generation, *, max_turns, tools=None):
    runner.bind_runtime(
        AlphaApolloAgentRuntime(
            generation,
            model="fake",
            environment_factory=runner.environment_factory,
            max_turns=max_turns,
            tools=tools
            if tools is not None
            else tuple(spec.to_openai_tool() for spec in runner.tool_specs()),
        )
    )


def _task_context(task):
    return EnvironmentContext(
        session_id=str(task.metadata["session_id"]),
        actor=str(task.metadata["actor"]),
        task_id=task.task_id,
        seed=task.sampling_seed,
        system_prompt=task.system,
        user_prompt=task.prompt,
        task_payload=dict(task.task_payload),
    )


class _CapturingRuntime(AgentRuntime):
    def __init__(self, runner):
        self.runner = runner
        self.tasks = []

    def run_batch(self, tasks):
        self.tasks.extend(tasks)
        task = tasks[0]
        self.runner.environment_factory(task).close()
        return [
            AgentResult(task_id=task.task_id, final_text="done", termination_reason="completed")
        ]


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


def _settling_backend(backend_success):
    return FakeBackend(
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


@pytest.mark.parametrize("chunk_length", [1, 3, 10])
@pytest.mark.parametrize("max_actions,remaining", [(100, 100), (2, 100), (100, 2)])
def test_partial_chunk_exposure_matches_returned_actions(chunk_length, max_actions, remaining):
    class PartialAdapter(_Adapter):
        allows_partial_chunks = True

        def infer(self, **kwargs):
            result = super().infer(**kwargs)
            return replace(result, actions=result.actions[:chunk_length])

    adapter = PartialAdapter()
    provider = AgenticVLAProvider(
        adapter=adapter,
        prediction_horizon=10,
        replan_steps=5,
        remaining_policy_steps=lambda: remaining,
    )
    result = provider.predict(_request(max_actions=max_actions))
    expected = min(chunk_length, 5, max_actions, remaining)
    assert len(adapter.calls) == 1
    assert len(result.actions) == expected
    assert result.metadata["replanning"]["exposed_action_count"] == expected
    assert provider.evidence[0]["exposed_action_count"] == expected
    assert provider.evidence[0]["native_action_count"] == chunk_length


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


@pytest.mark.parametrize("turn_budget,reason", [(4, "completed"), (None, "max_turns")])
def test_runtime_agent_runner_composes_the_controller_owned_episode(turn_budget, reason):
    interaction = _interaction()
    runner = _runtime_runner(runtime_max_turns=turn_budget)

    class InitializingRuntime(AgentRuntime):
        def run_batch(self, tasks):
            task = tasks[0]
            environment = runner.environment_factory(task)
            try:
                initialized = environment.init(_task_context(task))
                assert initialized.metadata["task_id"] == task.task_id
            finally:
                environment.close()
            return [AgentResult(task_id=task.task_id, final_text="done", termination_reason=reason)]

    runner.bind_runtime(InitializingRuntime())
    outcome = runner(interaction)
    assert outcome.termination_reason == reason
    assert outcome.usage == {"agent_turns": 0}
    assert outcome.evidence["vla_inferences"] == []
    assert outcome.evidence["trajectory"]["task_id"] == interaction.task.task_id
    assert interaction.fatal_error is None
    if turn_budget is None:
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
                environment.init(_task_context(task))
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

    runner = _runtime_runner(runtime_max_turns=None)
    runner_ref["runner"] = runner
    runner.bind_runtime(IdentityInvalidRuntime())
    backend = _settling_backend(backend_success)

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
            return _tool_response(
                request,
                "finish",
                '{"status":"success","summary":"task appears complete"}',
                call_id="finish-call",
            )

    generation = FinishGenerationBackend()
    runner = _runtime_runner(adapter=adapter, runtime_max_turns=3)
    catalog = ToolCatalog((VLA_ACT_SPEC, FINISH_SPEC))
    _bind_generation(
        runner,
        generation,
        max_turns=3,
        tools=tuple(spec.to_openai_tool() for spec in catalog.list_specs()),
    )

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
            return _tool_response(
                request, name, json.dumps(arguments), call_id=f"call-{self.calls}"
            )

    generation = Generation()
    runner = _runtime_runner(tool_ids=("view_env_state", "finish"))
    _bind_generation(runner, generation, max_turns=3)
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
            return _tool_response(request, name, arguments, call_id=f"call-{self.calls}")

    generation = Generation()
    runner = _runtime_runner(tool_ids=("vla_act",))
    _bind_generation(runner, generation, max_turns=4)
    backend = _settling_backend(backend_success)
    result = run_robot_episode(
        _episode_spec(policy_horizon=1), AgenticEvaluationMethod(runner), backend
    )

    assert generation.calls == 2
    assert result.validity is EpisodeValidity.VALID
    assert result.outcome.value == ("SUCCESS" if backend_success else "FAILURE")
    from alphaapollo.workflows._robotics.records import write_robot_episode_evidence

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
            return _tool_response(request, "view_env_state", "{}", call_id="read")

    runner = _runtime_runner(tool_ids=("view_env_state",))
    _bind_generation(runner, Generation(), max_turns=4)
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


def test_evaluation_explicit_geometry_grants_keep_defaults_narrow() -> None:
    runner = _runtime_runner(tool_ids=("view_camera_meta", "back_project", "vla_act"))
    assert {spec.tool_id for spec in runner.tool_specs()} == {
        "view_camera_meta",
        "back_project",
        "vla_act",
    }
    assert {spec.tool_id for spec in _runtime_runner().tool_specs()} == {"vla_act", "finish"}
    with pytest.raises(ValueError, match="cannot grant"):
        validate_evaluation_tool_ids(["check_task"])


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
            return _tool_response(
                request,
                "finish",
                '{"status":"failure","summary":"stopping"}',
                call_id="finish-call",
            )

    runner = _runtime_runner(max_vla_actions=25, runtime_max_turns=2)
    # Exactly what the composition root passes to the Runtime.
    published = tuple(
        spec.to_openai_tool() for spec in ToolCatalog(runner.tool_specs()).list_specs()
    )
    _bind_generation(runner, RecordingGenerationBackend(), max_turns=2, tools=published)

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

    runner = _runtime_runner(memory=_Memory())
    runtime = _CapturingRuntime(runner)
    runner.bind_runtime(runtime)

    runner(interaction)

    task = runtime.tasks[0]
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
    runner = _runtime_runner(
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
    runner = _runtime_runner(adapter=adapter, runtime_max_turns=1, tool_ids=("vla_act",))

    class Generation:
        def generate_batch(self, requests):
            assert reads == []
            request = requests[0]
            return _tool_response(
                request, "vla_act", '{"instruction":"move","max_actions":1}', call_id="act"
            )

    _bind_generation(runner, Generation(), max_turns=1)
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


@pytest.mark.parametrize("body_control", [False, True])
def test_reviewed_runner_binds_one_gate_to_all_motion_tools(monkeypatch, body_control):
    from alphaapollo.common.execution.tools import robotics as tool_module

    granted = ("control_arm", "vla_act", *(("control_body",) if body_control else ()))
    runner = _runtime_runner(tool_ids=granted, vla_review=True, max_vla_actions=15)
    assert {spec.tool_id for spec in runner.tool_specs()} == set(granted)
    bindings = []
    original = tool_module.build_robotics_tool_executors

    def capture(**kwargs):
        bindings.append(kwargs["overrides"])
        return original(**kwargs)

    monkeypatch.setattr(tool_module, "build_robotics_tool_executors", capture)
    interaction = _interaction()
    try:
        with runner.episode(interaction) as episode:
            episode.environment_factory(None)
        assert set(bindings[0]) == set(granted)
        assert len({id(handler) for handler in bindings[0].values()}) == 1
    finally:
        interaction._backend.close()


def test_geometry_tools_execute_through_the_shared_agent_episode():
    from alphaapollo.common.execution.robotics import RobotGroundedPoint
    from tests.common.environment.test_robot_projection import _png_bytes

    class GeometryBackend(FakeBackend):
        def __init__(self, **kwargs):
            kwargs["initial_observation"] = RobotObservation(
                state={"step": 0},
                artifact_refs=({"id": "frame", "type": "image/png"},),
                backend_metadata={
                    "artifact_roles": {"agentview_image": "frame"},
                    "cameras": {
                        "agentview_image": {
                            "width": 2,
                            "height": 2,
                            "intrinsics": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                            "extrinsics": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                        }
                    },
                },
            )
            super().__init__(**kwargs)

        def back_project(self, *, camera, pixel_x, pixel_y):
            assert self.steps_used == 0  # inspection did not advance physics
            return RobotGroundedPoint(camera, pixel_x, pixel_y, 2, 2, 0.5, (0.1, 0.2, 0.3), 0)

    class Generation:
        calls = 0

        def generate_batch(self, requests):
            request = requests[0]
            self.calls += 1
            text = json.dumps(request.messages)
            if self.calls == 2:
                assert "intrinsics" in text and "extrinsics" in text
            if self.calls == 3:
                assert "world_xyz" in text and "depth_m" in text
            names = ("view_camera_meta", "back_project", "vla_act", "view_env_state")
            arguments = (
                "{}",
                '{"pixel":{"x":0,"y":0}}',
                '{"instruction":"put the cup away","max_actions":1}',
                "{}",
            )
            return _tool_response(
                request, names[self.calls - 1], arguments[self.calls - 1], call_id=str(self.calls)
            )

    generation = Generation()
    runner = _runtime_runner(
        tool_ids=("view_camera_meta", "back_project", "vla_act", "view_env_state"),
        load_artifact=lambda ref: _png_bytes(),
    )
    _bind_generation(runner, generation, max_turns=4)
    interaction = _interaction(GeometryBackend)
    outcome = runner(interaction)
    assert generation.calls == 4
    assert outcome.termination_reason == "max_turns"
    assert interaction.policy_steps == 1


@pytest.mark.parametrize("trajectory", [None, {}, {"turns": None}, {"turns": [None]}])
def test_failure_without_a_readable_trajectory_keeps_its_original_evidence(trajectory):
    from alphaapollo.reasoning.robotics.methods.agentic import AgenticRunFailure

    failure = AgenticRunFailure("original failure", evidence={"trajectory": trajectory})
    assert str(failure) == "original failure"
    assert failure.evidence["trajectory"] == trajectory
    assert dict(failure.usage) == {}
