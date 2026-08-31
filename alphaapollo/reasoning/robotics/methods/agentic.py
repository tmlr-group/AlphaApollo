# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Runtime-neutral Agentic robotics evaluation method adapters."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from alphaapollo.common.artifacts.schemas import require_json_value
from alphaapollo.common.environment import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.common.environment.robotics import RobotEnvironment
from alphaapollo.common.environment.robotics.projection import format_observation
from alphaapollo.common.execution.robotics.schemas import PublicRobotObservation
from alphaapollo.reasoning.robotics.interaction import EpisodeInteraction

if TYPE_CHECKING:
    from alphaapollo.common.execution.tools.robotics.perception import PerceptionProvider
    from alphaapollo.common.execution.tools.robotics.vla import VLARequest, VLAResult

__all__ = [
    "EVALUATION_TOOL_IDS",
    "PERCEPTION_TOOL_IDS",
    "AgentEpisodeRunner",
    "AgenticEvaluationMethod",
    "AgenticRunFailure",
    "AgenticRunOutcome",
    "AgenticVLAProvider",
    "RuntimeAgentEpisodeRunner",
    "validate_evaluation_tool_ids",
]


_VLA_ACT_TOOL_ID = "vla_act"
_FINISH_TOOL_ID = "finish"
_VIEW_ENV_STATE_TOOL_ID = "view_env_state"
_PRIMITIVE_TOOL_IDS = ("set_gripper", "retreat", "move_to", "rotate_wrist")
_PERCEPTION_TOOL_IDS = ("segment", "detect_objects")
#: Exported so configuration can cross-check a grant against its provider.
PERCEPTION_TOOL_IDS = _PERCEPTION_TOOL_IDS

# The robotics tools an evaluation Agent may be granted.  ``vla_act`` and
# ``finish`` are mandatory: the run measures a policy, and the method needs a
# typed STOP.  The primitives and ``view_env_state`` need nothing beyond the
# public Episode the controller already hands out.  The perception tools need a
# provider, which is a method capability rather than a shared evaluation
# service -- Direct has no perception at all -- so it is configured on the
# Agent driver and granting these without it is a configuration error.
# ``view_camera_meta``/``back_project`` remain absent because they require an
# inspection capability the controller's attach-only Backend view does not
# expose.
EVALUATION_TOOL_IDS = (
    _VLA_ACT_TOOL_ID,
    *_PRIMITIVE_TOOL_IDS,
    _VIEW_ENV_STATE_TOOL_ID,
    *_PERCEPTION_TOOL_IDS,
    _FINISH_TOOL_ID,
)
_REQUIRED_TOOL_IDS = frozenset({_VLA_ACT_TOOL_ID, _FINISH_TOOL_ID})
# A runner built without an explicit grant keeps the minimal one, so widening
# the supported set never silently hands an Agent tools nobody asked for.
_DEFAULT_TOOL_IDS = (_VLA_ACT_TOOL_ID, _FINISH_TOOL_ID)


def validate_evaluation_tool_ids(tool_ids: Sequence[str]) -> tuple[str, ...]:
    """Return the ordered tool grant an evaluation Agent may actually reach."""

    if isinstance(tool_ids, (str, bytes)) or not isinstance(tool_ids, Sequence):
        raise TypeError("tool_ids must be a sequence of tool ids")
    selected = tuple(tool_ids)
    if any(not isinstance(item, str) or not item.strip() for item in selected):
        raise ValueError("tool_ids must contain non-empty strings")
    if len(set(selected)) != len(selected):
        raise ValueError("tool_ids contains duplicate entries")
    unsupported = sorted(set(selected) - set(EVALUATION_TOOL_IDS))
    if unsupported:
        raise ValueError(
            f"robotics evaluation cannot grant {unsupported}; supported tools are "
            f"{list(EVALUATION_TOOL_IDS)}"
        )
    missing = sorted(_REQUIRED_TOOL_IDS - set(selected))
    if missing:
        raise ValueError(f"robotics evaluation requires the tools {missing}")
    return tuple(id_ for id_ in EVALUATION_TOOL_IDS if id_ in set(selected))


def _without_point_prompt(spec: Any) -> Any:
    """Drop ``segment``'s optional point prompt from a published schema."""

    if spec.tool_id != "segment":
        return spec
    from alphaapollo.common.execution.tools.robotics._shared import thaw_json

    # A ToolSpec nests frozen mappings, which neither deepcopy nor json accept.
    parameters = thaw_json(spec.parameters)
    properties = parameters.get("properties")
    if not isinstance(properties, Mapping) or "point" not in properties:
        return spec
    parameters["properties"] = {
        name: value for name, value in properties.items() if name != "point"
    }
    return replace(spec, parameters=parameters)


class _DetachedPerceptionProvider:
    """Forward perception calls without owning the run-scoped transport.

    ``PerceptionTools.close()`` closes its provider, and Episode teardown
    closes every tool, so handing the shared provider to each Episode would
    close it after the first one and leave every later ``segment`` call
    reporting a recoverable tool failure against a dead transport. The run
    owns the real provider; an Episode only borrows it.
    """

    __slots__ = ("_provider",)

    def __init__(self, provider: PerceptionProvider) -> None:
        self._provider = provider

    def inspect(self, request: Any) -> Any:
        return self._provider.inspect(request)

    def close(self) -> None:
        """Detach only: ``RobotEvaluationResources`` closes the real provider."""

        return None


@runtime_checkable
class _PublicVLAAdapter(Protocol):
    def infer(
        self,
        *,
        observation: PublicRobotObservation,
        prompt: str,
    ) -> VLAResult: ...


@runtime_checkable
class AgentEpisodeRunner(Protocol):
    """Bridge from one interaction to one Agent trajectory."""

    def __call__(self, interaction: EpisodeInteraction) -> AgenticRunOutcome: ...


def _episode_task_key(task: Any, backend_metadata: Mapping[str, Any]) -> str:
    """Return the benchmark task identity shared by every rollout of a task.

    Mirrors the evaluator's ``task_uid`` (suite, task index, task name). Falls
    back to the prepared row id when a backend does not carry the fields, which
    scopes evidence to that row rather than silently widening it.
    """

    suite = backend_metadata.get("suite")
    task_index = backend_metadata.get("task_index")
    task_name = backend_metadata.get("task_name")
    if isinstance(suite, str) and suite and isinstance(task_index, int):
        name = task_name if isinstance(task_name, str) and task_name else "task"
        return f"{suite}:{task_index}:{name}"
    return str(task.task_id)


@runtime_checkable
class EpisodeMemory(Protocol):
    """Carry evidence between episodes of one task.

    Implemented in the Workflows layer, which owns the memory session; this
    layer only states what it needs and stays free of Workflow imports.
    ``recall`` returns the agent-facing context block for the episode about to
    run, empty when there is nothing to inject. ``task_key`` is the benchmark
    task the episodes are attempts at -- not the prepared row id, which
    changes with the initial state -- so a later rollout recalls an earlier
    one.

    Writing is two steps, because the runner is not the authority on whether an
    episode happened. ``stage`` offers a finished Agent trajectory and holds
    it; ``settle`` stores it only once the evaluator has accepted the Episode
    as valid and persisted it. An OpenPI outage, a backend protocol violation,
    or any other invalidation is infrastructure noise, not evidence about the
    task, and under ``cross_run`` a single stored one would steer every later
    run. Invalid episodes are also retried, so an unsettled stage is replaced
    rather than accumulated.

    No call may raise: a memory fault must not discard an evaluated episode.
    """

    def recall(self, *, task_key: str, instruction: str, episode_id: str) -> str: ...

    def stage(
        self,
        *,
        task_key: str,
        instruction: str,
        episode_id: str,
        result: object,
    ) -> None: ...

    def settle(self, *, episode_id: str, accepted: bool) -> None: ...


class AgenticRunFailure(RuntimeError):
    """Agent episode failure carrying the JSON evidence completed before it failed."""

    def __init__(self, message: str, *, evidence: Mapping[str, Any]) -> None:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("AgenticRunFailure message must be non-empty")
        self.evidence = MappingProxyType(
            _json_mapping(evidence, path="$.agentic_run_failure.evidence")
        )
        super().__init__(message.strip())


def _non_negative_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive_int(value: object, *, name: str) -> int:
    normalized = _non_negative_int(value, name=name)
    if normalized == 0:
        raise ValueError(f"{name} must be positive")
    return normalized


def _json_mapping(value: Mapping[str, Any], *, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping")
    copied = deepcopy(dict(value))
    require_json_value(copied, path=path)
    return copied


@dataclass(frozen=True, slots=True)
class AgenticRunOutcome:
    """Reasoning-independent result of one injected Agent episode runner."""

    termination_reason: str
    usage: Mapping[str, int] = field(default_factory=dict)
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.termination_reason, str) or not self.termination_reason.strip():
            raise ValueError("termination_reason must be a non-empty string")
        if not isinstance(self.usage, Mapping):
            raise TypeError("usage must be a mapping")
        usage: dict[str, int] = {}
        for key, value in self.usage.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("usage keys must be non-empty strings")
            usage[key] = _non_negative_int(value, name=f"usage.{key}")
        evidence = _json_mapping(self.evidence, path="$.evidence")
        object.__setattr__(self, "termination_reason", self.termination_reason.strip())
        object.__setattr__(self, "usage", MappingProxyType(usage))
        object.__setattr__(self, "evidence", MappingProxyType(evidence))


class AgenticEvaluationMethod:
    """Run one injected Agent trajectory against a controller interaction."""

    def __init__(self, runner: AgentEpisodeRunner) -> None:
        if not callable(runner):
            raise TypeError("runner must be callable")
        self._runner = runner

    def run_episode(self, interaction: EpisodeInteraction) -> AgenticRunOutcome:
        if not isinstance(interaction, EpisodeInteraction):
            raise TypeError("interaction must be an EpisodeInteraction")
        interaction.raise_if_fatal()
        try:
            outcome = self._runner(interaction)
            if not isinstance(outcome, AgenticRunOutcome):
                raise TypeError("Agent episode runner must return AgenticRunOutcome")
            interaction.raise_if_fatal()
            return outcome
        except Exception as exc:
            interaction.latch_fatal(exc)
            raise

    def settle_episode_memory(self, *, episode_id: str, accepted: bool) -> None:
        """Tell the runner whether the evaluator accepted this Episode."""

        settle = getattr(self._runner, "settle_episode_memory", None)
        if callable(settle):
            settle(episode_id=episode_id, accepted=accepted)

    def close(self) -> None:
        """The injected Workflows runner owns its run-scoped resources."""

        return None


class AgenticVLAProvider:
    """Expose fixed native chunks to ``vla_act`` through Profile replanning.

    Each successful adapter call must return the complete native chunk.  This
    consumer then exposes at most ``replan_steps`` actions (and never more than
    the tool's remaining ``max_actions`` budget).  Calls are never retried.  A
    failure permanently poisons this provider and invokes the injected poison
    and close hooks exactly once.
    """

    def __init__(
        self,
        *,
        adapter: _PublicVLAAdapter,
        prediction_horizon: int,
        replan_steps: int,
        remaining_policy_steps: Callable[[], int] | None = None,
        poison: Callable[[BaseException], None] | None = None,
        close_on_fatal: Callable[[], None] | None = None,
    ) -> None:
        if not isinstance(adapter, _PublicVLAAdapter):
            raise TypeError("adapter must expose infer(observation=..., prompt=...)")
        prediction_horizon = _positive_int(
            prediction_horizon,
            name="prediction_horizon",
        )
        replan_steps = _positive_int(replan_steps, name="replan_steps")
        if replan_steps > prediction_horizon:
            raise ValueError("replan_steps cannot exceed prediction_horizon")
        if remaining_policy_steps is not None and not callable(remaining_policy_steps):
            raise TypeError("remaining_policy_steps must be callable when provided")
        if poison is not None and not callable(poison):
            raise TypeError("poison must be callable when provided")
        if close_on_fatal is not None and not callable(close_on_fatal):
            raise TypeError("close_on_fatal must be callable when provided")

        self._adapter = adapter
        self._prediction_horizon = prediction_horizon
        self._replan_steps = replan_steps
        self._remaining_policy_steps = remaining_policy_steps
        self._poison = poison
        self._close_on_fatal = close_on_fatal
        self._fatal: BaseException | None = None
        self._fatal_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._evidence: list[dict[str, Any]] = []

    @property
    def fatal_error(self) -> BaseException | None:
        return self._fatal

    @property
    def evidence(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(deepcopy(item) for item in self._evidence)

    def predict(self, request: VLARequest) -> VLAResult:
        from alphaapollo.common.execution.tools.robotics.vla import VLARequest, VLAResult

        if not isinstance(request, VLARequest):
            raise TypeError("request must be a VLARequest")
        self._raise_if_fatal()
        if not self._inference_lock.acquire(blocking=False):
            raise RuntimeError("AgenticVLAProvider supports one inference at a time")
        try:
            self._raise_if_fatal()
            evidence_count = len(self._evidence)
            try:
                result = self._infer_with_timeout(request)
                if not isinstance(result, VLAResult):
                    raise TypeError("adapter.infer() must return VLAResult")
                if len(result.actions) != self._prediction_horizon:
                    raise ValueError(
                        "adapter native action chunk does not match prediction_horizon: "
                        f"expected {self._prediction_horizon}, got {len(result.actions)}"
                    )
                remaining = (
                    None
                    if self._remaining_policy_steps is None
                    else _positive_int(
                        self._remaining_policy_steps(),
                        name="remaining_policy_steps()",
                    )
                )
                exposed_count = min(
                    self._replan_steps,
                    request.max_actions,
                    remaining if remaining is not None else self._replan_steps,
                )
                evidence = {
                    "schema_version": 1,
                    "status": "success",
                    "provider": result.provider,
                    "model": result.model,
                    "native_action_count": len(result.actions),
                    "exposed_action_count": exposed_count,
                    "request_max_actions": request.max_actions,
                    "timeout_s": request.timeout_s,
                    "metadata": dict(result.metadata),
                }
                if remaining is not None:
                    evidence["remaining_policy_steps"] = remaining
                require_json_value(evidence, path="$.agentic_vla_evidence")
                self._evidence.append(deepcopy(evidence))
                replanning = {
                    "prediction_horizon": self._prediction_horizon,
                    "replan_steps": self._replan_steps,
                    "request_max_actions": request.max_actions,
                    "native_action_count": len(result.actions),
                    "exposed_action_count": exposed_count,
                }
                if remaining is not None:
                    replanning["remaining_policy_steps"] = remaining
                metadata = {
                    "native": dict(result.metadata),
                    "replanning": replanning,
                }
                return VLAResult(
                    actions=result.actions[:exposed_count],
                    provider=result.provider,
                    model=result.model,
                    metadata=metadata,
                )
            except Exception as exc:
                if len(self._evidence) == evidence_count:
                    failure_evidence = {
                        "schema_version": 1,
                        "status": "failed",
                        "request_max_actions": request.max_actions,
                        "timeout_s": request.timeout_s,
                        "error": {
                            "type": type(exc).__name__,
                            "message": str(exc),
                        },
                    }
                    require_json_value(
                        failure_evidence,
                        path="$.agentic_vla_failure_evidence",
                    )
                    self._evidence.append(deepcopy(failure_evidence))
                self._latch_fatal(exc)
                raise
        finally:
            self._inference_lock.release()

    def close(self) -> None:
        """Detach-only: the run-scoped adapter/policy has a different owner."""

        return None

    def _infer_with_timeout(self, request: VLARequest) -> VLAResult:
        timeout = request.timeout_s
        if timeout is None:
            return self._adapter.infer(
                observation=request.observation,
                prompt=request.instruction,
            )
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("request timeout_s must be finite and positive")

        result: list[VLAResult] = []
        errors: list[BaseException] = []

        def infer() -> None:
            try:
                result.append(
                    self._adapter.infer(
                        observation=request.observation,
                        prompt=request.instruction,
                    )
                )
            except BaseException as exc:  # surfaced on the caller thread
                errors.append(exc)

        worker = threading.Thread(
            target=infer,
            daemon=True,
            name="agentic-vla-inference",
        )
        worker.start()
        worker.join(float(timeout))
        if worker.is_alive():
            raise TimeoutError(
                f"Agentic VLA inference exceeded {float(timeout):g}s; no retry is allowed"
            )
        if errors:
            raise errors[0]
        if len(result) != 1:
            raise RuntimeError("Agentic VLA inference returned no result")
        return result[0]

    def _raise_if_fatal(self) -> None:
        if self._fatal is not None:
            raise RuntimeError("AgenticVLAProvider is permanently fatal") from self._fatal

    def _latch_fatal(self, error: BaseException) -> None:
        with self._fatal_lock:
            if self._fatal is not None:
                return
            self._fatal = error
        if self._poison is not None:
            try:
                self._poison(error)
            except BaseException:
                pass
        if self._close_on_fatal is not None:
            close = self._close_on_fatal

            def close_after_fatal() -> None:
                try:
                    close()
                except BaseException:
                    pass

            threading.Thread(
                target=close_after_fatal,
                daemon=True,
                name="agentic-vla-fatal-close",
            ).start()


class _EvaluationFinishEnvironment(BaseEnvironment[str, Any]):
    """Give robotics evaluation an explicit STOP boundary.

    Common's :class:`RobotEnvironment` deliberately treats ``finish`` as an
    advisory claim so it cannot fabricate task success.  Evaluation has the
    stricter method contract that an accepted ``finish`` call stops reasoning
    immediately.  This adapter preserves the Backend-derived success oracle
    while projecting that accepted claim as a terminal failed transition.
    """

    def __init__(self, environment: RobotEnvironment) -> None:
        if not isinstance(environment, RobotEnvironment):
            raise TypeError("environment must be a RobotEnvironment")
        self._environment = environment

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        return self._environment.init(context)

    def step(self, action: Any) -> EnvironmentTransition:
        transition = self._environment.step(action)
        if transition.done or not _is_advisory_finish(transition):
            return transition

        self._environment.terminate("finish")
        payload = deepcopy(transition.metadata["observation"])
        payload.update(
            environment_terminated=True,
            environment_success=False,
            next_action_required=False,
        )
        metadata = deepcopy(transition.metadata)
        metadata["observation"] = payload
        metadata["termination_reason"] = "finish"
        session = self._environment.session
        if session is not None:
            metadata["session"] = session.snapshot()
        return EnvironmentTransition(
            observation=format_observation(payload),
            reward=transition.reward,
            done=True,
            success=False,
            response_format_valid=transition.response_format_valid,
            env_action_valid=transition.env_action_valid,
            termination_reason="finish",
            metadata=metadata,
        )

    def project_response(self, response: object) -> Any:
        return self._environment.project_response(response)

    def continuation_messages(
        self,
        response: object,
        transition: object,
    ) -> tuple[Mapping[str, Any], ...]:
        return self._environment.continuation_messages(response, transition)

    def terminate(self, reason: str) -> None:
        self._environment.terminate(reason)

    def close(self) -> None:
        self._environment.close()


def _is_advisory_finish(transition: EnvironmentTransition) -> bool:
    """Recognize only a finish call that Common already parsed and validated."""

    payload = transition.metadata.get("observation")
    if not isinstance(payload, Mapping):
        return False
    tool = payload.get("tool")
    return (
        isinstance(tool, Mapping)
        and tool.get("tool_id") == "finish"
        and tool.get("advisory") is True
    )


class RuntimeAgentEpisodeRunner:
    """Run an AlphaApollo Agent against one evaluator-owned interaction.

    Workflows injects the concrete runtime, policy adapter, and artifact loader;
    this Reasoning adapter owns the Agent task projection, public Episode seam,
    VLA replanning policy, usage accounting, and trajectory evidence.
    """

    def __init__(
        self,
        *,
        adapter: _PublicVLAAdapter,
        load_artifact: Callable[[Any], bytes],
        system_prompt: str,
        prediction_horizon: int,
        replan_steps: int,
        max_vla_actions: int,
        tool_timeout_s: float | None,
        runtime_max_turns: int | None,
        quarantine: Callable[[BaseException], None],
        memory: EpisodeMemory | None = None,
        tool_ids: Sequence[str] = _DEFAULT_TOOL_IDS,
        perception_provider: PerceptionProvider | None = None,
    ) -> None:
        self._tool_ids = validate_evaluation_tool_ids(tool_ids)
        granted_perception = tuple(id_ for id_ in _PERCEPTION_TOOL_IDS if id_ in self._tool_ids)
        if perception_provider is not None:
            from alphaapollo.common.execution.tools.robotics.perception import (
                PerceptionProvider,
            )

            if not isinstance(perception_provider, PerceptionProvider):
                raise TypeError("perception_provider must implement PerceptionProvider")
        # Both directions are configuration errors rather than silent no-ops: a
        # grant without a provider would fail at the first call, mid-episode,
        # and a provider without a grant means an operator asked for perception
        # and the Agent will never see it.
        if granted_perception and perception_provider is None:
            raise ValueError(f"granting {list(granted_perception)} requires a perception provider")
        if perception_provider is not None and not granted_perception:
            raise ValueError(
                "a perception provider was supplied but no perception tool is granted; "
                f"grant one of {list(_PERCEPTION_TOOL_IDS)} or remove the provider"
            )
        self._perception_provider = perception_provider
        self._perception_tool_ids = granted_perception
        if not isinstance(adapter, _PublicVLAAdapter):
            raise TypeError("adapter must expose infer(observation=..., prompt=...)")
        if memory is not None and not isinstance(memory, EpisodeMemory):
            raise TypeError("memory must implement recall(), stage(), and settle()")
        if not callable(load_artifact):
            raise TypeError("load_artifact must be callable")
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be non-empty")
        self._adapter = adapter
        self._load_artifact = load_artifact
        self._system_prompt = system_prompt.strip()
        self._prediction_horizon = _positive_int(
            prediction_horizon,
            name="prediction_horizon",
        )
        self._replan_steps = _positive_int(replan_steps, name="replan_steps")
        if self._replan_steps > self._prediction_horizon:
            raise ValueError("replan_steps cannot exceed prediction_horizon")
        self._max_vla_actions = _positive_int(max_vla_actions, name="max_vla_actions")
        self._tool_timeout_s = tool_timeout_s
        self._runtime_max_turns = (
            None
            if runtime_max_turns is None
            else _positive_int(runtime_max_turns, name="runtime_max_turns")
        )
        if not callable(quarantine):
            raise TypeError("quarantine must be callable")
        self._quarantine = quarantine
        self._memory = memory
        self._runtime: object | None = None
        self._interaction: EpisodeInteraction | None = None
        self._provider: AgenticVLAProvider | None = None

    def bind_runtime(self, runtime: object) -> None:
        from alphaapollo.reasoning.runtime import AgentRuntime

        if not isinstance(runtime, AgentRuntime):
            raise TypeError("runtime must be an AgentRuntime")
        if self._runtime is not None:
            raise RuntimeError("Agent episode runner runtime is already bound")
        self._runtime = runtime

    def settle_episode_memory(self, *, episode_id: str, accepted: bool) -> None:
        """Store or drop the trajectory staged for one Episode.

        The evaluator owns this call: only it knows whether the controller
        judged the Episode valid and whether persistence succeeded. Without
        memory configured there is nothing staged and nothing to do.
        """

        if self._memory is None:
            return
        self._memory.settle(episode_id=episode_id, accepted=accepted)

    def tool_specs(self) -> tuple[Any, ...]:
        """Return the exact specs this runner publishes.

        The Generation catalog and the Environment catalog must be the same
        tuple: nothing validates arguments against the schema, so a model told
        a bound the handler does not enforce -- or not told the bound it does
        -- loses a turn to an avoidable argument error.
        """

        from alphaapollo.common.execution.tools.robotics import (
            ROBOTICS_TOOL_SPECS,
            vla_act_spec,
        )

        granted = tuple(spec for spec in ROBOTICS_TOOL_SPECS if spec.tool_id in self._tool_ids)
        narrowed = vla_act_spec(max_actions_limit=self._max_vla_actions)
        published = tuple(
            narrowed if spec.tool_id == narrowed.tool_id else spec for spec in granted
        )
        # Same reason as the action bound above: the shipped perception service
        # answers text queries only and rejects a point prompt outright, so
        # advertising one costs a turn to an argument error the model could not
        # have known about.
        return tuple(_without_point_prompt(spec) for spec in published)

    def environment_factory(self, _task: object) -> object:
        from alphaapollo.common.environment.default import ExecutorToolBridge
        from alphaapollo.common.execution.robotics import BackendRobotEpisode
        from alphaapollo.common.execution.tools import ToolCatalog, ToolExecutor
        from alphaapollo.common.execution.tools.robotics import (
            InspectionTools,
            PerceptionTools,
            PrimitiveTools,
            RoboticsToolExecutor,
            VLAActTool,
        )

        interaction = self._interaction
        if interaction is None:
            raise RuntimeError("Agent Environment requested outside a bound Episode")
        episode = BackendRobotEpisode(
            backend=interaction.attach_backend(),
            task=interaction.task,
            reset_context=interaction.reset_context,
        )

        def poison(error: BaseException) -> None:
            interaction.latch_fatal(error)
            self._quarantine(error)

        provider = AgenticVLAProvider(
            adapter=self._adapter,
            prediction_horizon=self._prediction_horizon,
            replan_steps=self._replan_steps,
            remaining_policy_steps=lambda: interaction.remaining_policy_steps,
            poison=poison,
        )
        self._provider = provider

        # Only the families this composition can actually supply are registered.
        # Perception is registered only when a provider was configured, which
        # __init__ already requires; the camera/depth inspection tools need an
        # Episode capability the controller's attach-only Backend view does not
        # expose, so they are never offered here and
        # `validate_evaluation_tool_ids` rejects them at configuration time.
        # The configured budget is the ceiling, not just the default, and the
        # advertised schema is narrowed to match: nothing validates arguments
        # against the catalog, so a model told "maximum 200" would otherwise
        # ask for it and be refused.
        executors: dict[str, ToolExecutor] = {
            "vla_act": VLAActTool(
                provider=provider,
                episode=episode,
                default_max_actions=self._max_vla_actions,
                max_actions_limit=self._max_vla_actions,
            )
        }
        primitive_ids = tuple(id_ for id_ in _PRIMITIVE_TOOL_IDS if id_ in self._tool_ids)
        if primitive_ids:
            primitives = PrimitiveTools(episode=episode)
            executors.update({id_: primitives for id_ in primitive_ids})
        if _VIEW_ENV_STATE_TOOL_ID in self._tool_ids:
            executors[_VIEW_ENV_STATE_TOOL_ID] = InspectionTools(episode=episode)
        if self._perception_tool_ids:
            perception = PerceptionTools(
                provider=_DetachedPerceptionProvider(self._perception_provider),
                episode=episode,
            )
            executors.update({id_: perception for id_ in self._perception_tool_ids})

        bridge = ExecutorToolBridge(
            RoboticsToolExecutor(executors),
            allowed_tool_ids=tuple(executors),
        )
        return _EvaluationFinishEnvironment(
            RobotEnvironment(
                episode=episode,
                instruction=interaction.task.instruction,
                task_id=interaction.task.task_id,
                benchmark=interaction.task.benchmark,
                tool_bridge=bridge,
                catalog=ToolCatalog(self.tool_specs()),
                max_turns=self._runtime_max_turns,
                max_episode_steps=interaction.policy_horizon,
                tool_timeout_s=self._tool_timeout_s,
                load_artifact=self._load_artifact,
            )
        )

    def __call__(self, interaction: EpisodeInteraction) -> AgenticRunOutcome:
        from alphaapollo.reasoning.runtime import AgentResult, AgentRuntime, AgentTask
        from alphaapollo.reasoning.runtime.evidence import agent_trajectory_record

        if not isinstance(interaction, EpisodeInteraction):
            raise TypeError("interaction must be an EpisodeInteraction")
        if not isinstance(self._runtime, AgentRuntime):
            raise RuntimeError("Agent episode runner has no bound runtime")
        if self._interaction is not None:
            raise RuntimeError("Agent episode runner is single-consumer")
        self._interaction = interaction
        self._provider = None
        task = interaction.task
        metadata = dict(task.backend_metadata)
        metadata.pop("initial_state_index", None)
        payload = {
            "instruction": task.instruction,
            "benchmark": task.benchmark,
            "environment_version": task.environment_version,
            "backend_metadata": metadata,
            "initial_state_index": interaction.reset_context.initial_state_index,
            "simulator_seed": interaction.reset_context.simulator_seed,
        }
        result: AgentResult | None = None

        def completed_evidence() -> dict[str, Any]:
            evidence: dict[str, Any] = {
                "vla_inferences": (
                    list(self._provider.evidence) if self._provider is not None else []
                )
            }
            if result is not None:
                try:
                    evidence["trajectory"] = agent_trajectory_record(result)
                except Exception as exc:
                    evidence["trajectory_unavailable"] = {
                        "type": type(exc).__name__,
                        "message": str(exc),
                    }
            return evidence

        episode_id = interaction.reset_context.episode_id
        task_metadata: dict[str, Any] = {
            "session_id": episode_id,
            "actor": "robotics-agent",
        }
        # Rollouts of one benchmark task are separate prepared rows -- one per
        # initial state -- so the row id cannot key evidence between them. The
        # task identity the evaluator schedules by is suite plus task index.
        task_key = _episode_task_key(task, metadata)
        if self._memory is not None:
            # The Environment authors the first model message from the public
            # instruction, so recall travels beside it rather than inside the
            # prompt: the runtime appends this block after the environment
            # content and the Environment never sees it.
            recalled = self._memory.recall(
                task_key=task_key,
                instruction=task.instruction,
                episode_id=episode_id,
            )
            if recalled:
                task_metadata["agent_memory_context"] = recalled

        try:
            result = self._runtime.run(
                AgentTask(
                    task_id=task.task_id,
                    system=self._system_prompt,
                    prompt=task.instruction,
                    tools=self._tool_ids,
                    # Carries session_id and actor, plus recalled memory when a
                    # session is configured; built before the call so the
                    # Environment content still authors the first message.
                    metadata=task_metadata,
                    task_payload=payload,
                )
            )
            if self._provider is None:
                raise RuntimeError("Agent runtime did not construct its Episode VLA provider")
            turns = getattr(result, "turns", None)
            if not isinstance(turns, tuple):
                raise RuntimeError("Agent runtime returned an invalid trajectory result")
            usage: dict[str, int] = {"agent_turns": len(turns)}
            for turn in turns:
                raw_usage = getattr(turn.generation_response, "usage", {})
                if not isinstance(raw_usage, Mapping):
                    continue
                for key, value in raw_usage.items():
                    if (
                        isinstance(key, str)
                        and isinstance(value, int)
                        and not isinstance(value, bool)
                    ):
                        usage[key] = usage.get(key, 0) + max(0, value)
            evidence = completed_evidence()
            fatal = interaction.fatal_error
            if fatal is not None:
                raise AgenticRunFailure(
                    f"{type(fatal).__name__}: {fatal}",
                    evidence=evidence,
                ) from fatal
            external = result.metadata.get("external")
            identity_error = (
                external.get("identity_error") if isinstance(external, Mapping) else None
            )
            if isinstance(identity_error, str) and identity_error.strip():
                raise AgenticRunFailure(
                    f"External agent identity validation failed: {identity_error.strip()}",
                    evidence=evidence,
                )
            # Staged only past the fatal gate, so a VLA outage or a latched
            # provider/identity failure never becomes evidence about the task.
            # The evaluator settles it once the Episode is valid and persisted.
            if self._memory is not None:
                self._memory.stage(
                    task_key=task_key,
                    instruction=task.instruction,
                    episode_id=episode_id,
                    result=result,
                )
            termination_reason = getattr(result, "termination_reason", None)
            if termination_reason == "max_turns" and self._runtime_max_turns is not None:
                evidence["method_budget"] = {
                    "kind": "agent_turns",
                    "limit": self._runtime_max_turns,
                    "used": len(turns),
                    "exhausted": len(turns) == self._runtime_max_turns,
                }
            return AgenticRunOutcome(
                termination_reason=termination_reason,
                usage=usage,
                evidence=evidence,
            )
        except AgenticRunFailure:
            raise
        except Exception as exc:
            raise AgenticRunFailure(
                f"{type(exc).__name__}: {exc}",
                evidence=completed_evidence(),
            ) from exc
        finally:
            self._interaction = None
