# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Run one AlphaApollo Agent trajectory against an evaluator-owned interaction."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from alphaapollo.common.environment.robotics import RobotEnvironment
from alphaapollo.reasoning.robotics.interaction import EpisodeInteraction

if TYPE_CHECKING:
    from alphaapollo.common.execution.tools.robotics.perception import PerceptionProvider
    from alphaapollo.reasoning.robotics.controller import EpisodeResult
from alphaapollo.reasoning.robotics.methods._agentic.finish_environment import (
    _EvaluationFinishEnvironment,
)
from alphaapollo.reasoning.robotics.methods._agentic.grants import (
    _DEFAULT_TOOL_IDS,
    _PERCEPTION_TOOL_IDS,
    _PRIMITIVE_TOOL_IDS,
    _VIEW_ENV_STATE_TOOL_ID,
    validate_evaluation_tool_ids,
)
from alphaapollo.reasoning.robotics.methods._agentic.outcome import (
    AgenticRunFailure,
    AgenticRunOutcome,
    _positive_int,
)
from alphaapollo.reasoning.robotics.methods._agentic.vla_provider import (
    AgenticVLAProvider,
    _PublicVLAAdapter,
)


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

    def settle_episode_result(self, *, result: EpisodeResult, accepted: bool) -> None:
        """Offer the persisted controller outcome without rewriting Agent turns."""

        settle_result = getattr(self._runner, "settle_episode_result", None)
        if callable(settle_result):
            settle_result(result=result, accepted=accepted)
        else:
            self.settle_episode_memory(episode_id=result.spec.episode_id, accepted=accepted)

    def close(self) -> None:
        """The injected Workflows runner owns its run-scoped resources."""

        return None


class RuntimeAgentEpisodeRunner:
    """Run an AlphaApollo Agent against one evaluator-owned interaction.

    Workflows injects the concrete runtime, policy adapter, and artifact loader;
    this Reasoning adapter owns the Agent task projection, public Episode seam,
    VLA replanning policy, usage accounting, and trajectory evidence.
    """

    def __init__(
        self,
        *,
        adapter: _PublicVLAAdapter | None,
        load_artifact: Callable[[Any], bytes],
        system_prompt: str,
        prediction_horizon: int,
        replan_steps: int,
        max_vla_actions: int,
        tool_timeout_s: float | None,
        runtime_max_turns: int | None,
        quarantine: Callable[[BaseException], None] | None,
        memory: EpisodeMemory | None = None,
        tool_ids: Sequence[str] = _DEFAULT_TOOL_IDS,
        perception_provider: PerceptionProvider | None = None,
        image_frame: str = "upright",
        gpt6_review: bool = False,
    ) -> None:
        self._tool_ids = validate_evaluation_tool_ids(tool_ids)
        if type(gpt6_review) is not bool:
            raise TypeError("gpt6_review must be a boolean")
        if gpt6_review and set(self._tool_ids) != {"control_arm", "vla_act"}:
            raise ValueError("GPT-6 review requires exactly control_arm and vla_act")
        self._gpt6_review = gpt6_review
        self._image_frame = image_frame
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
        if adapter is None and "vla_act" in self._tool_ids:
            raise ValueError("vla_act requires a VLA adapter")
        if adapter is not None and not isinstance(adapter, _PublicVLAAdapter):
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
        if gpt6_review and self._prediction_horizon > 50:
            raise ValueError("GPT-6 review requires prediction_horizon in 1..50")
        self._replan_steps = _positive_int(replan_steps, name="replan_steps")
        if self._replan_steps > self._prediction_horizon:
            raise ValueError("replan_steps cannot exceed prediction_horizon")
        self._max_vla_actions = _positive_int(max_vla_actions, name="max_vla_actions")
        if gpt6_review and self._max_vla_actions != 15:
            raise ValueError("GPT-6 review executes at most 15 VLA actions per decision")
        self._tool_timeout_s = tool_timeout_s
        self._runtime_max_turns = (
            None
            if runtime_max_turns is None
            else _positive_int(runtime_max_turns, name="runtime_max_turns")
        )
        if quarantine is not None and not callable(quarantine):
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

    def settle_episode_result(self, *, result: EpisodeResult, accepted: bool) -> None:
        """Prefer controller-aware memory while retaining existing EpisodeMemory implementations."""

        if self._memory is None:
            return
        settle_result = getattr(self._memory, "settle_result", None)
        if callable(settle_result):
            settle_result(result=result, accepted=accepted)
        else:
            self.settle_episode_memory(episode_id=result.spec.episode_id, accepted=accepted)

    def tool_specs(self) -> tuple[Any, ...]:
        """Return the exact specs this runner publishes.

        The Generation catalog and the Environment catalog must be the same
        tuple: nothing validates arguments against the schema, so a model told
        a bound the handler does not enforce -- or not told the bound it does
        -- loses a turn to an avoidable argument error.
        """

        if self._gpt6_review:
            from alphaapollo.common.execution.tools.robotics.reviewed_vla import (
                reviewed_control_specs,
            )

            return reviewed_control_specs()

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
        return _EvaluationFinishEnvironment(self._build_environment())

    def _build_environment(self) -> RobotEnvironment:
        """Construct the sole public attachment and its episode-scoped tools."""

        from alphaapollo.common.environment.default import ExecutorToolBridge
        from alphaapollo.common.execution.robotics import BackendRobotEpisode
        from alphaapollo.common.execution.tools import ToolCatalog, ToolExecutor
        from alphaapollo.common.execution.tools.robotics import (
            DirectPoseTool,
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
            if self._quarantine is not None:
                self._quarantine(error)

        provider = (
            None
            if self._adapter is None
            else AgenticVLAProvider(
                adapter=self._adapter,
                prediction_horizon=self._prediction_horizon,
                replan_steps=(
                    self._prediction_horizon if self._gpt6_review else self._replan_steps
                ),
                remaining_policy_steps=(
                    None if self._gpt6_review else lambda: interaction.remaining_policy_steps
                ),
                poison=poison,
            )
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
        executors: dict[str, ToolExecutor] = {}
        if self._gpt6_review:
            from alphaapollo.common.execution.tools.robotics.reviewed_vla import (
                ReviewedVLAControl,
            )

            reviewed = ReviewedVLAControl(
                provider=provider,
                episode=episode,
                instruction=interaction.task.instruction,
                prediction_horizon=self._prediction_horizon,
                preview_actions=episode.preview_actions,
                poison=poison,
            )
            executors.update(control_arm=reviewed, vla_act=reviewed)
        elif "control_arm" in self._tool_ids:
            executors["control_arm"] = DirectPoseTool(episode=episode)
        if not self._gpt6_review and "vla_act" in self._tool_ids:
            executors["vla_act"] = VLAActTool(
                provider=provider,
                episode=episode,
                default_max_actions=self._max_vla_actions,
                max_actions_limit=self._max_vla_actions,
            )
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
        return RobotEnvironment(
            episode=episode,
            instruction=interaction.task.instruction,
            task_id=interaction.task.task_id,
            benchmark=interaction.task.benchmark,
            tool_bridge=bridge,
            catalog=ToolCatalog(self.tool_specs()),
            finish_tool_id="finish" if "finish" in self._tool_ids else None,
            max_turns=self._runtime_max_turns,
            max_episode_steps=interaction.policy_horizon,
            tool_timeout_s=self._tool_timeout_s,
            load_artifact=self._load_artifact,
            image_frame=self._image_frame,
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
                workflow = result.metadata.get("workflow")
                if workflow is not None:
                    from alphaapollo.common.execution.tools.robotics._shared import thaw_json

                    evidence["workflow"] = thaw_json(workflow)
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
            if self._adapter is not None and self._provider is None:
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
