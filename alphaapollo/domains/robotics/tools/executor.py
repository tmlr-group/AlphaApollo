"""Bind authorized Robotics tools and close shared handlers once per episode."""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Any

from alphacore.environments.robotics.protocol import (
    ActionCapabilityError,
    require_action_capabilities,
    vla_action_requirements,
)
from alphacore.environments.robotics.schemas import ActionCapabilityMatch, RobotActionRequirements

from alphaapollo.domains.robotics.runtime import (
    RobotEpisode,
    is_robot_episode,
    read_robot_action_capabilities,
)
from alphaapollo.domains.robotics.tools._shared import runtime_failure
from alphaapollo.domains.robotics.tools.act import ActTools
from alphaapollo.domains.robotics.tools.catalog import (
    DEFAULT_ROBOTICS_EXECUTABLE_SPECS,
    ROBOTICS_EXECUTABLE_SPECS,
    ROBOTICS_EXPERIMENTAL_SPECS,
    ROBOTICS_TOOL_SPECS,
)
from alphaapollo.domains.robotics.tools.control_arm import (
    CONTROL_ARM_ACTION_REQUIREMENTS,
    DirectPoseTool,
)
from alphaapollo.domains.robotics.tools.control_body import (
    CONTROL_BODY_ACTION_REQUIREMENTS,
    DirectBodyTool,
)
from alphaapollo.domains.robotics.tools.grasp import GROUNDED_TOOL_IDS, GraspTools
from alphaapollo.domains.robotics.tools.inspection import InspectionTools
from alphaapollo.domains.robotics.tools.locate_tool import LocatePolicy, LocateTools
from alphaapollo.domains.robotics.tools.navigation import NavigateToTool
from alphaapollo.domains.robotics.tools.perception import (
    PerceptionCapabilities,
    PerceptionProvider,
    PerceptionTools,
)
from alphaapollo.domains.robotics.tools.primitives import (
    PRIMITIVE_ACTION_REQUIREMENTS,
    PrimitiveTools,
)
from alphaapollo.domains.robotics.tools.vla import (
    MAX_ACTIONS_LIMIT,
    VLAActTool,
    VLAProvider,
    VLAStallPolicy,
)
from alphaapollo.tool_execution.tools.base import (
    ExecutionContext,
    ToolExecutor,
    ToolRequest,
    ToolResponse,
)


def _merge_action_requirements(
    first: RobotActionRequirements,
    second: RobotActionRequirements,
    *,
    source: str,
) -> RobotActionRequirements:
    """Combine requirements for one handler that performs both action contracts."""

    if not isinstance(first, RobotActionRequirements) or not isinstance(
        second, RobotActionRequirements
    ):
        raise TypeError("requirements must be RobotActionRequirements")
    if not first.declared or not second.declared:
        return RobotActionRequirements(source=source, declared=False)
    native_layout = first.native_layout or second.native_layout
    if (
        first.native_layout is not None
        and second.native_layout is not None
        and first.native_layout != second.native_layout
    ):
        raise ValueError("cannot merge two different native action layouts")
    return RobotActionRequirements(
        source=source,
        native_layout=native_layout,
        semantic_actions=first.semantic_actions | second.semantic_actions,
    )


class _RoboticsToolBindings(Mapping[str, ToolExecutor]):
    """Immutable handlers plus the action checks owned by their builder."""

    def __init__(
        self,
        executors: Mapping[str, ToolExecutor],
        *,
        episode: RobotEpisode,
        action_requirements: Mapping[str, RobotActionRequirements],
    ) -> None:
        self._executors = MappingProxyType(dict(executors))
        self.episode = episode
        self.action_requirements = MappingProxyType(dict(action_requirements))

    def __getitem__(self, key: str) -> ToolExecutor:
        return self._executors[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._executors)

    def __len__(self) -> int:
        return len(self._executors)


class RoboticsToolExecutor:
    """Dispatch semantic tool requests to one episode's provider-bound handlers.

    A caller may register any subset of the executable specs.  A composition
    that cannot supply a provider for a tool family simply leaves it out, and
    the tool grant is what decides which of the registered ids a model may
    reach; dispatching an unregistered id is still an error.
    """

    def __init__(
        self,
        executors: Mapping[str, ToolExecutor],
        *,
        enforce_action_capabilities: bool = False,
    ) -> None:
        if not isinstance(executors, Mapping):
            raise TypeError("executors must be a mapping")
        if not isinstance(enforce_action_capabilities, bool):
            raise TypeError("enforce_action_capabilities must be a bool")
        bindings = executors if isinstance(executors, _RoboticsToolBindings) else None
        if enforce_action_capabilities and bindings is None:
            raise ValueError(
                "action capability enforcement requires bindings returned by "
                "build_robotics_tool_executors"
            )
        materialized = dict(executors)
        from alphaapollo.domains.robotics.tools.default_toolset import (
            EXECUTABLE_TOOL_IDS as TOOLSET_TOOL_IDS,
        )

        expected = {
            spec.tool_id for spec in (*ROBOTICS_EXECUTABLE_SPECS, *ROBOTICS_EXPERIMENTAL_SPECS)
        } | set(TOOLSET_TOOL_IDS)
        unexpected = sorted(set(materialized) - expected)
        if unexpected:
            raise ValueError(f"robotics executors contain unknown tool ids: {unexpected}")
        if any(not isinstance(executor, ToolExecutor) for executor in materialized.values()):
            raise TypeError("robotics executor values must implement ToolExecutor")
        self._executors = MappingProxyType(materialized)
        self._episode = (
            None if bindings is None or not enforce_action_capabilities else bindings.episode
        )
        self._action_requirements = MappingProxyType(
            {}
            if bindings is None or not enforce_action_capabilities
            else dict(bindings.action_requirements)
        )
        self._closed = False

    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        if self._closed:
            raise RuntimeError("robotics tool executor is closed")
        executor = self._executors.get(request.tool_id)
        if executor is None:
            raise ValueError(f"no robotics executor for {request.tool_id!r}")
        requirements = self._action_requirements.get(request.tool_id)
        if requirements is CONTROL_ARM_ACTION_REQUIREMENTS and "targets" in request.arguments:
            from alphacore.environments.robotics.protocol import EEF_POSE_NAMED_ARMS_ACTION

            requirements = RobotActionRequirements(
                source="control_arm", semantic_actions=frozenset({EEF_POSE_NAMED_ARMS_ACTION})
            )
        if requirements is not None:
            from alphaapollo.domains.robotics.runtime.evidence import occurrence

            with occurrence(
                "capability_check",
                boundary="pre_handler",
                tool_id=request.tool_id,
                compatible=False,
            ) as check:
                try:
                    capabilities = read_robot_action_capabilities(self._episode)
                    if isinstance(executor, (PrimitiveTools, ActTools)):
                        requirements = executor.action_requirements(capabilities)
                    require_action_capabilities(requirements, capabilities)
                except Exception as exc:  # noqa: BLE001 - refusal must not enter a handler
                    error = (
                        exc
                        if isinstance(exc, ActionCapabilityError)
                        else ActionCapabilityError(
                            ActionCapabilityMatch(
                                compatible=False,
                                code="robot_action_capabilities_invalid",
                                reason=(
                                    "episode action capabilities could not be read: "
                                    f"{type(exc).__name__}"
                                ),
                            )
                        )
                    )
                    if check is not None:
                        check.journal.update(check.parent_id, code=error.code)
                    return runtime_failure(request, error, executed={"simulator_steps_executed": 0})
                if check is not None:
                    check.journal.update(
                        check.parent_id, compatible=True, capabilities=capabilities.to_dict()
                    )
        return executor.execute(request, context)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        closed: set[int] = set()
        first_error: Exception | None = None
        for executor in self._executors.values():
            identity = id(executor)
            if identity in closed:
                continue
            closed.add(identity)
            close = getattr(executor, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except Exception as exc:  # noqa: BLE001 - close every provider-bound handler
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error


def build_robotics_tool_executors(
    *,
    episode: RobotEpisode,
    tool_ids: Sequence[str] | None = None,
    vla_provider: VLAProvider | None = None,
    perception_provider: PerceptionProvider | None = None,
    perception_capabilities: PerceptionCapabilities | None = None,
    perception_provider_identity: Mapping[str, Any] | None = None,
    vla_default_max_actions: int = 25,
    vla_max_actions_limit: int = MAX_ACTIONS_LIMIT,
    vla_action_receipts: bool = False,
    vla_min_actions: int | None = None,
    vla_deadline_monotonic: float | None = None,
    vla_stall_policy: VLAStallPolicy | None = None,
    overrides: Mapping[str, ToolExecutor] | None = None,
    act_ref_resolver=None,
    act_cancelled=None,
    locate_policy: LocatePolicy | None = None,
    episode_deadline_monotonic: float | None = None,
    clock=None,
    act_motion_intent: bool = False,
    act_episode_deadline_monotonic: float | None = None,
    act_motion_policies: bool = False,
) -> Mapping[str, ToolExecutor]:
    """Build only granted executable handlers, sharing each tool family's instance.

    Omitting ``tool_ids`` preserves the legacy full executable catalog and its
    required VLA and perception providers. Explicit grants may also contain
    ``finish`` and observation tools: RobotEnvironment handles those directly,
    so they never appear in this mapping. An empty sequence builds nothing.

    ``overrides`` supplies already-bound handlers for granted executable IDs,
    such as one reviewed-control instance shared by two action tools. Provider
    requirements and VLA limits apply only to handlers built here. This function
    never acquires providers or changes the Episode; after successful binding,
    RoboticsToolExecutor owns handler cleanup, including shared overrides.
    """

    if type(act_motion_intent) is not bool:
        raise TypeError("act_motion_intent must be boolean")
    if type(act_motion_policies) is not bool:
        raise TypeError("act_motion_policies must be boolean")
    executable_ids = {
        spec.tool_id for spec in (*ROBOTICS_EXECUTABLE_SPECS, *ROBOTICS_EXPERIMENTAL_SPECS)
    }
    if tool_ids is None:
        granted = tuple(spec.tool_id for spec in DEFAULT_ROBOTICS_EXECUTABLE_SPECS)
    else:
        if isinstance(tool_ids, (str, bytes)) or not isinstance(tool_ids, Sequence):
            raise TypeError("tool_ids must be a sequence of tool IDs")
        if any(not isinstance(tool_id, str) for tool_id in tool_ids):
            raise TypeError("tool_ids must contain strings")
        granted = tuple(dict.fromkeys(tool_ids))
        unknown = sorted(
            set(granted)
            - {spec.tool_id for spec in (*ROBOTICS_TOOL_SPECS, *ROBOTICS_EXPERIMENTAL_SPECS)}
        )
        if unknown:
            raise ValueError(f"robotics grants contain unknown tool ids: {unknown}")
    if overrides is not None and not isinstance(overrides, Mapping):
        raise TypeError("overrides must be a mapping")
    supplied = dict(overrides) if overrides is not None else {}
    if any(not isinstance(tool_id, str) for tool_id in supplied):
        raise TypeError("override tool IDs must be strings")
    unsupported = sorted(set(supplied) - executable_ids)
    if unsupported:
        raise ValueError(f"robotics overrides require executable tool ids: {unsupported}")
    ungranted = sorted(set(supplied) - set(granted))
    if ungranted:
        raise ValueError(f"robotics overrides contain ungranted tool ids: {ungranted}")
    if any(not isinstance(executor, ToolExecutor) for executor in supplied.values()):
        raise TypeError("robotics override values must implement ToolExecutor")
    if not is_robot_episode(episode):
        raise TypeError("episode must implement RobotEpisode")
    if perception_capabilities is None:
        perception_capabilities = PerceptionCapabilities()
    if not isinstance(perception_capabilities, PerceptionCapabilities):
        raise TypeError("perception_capabilities must be PerceptionCapabilities")

    if locate_policy is not None and "locate" not in granted:
        raise ValueError("locate policy requires an explicit locate grant")
    if clock is not None and not callable(clock):
        raise TypeError("clock must be callable")
    clock = time.monotonic if clock is None else clock
    pending = (set(granted) & executable_ids) - set(supplied)
    perception_ids = pending & {"segment", "detect_objects"}
    inspection_ids = pending & {
        "view_env_state",
        "view_camera_meta",
        "back_project",
        "locate_objects",
    }
    primitive_ids = pending & {"set_gripper", "retreat", "move_to", "rotate_wrist", "pick_place"}
    # Check every missing dependency before constructing even an unrelated
    # family. The caller still owns all supplied providers on validation failure.
    if "vla_act" in pending and not isinstance(vla_provider, VLAProvider):
        raise TypeError("vla_act requires vla_provider implementing VLAProvider")
    if perception_ids and not isinstance(perception_provider, PerceptionProvider):
        raise TypeError(
            "perception tools require perception_provider implementing PerceptionProvider"
        )

    if "locate" in supplied:
        raise ValueError("locate requires the builder-owned episode reference authority")
    locate = None
    if "locate" in pending:
        if not isinstance(locate_policy, LocatePolicy):
            raise TypeError("locate requires an explicit operator LocatePolicy")
        if (
            locate_policy.requires_metric_depth and not perception_capabilities.metric_depth
        ) or not perception_capabilities.camera_calibration:
            raise ValueError(
                "locate requires camera calibration and authorized depth for single-view methods"
            )
        if "segment" in locate_policy.methods and not isinstance(
            perception_provider, PerceptionProvider
        ):
            raise TypeError("locate segment requires a perception provider")
        if "act" in granted and (act_ref_resolver is not None or "act" in supplied):
            raise ValueError("locate and act must share the builder-owned reference authority")
        locate = LocateTools(
            episode,
            policy=locate_policy,
            deadline_monotonic=episode_deadline_monotonic,
            provider=perception_provider,
            capabilities=perception_capabilities,
            clock=clock,
            cancelled=act_cancelled,
            owns_provider=False,
        )
        supplied["locate"] = locate
        if "act" in pending:
            act_ref_resolver = locate.resolve

    # back_project and the grasp tools need simulator depth; their grant selects
    # the grounded-grasp ablation contract for primitives and VLA receipts.
    grounded = tool_ids is not None and bool(GROUNDED_TOOL_IDS.intersection(granted))
    if "vla_act" in pending:
        supplied["vla_act"] = VLAActTool(
            provider=vla_provider,
            episode=episode,
            default_max_actions=vla_default_max_actions,
            max_actions_limit=vla_max_actions_limit,
            action_receipts=vla_action_receipts,
            min_actions=vla_min_actions,
            episode_deadline_monotonic=vla_deadline_monotonic,
            stall_policy=vla_stall_policy,
            measured_jaw_openings=grounded,
        )
    if perception_ids:
        perception = PerceptionTools(
            provider=perception_provider,
            episode=episode,
            capabilities=perception_capabilities,
            provider_config_identity=perception_provider_identity,
        )
        supplied.update({tool_id: perception for tool_id in perception_ids})
    grasp_ids = pending & {"grasp_plan", "execute_grasp"}
    if grasp_ids:
        grasp = GraspTools(episode)
        supplied.update({tool_id: grasp for tool_id in grasp_ids})
    # Surface maps shown by locate_objects, so pick_place honours only ids it handed out.
    published_maps: dict[str, tuple[int, frozenset]] | None = (
        {} if "locate_objects" in inspection_ids and "pick_place" in primitive_ids else None
    )
    if inspection_ids:
        inspection = InspectionTools(episode=episode, published_maps=published_maps)
        supplied.update({tool_id: inspection for tool_id in inspection_ids})
    if primitive_ids:
        primitives = PrimitiveTools(
            episode=episode,
            allow_target_ref=grounded and "back_project" in granted,
            grounded=grounded,
            allow_surface_snap="locate_objects" in granted,
            published_maps=published_maps,
        )
        supplied.update({tool_id: primitives for tool_id in primitive_ids})
    if "act" in pending:
        if act_motion_policies:
            from alphaapollo.domains.robotics.tools.motion_policy import MotionPolicyActTools

            act_handler = MotionPolicyActTools
        elif act_motion_intent:
            from alphaapollo.domains.robotics.tools.motion_act import MotionIntentActTools

            act_handler = MotionIntentActTools
        else:
            act_handler = ActTools
        if (
            act_episode_deadline_monotonic is not None
            and episode_deadline_monotonic is not None
            and act_episode_deadline_monotonic != episode_deadline_monotonic
        ):
            raise ValueError("locate and act require the same original episode deadline")
        supplied["act"] = act_handler(
            episode,
            ref_resolver=act_ref_resolver,
            cancelled=act_cancelled,
            clock=clock,
            episode_deadline_monotonic=(
                episode_deadline_monotonic
                if act_episode_deadline_monotonic is None
                else act_episode_deadline_monotonic
            ),
        )
    if "control_arm" in pending:
        supplied["control_arm"] = DirectPoseTool(episode=episode)
    if "control_body" in pending:
        supplied["control_body"] = DirectBodyTool(episode=episode)
    if "navigate_to" in pending:
        supplied["navigate_to"] = NavigateToTool(episode)
    bound = {tool_id: supplied[tool_id] for tool_id in granted if tool_id in supplied}
    action_requirements: dict[str, RobotActionRequirements] = {}
    for tool_id in {"control_body", "navigate_to"} & bound.keys():
        action_requirements[tool_id] = CONTROL_BODY_ACTION_REQUIREMENTS
    for tool_id in primitive_ids | (
        set(supplied)
        & {
            "set_gripper",
            "retreat",
            "move_to",
            "rotate_wrist",
            "pick_place",
        }
    ):
        if tool_id in bound:
            action_requirements[tool_id] = PRIMITIVE_ACTION_REQUIREMENTS
    if "act" in bound:
        action_requirements["act"] = PRIMITIVE_ACTION_REQUIREMENTS
    for tool_id in {"grasp_plan", "execute_grasp"} & bound.keys():
        action_requirements[tool_id] = GraspTools.action_requirements
    vla_requirements = None
    if "vla_act" in bound:
        vla_requirements = vla_action_requirements(vla_provider, source="vla_act")
        action_requirements["vla_act"] = vla_requirements
    if "control_arm" in bound:
        requirements = CONTROL_ARM_ACTION_REQUIREMENTS
        if (
            "vla_act" in bound
            and bound["vla_act"] is bound["control_arm"]
            and vla_requirements is not None
        ):
            requirements = _merge_action_requirements(
                vla_requirements,
                requirements,
                source="reviewed control_arm",
            )
        action_requirements["control_arm"] = requirements
    if locate is not None:
        locate.owns_provider = not bool(perception_ids)
    return _RoboticsToolBindings(
        bound,
        episode=episode,
        action_requirements=action_requirements,
    )
