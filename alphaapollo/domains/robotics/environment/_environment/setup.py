# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Construction-time validation and catalog/extension wiring."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from alphaapollo.domains.robotics.environment._environment.observation_tools import (
    ObservationTools,
)
from alphaapollo.domains.robotics.environment.feedback_budget import (
    READ_FEEDBACK_SPEC,
    FeedbackBudget,
    PublicFeedbackArtifacts,
)
from alphaapollo.domains.robotics.runtime import is_robot_episode
from alphaapollo.domains.robotics.tools import (
    FINISH_SPEC,
    OBSERVATION_TOOL_SPECS,
)
from alphaapollo.tool_execution.environments.default.bridge import ToolBridge
from alphaapollo.tool_execution.environments.default.projection import FEEDBACK_MODES
from alphaapollo.tool_execution.tools import ToolCatalog

ArtifactLoader = Callable[[Any], bytes]

# A tool call must end before the Episode deadline: the controller ends the Episode
# there, and a motion still stepping then fails the run as a resource error instead
# of a scored budget failure. The margin covers one post-motion measurement and a VLA chunk.
DEADLINE_MARGIN_S = 15.0

TERMINATION_ENVIRONMENT = "environment_terminated"
TERMINATION_TURNS = "max_turns_exhausted"
TERMINATION_STEPS = "max_episode_steps_exhausted"
TERMINATION_INTERNAL = "internal_error"

_DIRECT_POSE_TOOL_IDS = frozenset({"control_arm", "control_body", "navigate_to"})
_BODY_CONTROL_TOOL_IDS = frozenset({"control_body", "navigate_to"})
_LIBERO_POLICY_ALLOWED_TOOL_IDS = frozenset(
    {"control_arm", "vla_act", "view_env_state", "read_robotics_skill", "finish"}
)


def positive_int_or_none(value: object, *, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer when provided")
    return value


def require_non_empty_string(value: object, *, name: str) -> str:
    if value is None:
        raise ValueError(f"{name} must be non-empty")
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must be non-empty")
    return value


@dataclass(frozen=True, slots=True)
class CatalogSetup:
    """Validated catalogs and capability flags derived during construction."""

    executable_catalog: ToolCatalog
    finish_catalog: ToolCatalog
    supplied_specs: tuple[Any, ...]
    direct_pose_feedback: bool
    body_control: bool
    action_feedback_ledger: Any | None


def validate_core_options(
    *,
    workspace_image_pointers: Any,
    workspace_compaction_guide: Any,
    episode: Any,
    instruction: Any,
    task_id: Any,
    benchmark: Any,
    tool_bridge: Any,
    tool_timeout_s: Any,
    feedback_mode: Any,
    finish_tool_id: Any,
    load_artifact: Any,
    catalog: Any,
) -> tuple[str, str, str]:
    """Validate scalar and collaborator arguments before any workspace is claimed."""

    if type(workspace_image_pointers) is not bool:
        raise TypeError("workspace_image_pointers must be boolean")
    if workspace_compaction_guide is not None and (
        not isinstance(workspace_compaction_guide, str) or not workspace_compaction_guide.strip()
    ):
        raise TypeError("workspace_compaction_guide must be non-empty text")
    if not is_robot_episode(episode):
        raise TypeError("episode must implement RobotEpisode")
    validated_instruction = require_non_empty_string(instruction, name="instruction")
    validated_task_id = require_non_empty_string(task_id, name="task_id")
    validated_benchmark = require_non_empty_string(benchmark, name="benchmark")
    if not isinstance(tool_bridge, ToolBridge):
        raise TypeError("tool_bridge must implement ToolBridge")
    if tool_timeout_s is not None and (
        isinstance(tool_timeout_s, bool)
        or not isinstance(tool_timeout_s, (int, float))
        or not math.isfinite(tool_timeout_s)
        or tool_timeout_s <= 0
    ):
        raise ValueError("tool_timeout_s must be finite and positive when provided")
    if feedback_mode not in FEEDBACK_MODES:
        raise ValueError(
            f"unknown feedback_mode {feedback_mode!r}; expected one of {sorted(FEEDBACK_MODES)}"
        )
    if finish_tool_id is not None and (
        not isinstance(finish_tool_id, str) or not finish_tool_id.strip()
    ):
        raise ValueError("finish_tool_id must be non-empty")
    if load_artifact is not None and not callable(load_artifact):
        raise TypeError("load_artifact must be callable when provided")
    if catalog is not None and not isinstance(catalog, ToolCatalog):
        raise TypeError("catalog must be a ToolCatalog when provided")
    return validated_instruction, validated_task_id, validated_benchmark


def _apply_feedback_budget(
    supplied: ToolCatalog,
    supplied_specs: tuple[Any, ...],
    *,
    feedback_budget: FeedbackBudget | None,
    feedback_artifact_store: Any,
    image_frame: str,
) -> tuple[ToolCatalog, tuple[Any, ...]]:
    if feedback_budget is None:
        if feedback_artifact_store is not None:
            raise ValueError("feedback_artifact_store requires feedback_budget")
        return supplied, supplied_specs
    if not isinstance(feedback_budget, FeedbackBudget):
        raise TypeError("feedback_budget must be a FeedbackBudget")
    ids = {spec.tool_id for spec in supplied_specs}
    if not {"inspect_image", "review_history"} <= ids:
        raise ValueError("feedback_budget requires inspect_image and review_history grants")
    if READ_FEEDBACK_SPEC.tool_id in ids:
        raise ValueError("read_feedback is owned by the feedback budget")
    if image_frame != "upright":
        raise ValueError("feedback_budget requires upright images")
    from alphaapollo.domains.robotics.tools._shared import thaw_json

    guarded_specs = []
    for spec in supplied_specs:
        if spec.tool_id == "inspect_image":
            parameters = thaw_json(spec.parameters)
            parameters["properties"]["artifact_id"] = {
                "type": "string",
                "description": "Expected image ID from this episode image_references.",
            }
            spec = replace(spec, parameters=parameters)
        guarded_specs.append(spec)
    updated = ToolCatalog((*guarded_specs, READ_FEEDBACK_SPEC))
    return updated, updated.list_specs(include_internal=True)


def _split_finish_catalog(
    supplied: ToolCatalog,
    supplied_specs: tuple[Any, ...],
    *,
    finish_tool_id: str | None,
    finish_spec: Any | None,
    prompt_layers: Any,
) -> tuple[ToolCatalog, ToolCatalog]:
    # A caller-supplied catalog may legitimately declare the finish tool so
    # the model sees its schema (`ROBOTICS_TOOL_SPECS` bundles `FINISH_SPEC`
    # with executable specs). A *different* spec under the same id is a
    # collision: the advisory claim would shadow it and silently disable it.
    shadowed = next(
        (spec for spec in supplied_specs if spec.tool_id == finish_tool_id),
        None,
    )
    if shadowed is not None and shadowed != finish_spec:
        from alphaapollo.domains.robotics.prompt_layers import enabled, normalize, tool_spec

        expected = (
            tool_spec(finish_spec) if enabled(normalize(prompt_layers), "L3") else finish_spec
        )
        if shadowed != expected:
            raise ValueError(
                f"finish_tool_id {finish_tool_id!r} collides with an executable "
                "robotics tool; choose an id outside the catalog"
            )
    # Dispatch never reaches a finish-id entry -- `step` routes that id to
    # `_finish_catalog` -- so drop it here instead of holding an unreachable duplicate.
    executable_catalog = (
        ToolCatalog(tuple(spec for spec in supplied_specs if spec.tool_id != finish_tool_id))
        if shadowed is not None
        else supplied
    )
    finish_catalog = ToolCatalog(() if finish_spec is None else (finish_spec,))
    return executable_catalog, finish_catalog


def _apply_action_feedback(
    executable_catalog: ToolCatalog,
    action_feedback: Any,
) -> tuple[ToolCatalog, Any | None]:
    if type(action_feedback) is not bool:
        raise TypeError("action_feedback must be a boolean")
    if not action_feedback:
        return executable_catalog, None
    from alphaapollo.domains.robotics.environment.action_feedback import (
        ActionFeedbackLedger,
        feedback_spec,
    )

    wrapped = ToolCatalog(
        tuple(feedback_spec(spec) for spec in executable_catalog.list_specs(include_internal=True))
    )
    return wrapped, ActionFeedbackLedger()


def build_catalog_setup(
    *,
    catalog: ToolCatalog | None,
    benchmark: str,
    finish_tool_id: str | None,
    toolset_finish_spec: Any | None,
    feedback_budget: FeedbackBudget | None,
    feedback_artifact_store: Any,
    image_frame: str,
    prompt_layers: Any,
    action_feedback: Any,
) -> CatalogSetup:
    """Validate and construct executable and advisory-finish tool catalogs."""

    # None explicitly withholds the advisory stop; the default preserves
    # existing callers that rely on an automatically supplied finish tool.
    finish_spec = None
    if finish_tool_id is not None:
        base_finish = FINISH_SPEC if toolset_finish_spec is None else toolset_finish_spec
        finish_spec = (
            base_finish
            if finish_tool_id == base_finish.tool_id
            else replace(base_finish, tool_id=finish_tool_id)
        )
    # Absolute pose control needs measured-pose feedback and an explicit
    # grant; keep the legacy default catalog's observation boundary intact.
    if catalog is None:
        from alphaapollo.domains.robotics.tools import ROBOTICS_EXECUTABLE_SPECS

        supplied = ToolCatalog(
            tuple(
                spec
                for spec in ROBOTICS_EXECUTABLE_SPECS
                if spec.tool_id not in _DIRECT_POSE_TOOL_IDS
            )
        )
    else:
        supplied = catalog
    supplied_specs = supplied.list_specs(include_internal=True)
    supplied, supplied_specs = _apply_feedback_budget(
        supplied,
        supplied_specs,
        feedback_budget=feedback_budget,
        feedback_artifact_store=feedback_artifact_store,
        image_frame=image_frame,
    )

    if image_frame not in {"upright", "libero_policy"}:
        raise ValueError("image_frame must be 'upright' or 'libero_policy'")
    if image_frame == "libero_policy" and benchmark not in {"libero", "liberopro"}:
        raise ValueError("libero_policy feedback requires LIBERO or LIBERO-Pro")
    if (
        image_frame == "libero_policy"
        and {spec.tool_id for spec in supplied_specs} - _LIBERO_POLICY_ALLOWED_TOOL_IDS
    ):
        raise ValueError("pixel-based tools require image_frame='upright'")

    supplied_ids = {spec.tool_id for spec in supplied_specs}
    # Absolute targets must use a fresh measured pose after *any* tool,
    # especially when the planner switches from a VLA chunk to direct control.
    direct_pose_feedback = bool(_DIRECT_POSE_TOOL_IDS & supplied_ids)
    body_control = bool(_BODY_CONTROL_TOOL_IDS & supplied_ids)

    executable_catalog, finish_catalog = _split_finish_catalog(
        supplied,
        supplied_specs,
        finish_tool_id=finish_tool_id,
        finish_spec=finish_spec,
        prompt_layers=prompt_layers,
    )
    executable_catalog, action_feedback_ledger = _apply_action_feedback(
        executable_catalog, action_feedback
    )

    return CatalogSetup(
        executable_catalog=executable_catalog,
        finish_catalog=finish_catalog,
        supplied_specs=supplied_specs,
        direct_pose_feedback=direct_pose_feedback,
        body_control=body_control,
        action_feedback_ledger=action_feedback_ledger,
    )


def validate_budget_options(
    *,
    max_turns: int | None,
    deadline_monotonic: float | None,
    max_episode_steps: int | None,
    publish_remaining_time: Any,
) -> tuple[int | None, int | None]:
    """Validate turn, step, and deadline budget parameters."""

    validated_turns = positive_int_or_none(max_turns, name="max_turns")
    if deadline_monotonic is not None and (
        type(deadline_monotonic) not in (int, float) or not math.isfinite(deadline_monotonic)
    ):
        raise ValueError("deadline_monotonic must be finite when provided")
    validated_steps = positive_int_or_none(max_episode_steps, name="max_episode_steps")
    if type(publish_remaining_time) is not bool:
        raise TypeError("publish_remaining_time must be a boolean")
    return validated_turns, validated_steps


def wire_workspace_and_relay(
    env: Any,
    *,
    readonly_workspace: Any | None,
    workspace: Any | None,
    workspace_archive_dir: str | None,
    workspace_image_pointers: bool,
    workspace_compaction_guide: str | None,
    load_artifact: ArtifactLoader | None,
    image_frame: str,
    executable_catalog: ToolCatalog,
) -> None:
    """Attach optional workspace routes, harness journal, and robot relay."""

    if readonly_workspace is not None and workspace is not None:
        raise ValueError("supply only one episode workspace")
    env._workspace_evidence_key = "workspace" if workspace is not None else "readonly_workspace"
    env._readonly_workspace = readonly_workspace if workspace is None else workspace
    if env._readonly_workspace is not None:
        from alphaapollo.domains.robotics.environment._environment.workspace import workspace_routes

        env._tool_bridge, env._catalog = workspace_routes(
            env._tool_bridge,
            env._catalog,
            env._readonly_workspace,
            env._environment_execution_id,
        )
    env._harness = None
    env._harness_observation = None
    env._workspace_archive_dir = workspace_archive_dir
    if callable(getattr(workspace, "append", None)):
        from alphaapollo.domains.robotics.environment._harness_journal import HarnessJournal

        # Harness-written episode files (receipts, frames, summary) in the workspace.
        env._harness = HarnessJournal(
            workspace,
            load_artifact=load_artifact,
            image_frame=image_frame,
            image_pointers=workspace_image_pointers,
        )
    if workspace_image_pointers and env._harness is None:
        raise ValueError("workspace_image_pointers requires an episode workspace")
    if workspace_compaction_guide is not None and env._harness is None:
        raise ValueError("workspace_compaction_guide requires an episode workspace")
    env._compaction_guide = workspace_compaction_guide
    env._workflow_control = None
    env._workflow_control_errors = []
    env._physical_form_routing_config = None
    env._physical_form_routing_vla_available = False
    env._physical_form_routing_evidence = None
    env._robot_relay = getattr(workspace, "robot_relay", None)
    if env._robot_relay is not None:
        # vla_act is granted to the model, never to programs: one call runs many
        # control steps chosen by a learned policy, and only the camera images,
        # which a program does not see, show what it did.
        env._robot_relay.bind(
            env,
            tool_specs=[
                spec for spec in executable_catalog.list_specs() if spec.tool_id != "vla_act"
            ],
            workspace=workspace,
        )


def wire_feedback_and_prompt_layers(
    env: Any,
    *,
    toolset: Any | None,
    load_artifact: ArtifactLoader | None,
    feedback_budget: FeedbackBudget | None,
    feedback_artifact_store: Any,
    supplied_specs: tuple[Any, ...],
    prompt_layers: Any,
) -> None:
    """Attach opt-in toolset loader, feedback CAS, observation tools, and prompt layers."""

    # An opt-in toolset owns the model-visible turn text and images.
    env._toolset = toolset
    env._toolset_outcome = None
    if toolset is not None and load_artifact is not None:
        toolset.bind_artifact_loader(load_artifact)
    env._load_artifact = load_artifact
    env._feedback_budget = feedback_budget
    env._feedback_artifacts = (
        PublicFeedbackArtifacts(feedback_budget, feedback_artifact_store)
        if feedback_budget is not None
        else None
    )
    observation_ids = {spec.tool_id for spec in OBSERVATION_TOOL_SPECS}
    env._observation_tool_ids = observation_ids.intersection(
        spec.tool_id for spec in supplied_specs
    )
    env._observation_tools = ObservationTools(load_artifact) if env._observation_tool_ids else None
    env._prompt_layers = None
    env._receipt_hints = None
    env._initial_prompt_context = None
    if prompt_layers is not None:
        from alphaapollo.domains.robotics.prompt_layers import (
            PublicReceiptHints,
            check_skill_grant,
            enabled,
            normalize,
        )

        env._prompt_layers = normalize(prompt_layers)
        check_skill_grant(env._prompt_layers, (spec.tool_id for spec in env.tool_specs()))
        if enabled(env._prompt_layers, "L5"):
            env._receipt_hints = PublicReceiptHints()
