"""Robotics tool declarations, including Environment-owned control and observation tools.

Non-RoboDojo benchmark tool families (body control, navigation, perception,
primitives) are resolved on demand so importing this module or requesting
RoboDojo-only tool specs never eagerly loads excluded modules.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from importlib.util import find_spec
from typing import Any

from alphaapollo.domains.robotics.tools.control_arm import CONTROL_ARM_SPEC
from alphaapollo.domains.robotics.tools.inspection import (
    BACK_PROJECT_SPEC,
    VIEW_CAMERA_META_SPEC,
    VIEW_ENV_STATE_SPEC,
)
from alphaapollo.domains.robotics.tools.observations import OBSERVATION_TOOL_SPECS
from alphaapollo.domains.robotics.tools.vla import VLA_ACT_SPEC
from alphaapollo.tool_execution.tools.base import ToolSpec

FINISH_TOOL_SOURCE = "AlphaApollo robotics environment control tool"
FINISH_SPEC = ToolSpec(
    tool_id="finish",
    description=(
        "Request an intentional stop. The requested status is advisory and cannot "
        "override environment-derived success."
    ),
    parameters={
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["success", "failure", "stuck"],
                "description": "The agent's claimed terminal status.",
            },
            "summary": {
                "type": "string",
                "description": "A brief audit of the final state and attempted work.",
            },
        },
        "required": ["status", "summary"],
        "additionalProperties": False,
    },
    source=FINISH_TOOL_SOURCE,
    adaptations=("Handled by RobotEnvironment, not by a model provider.",),
)

DEFAULT_ROBOTICS_EXECUTABLE_TOOL_IDS: tuple[str, ...] = (
    "control_arm",
    "control_body",
    "navigate_to",
    "vla_act",
    "segment",
    "detect_objects",
    "view_env_state",
    "view_camera_meta",
    "back_project",
    "set_gripper",
    "retreat",
    "move_to",
    "rotate_wrist",
)
ROBOTICS_EXECUTABLE_TOOL_IDS = DEFAULT_ROBOTICS_EXECUTABLE_TOOL_IDS
ROBOTICS_TOOL_IDS: tuple[str, ...] = (
    FINISH_SPEC.tool_id,
    *ROBOTICS_EXECUTABLE_TOOL_IDS,
    *(spec.tool_id for spec in OBSERVATION_TOOL_SPECS),
)

_EAGER_SPECS_BY_ID: dict[str, ToolSpec] = {
    spec.tool_id: spec
    for spec in (
        FINISH_SPEC,
        CONTROL_ARM_SPEC,
        VLA_ACT_SPEC,
        VIEW_ENV_STATE_SPEC,
        VIEW_CAMERA_META_SPEC,
        BACK_PROJECT_SPEC,
        *OBSERVATION_TOOL_SPECS,
    )
}

_LAZY_SPEC_SOURCES: dict[str, tuple[str, str]] = {
    "CONTROL_BODY_SPEC": ("alphaapollo.domains.robotics.tools.control_body", "CONTROL_BODY_SPEC"),
    "NAVIGATE_TO_SPEC": ("alphaapollo.domains.robotics.tools.navigation", "NAVIGATE_TO_SPEC"),
    "SEGMENT_SPEC": ("alphaapollo.domains.robotics.tools.perception", "SEGMENT_SPEC"),
    "DETECT_OBJECTS_SPEC": (
        "alphaapollo.domains.robotics.tools.perception",
        "DETECT_OBJECTS_SPEC",
    ),
    "SET_GRIPPER_SPEC": ("alphaapollo.domains.robotics.tools.primitives", "SET_GRIPPER_SPEC"),
    "RETREAT_SPEC": ("alphaapollo.domains.robotics.tools.primitives", "RETREAT_SPEC"),
    "MOVE_TO_SPEC": ("alphaapollo.domains.robotics.tools.primitives", "MOVE_TO_SPEC"),
    "ROTATE_WRIST_SPEC": ("alphaapollo.domains.robotics.tools.primitives", "ROTATE_WRIST_SPEC"),
}

_LAZY_SPEC_NAME_BY_TOOL_ID: dict[str, str] = {
    "control_body": "CONTROL_BODY_SPEC",
    "navigate_to": "NAVIGATE_TO_SPEC",
    "segment": "SEGMENT_SPEC",
    "detect_objects": "DETECT_OBJECTS_SPEC",
    "set_gripper": "SET_GRIPPER_SPEC",
    "retreat": "RETREAT_SPEC",
    "move_to": "MOVE_TO_SPEC",
    "rotate_wrist": "ROTATE_WRIST_SPEC",
}


def unavailable_tool_ids(tool_ids: Sequence[str]) -> tuple[str, ...]:
    """Return the granted tool ids whose implementation this distribution omits."""

    missing = []
    for tool_id in tool_ids:
        attr_name = _LAZY_SPEC_NAME_BY_TOOL_ID.get(tool_id)
        if attr_name is not None and find_spec(_LAZY_SPEC_SOURCES[attr_name][0]) is None:
            missing.append(tool_id)
    return tuple(missing)


def _load_lazy_spec(attr_name: str) -> ToolSpec:
    cached = globals().get(attr_name)
    if cached is not None:
        return cached
    module_name, symbol_name = _LAZY_SPEC_SOURCES[attr_name]
    if find_spec(module_name) is None:
        raise ModuleNotFoundError(
            f"{symbol_name} is not included in this AlphaApollo distribution ({module_name})",
            name=module_name,
        )
    spec = getattr(import_module(module_name), symbol_name)
    globals()[attr_name] = spec
    return spec


def robotics_tool_spec(tool_id: str) -> ToolSpec:
    """Resolve one canonical robotics ``ToolSpec``, importing optional families lazily."""

    spec = _EAGER_SPECS_BY_ID.get(tool_id)
    if spec is not None:
        return spec
    attr_name = _LAZY_SPEC_NAME_BY_TOOL_ID.get(tool_id)
    if attr_name is None:
        raise KeyError(f"unknown robotics tool id {tool_id!r}")
    return _load_lazy_spec(attr_name)


def robotics_tool_specs(tool_ids: Sequence[str] | None = None) -> tuple[ToolSpec, ...]:
    """Return canonical robotics specs for ``tool_ids`` in catalog order without unused imports."""

    if tool_ids is None:
        cached = globals().get("ROBOTICS_TOOL_SPECS")
        return cached if cached is not None else __getattr__("ROBOTICS_TOOL_SPECS")
    selected = set(tool_ids)
    return tuple(
        robotics_tool_spec(tool_id) for tool_id in ROBOTICS_TOOL_IDS if tool_id in selected
    )


def __getattr__(name: str) -> Any:
    if name in _LAZY_SPEC_SOURCES:
        return _load_lazy_spec(name)
    if name in {"DEFAULT_ROBOTICS_EXECUTABLE_SPECS", "ROBOTICS_EXECUTABLE_SPECS"}:
        specs = tuple(
            robotics_tool_spec(tool_id) for tool_id in DEFAULT_ROBOTICS_EXECUTABLE_TOOL_IDS
        )
        globals()["DEFAULT_ROBOTICS_EXECUTABLE_SPECS"] = specs
        globals()["ROBOTICS_EXECUTABLE_SPECS"] = specs
        return specs
    if name == "ROBOTICS_TOOL_SPECS":
        executable_specs = globals().get("ROBOTICS_EXECUTABLE_SPECS")
        if executable_specs is None:
            executable_specs = __getattr__("ROBOTICS_EXECUTABLE_SPECS")
        specs = (FINISH_SPEC, *executable_specs, *OBSERVATION_TOOL_SPECS)
        globals()["ROBOTICS_TOOL_SPECS"] = specs
        return specs
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(
        set(globals())
        | set(_LAZY_SPEC_SOURCES)
        | {
            "DEFAULT_ROBOTICS_EXECUTABLE_SPECS",
            "ROBOTICS_EXECUTABLE_SPECS",
            "ROBOTICS_TOOL_SPECS",
        }
    )
