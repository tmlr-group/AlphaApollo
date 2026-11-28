"""Lazy public Robotics tools facade; tool families load only when selected.

Declarations live in ``catalog``, binding and dispatch in ``executor``, and the
RoboDojo default toolset in ``default_toolset``. Keeping this package lazy lets
``alphaapollo.domains.robotics.tools.default_toolset`` import cleanly without
pulling in non-RoboDojo benchmark tools (body control, navigation, perception,
primitives, or MCP clients).
"""

from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ActionCapabilityError": ("alphacore.environments.robotics.protocol", "ActionCapabilityError"),
    "ActionCapabilityMatch": ("alphacore.environments.robotics.schemas", "ActionCapabilityMatch"),
    "BACK_PROJECT_SPEC": ("alphaapollo.domains.robotics.tools.inspection", "BACK_PROJECT_SPEC"),
    "CONTROL_ARM_ACTION_REQUIREMENTS": (
        "alphaapollo.domains.robotics.tools.control_arm",
        "CONTROL_ARM_ACTION_REQUIREMENTS",
    ),
    "CONTROL_ARM_SPEC": ("alphaapollo.domains.robotics.tools.control_arm", "CONTROL_ARM_SPEC"),
    "DETECT_OBJECTS_SPEC": (
        "alphaapollo.domains.robotics.tools.perception",
        "DETECT_OBJECTS_SPEC",
    ),
    "DirectPoseTool": ("alphaapollo.domains.robotics.tools.control_arm", "DirectPoseTool"),
    "EEF_POSE_WORLD_ACTION": (
        "alphaapollo.domains.robotics.tools.control_arm",
        "EEF_POSE_WORLD_ACTION",
    ),
    "FINISH_SPEC": ("alphaapollo.domains.robotics.tools.catalog", "FINISH_SPEC"),
    "FINISH_TOOL_SOURCE": ("alphaapollo.domains.robotics.tools.catalog", "FINISH_TOOL_SOURCE"),
    "INSPECTION_TOOL_SOURCE": (
        "alphaapollo.domains.robotics.tools.inspection",
        "INSPECTION_TOOL_SOURCE",
    ),
    "InspectionTools": ("alphaapollo.domains.robotics.tools.inspection", "InspectionTools"),
    "MCPClientError": ("alphaapollo.domains.robotics.tools.mcp", "MCPClientError"),
    "MCPPerceptionProvider": ("alphaapollo.domains.robotics.tools.mcp", "MCPPerceptionProvider"),
    "MCPProviderError": ("alphaapollo.domains.robotics.tools.mcp", "MCPProviderError"),
    "MCPToolClient": ("alphaapollo.domains.robotics.tools.mcp", "MCPToolClient"),
    "MCPVLAProvider": ("alphaapollo.domains.robotics.tools.mcp", "MCPVLAProvider"),
    "MOVE_TO_SPEC": ("alphaapollo.domains.robotics.tools.primitives", "MOVE_TO_SPEC"),
    "OBSERVATION_TOOL_SPECS": (
        "alphaapollo.domains.robotics.tools.observations",
        "OBSERVATION_TOOL_SPECS",
    ),
    "PRIMITIVE_ACTION_LAYOUT": (
        "alphaapollo.domains.robotics.tools.primitives",
        "PRIMITIVE_ACTION_LAYOUT",
    ),
    "PRIMITIVE_ACTION_REQUIREMENTS": (
        "alphaapollo.domains.robotics.tools.primitives",
        "PRIMITIVE_ACTION_REQUIREMENTS",
    ),
    "PRIMITIVE_TOOL_SOURCE": (
        "alphaapollo.domains.robotics.tools.primitives",
        "PRIMITIVE_TOOL_SOURCE",
    ),
    "PerceptionCapabilities": (
        "alphaapollo.domains.robotics.tools.perception",
        "PerceptionCapabilities",
    ),
    "PerceptionProvider": ("alphaapollo.domains.robotics.tools.perception", "PerceptionProvider"),
    "PerceptionRequest": ("alphaapollo.domains.robotics.tools.perception", "PerceptionRequest"),
    "PerceptionResult": ("alphaapollo.domains.robotics.tools.perception", "PerceptionResult"),
    "PerceptionTools": ("alphaapollo.domains.robotics.tools.perception", "PerceptionTools"),
    "PrimitiveFault": ("alphaapollo.domains.robotics.tools.primitives", "PrimitiveFault"),
    "PrimitiveTools": ("alphaapollo.domains.robotics.tools.primitives", "PrimitiveTools"),
    "RETREAT_SPEC": ("alphaapollo.domains.robotics.tools.primitives", "RETREAT_SPEC"),
    "ROBOTICS_EXECUTABLE_SPECS": (
        "alphaapollo.domains.robotics.tools.catalog",
        "ROBOTICS_EXECUTABLE_SPECS",
    ),
    "ROBOTICS_TOOL_SPECS": ("alphaapollo.domains.robotics.tools.catalog", "ROBOTICS_TOOL_SPECS"),
    "ROTATE_WRIST_SPEC": ("alphaapollo.domains.robotics.tools.primitives", "ROTATE_WRIST_SPEC"),
    "RobotActionRequirements": (
        "alphacore.environments.robotics.schemas",
        "RobotActionRequirements",
    ),
    "RoboticsToolExecutor": ("alphaapollo.domains.robotics.tools.executor", "RoboticsToolExecutor"),
    "SEGMENT_SPEC": ("alphaapollo.domains.robotics.tools.perception", "SEGMENT_SPEC"),
    "SET_GRIPPER_SPEC": ("alphaapollo.domains.robotics.tools.primitives", "SET_GRIPPER_SPEC"),
    "StreamableHTTPMCPClient": (
        "alphaapollo.domains.robotics.tools.mcp",
        "StreamableHTTPMCPClient",
    ),
    "VIEW_CAMERA_META_SPEC": (
        "alphaapollo.domains.robotics.tools.inspection",
        "VIEW_CAMERA_META_SPEC",
    ),
    "VIEW_ENV_STATE_SPEC": (
        "alphaapollo.domains.robotics.tools.inspection",
        "VIEW_ENV_STATE_SPEC",
    ),
    "VLAActTool": ("alphaapollo.domains.robotics.tools.vla", "VLAActTool"),
    "VLAProvider": ("alphaapollo.domains.robotics.tools.vla", "VLAProvider"),
    "VLARequest": ("alphaapollo.domains.robotics.tools.vla", "VLARequest"),
    "VLAResult": ("alphaapollo.domains.robotics.tools.vla", "VLAResult"),
    "VLA_ACT_SPEC": ("alphaapollo.domains.robotics.tools.vla", "VLA_ACT_SPEC"),
    "build_robotics_tool_executors": (
        "alphaapollo.domains.robotics.tools.executor",
        "build_robotics_tool_executors",
    ),
    "match_action_capabilities": (
        "alphacore.environments.robotics.protocol",
        "match_action_capabilities",
    ),
    "merge_action_requirements": (
        "alphaapollo.domains.robotics.tools.executor",
        "_merge_action_requirements",
    ),
    "perception_tool_spec": (
        "alphaapollo.domains.robotics.tools.perception",
        "perception_tool_spec",
    ),
    "require_action_capabilities": (
        "alphacore.environments.robotics.protocol",
        "require_action_capabilities",
    ),
    "vla_act_spec": ("alphaapollo.domains.robotics.tools.vla", "vla_act_spec"),
    "vla_action_requirements": (
        "alphacore.environments.robotics.protocol",
        "vla_action_requirements",
    ),
}


def _module_available(module_name: str) -> bool:
    try:
        return find_spec(module_name) is not None
    except ImportError:
        return False


def _public_names() -> list[str]:
    """Exported names whose module is installed, computed on first use.

    A distribution may omit optional tool families; ``from ... import *`` and
    ``dir()`` then list only what can be imported.
    """

    names = globals().get("__all__")
    if names is None:
        modules = {module_name for module_name, _attr in _EXPORTS.values()}
        available = {module_name for module_name in modules if _module_available(module_name)}
        names = [name for name in sorted(_EXPORTS) if _EXPORTS[name][0] in available]
        # The full catalogs resolve every tool family, so they need all of them.
        catalog = import_module(f"{__name__}.catalog")
        families = {module_name for module_name, _attr in catalog._LAZY_SPEC_SOURCES.values()}
        if not all(_module_available(module_name) for module_name in families):
            names = [
                n for n in names if n not in {"ROBOTICS_EXECUTABLE_SPECS", "ROBOTICS_TOOL_SPECS"}
            ]
        globals()["__all__"] = names
    return names


def __getattr__(name: str) -> Any:
    if name == "__all__":
        return _public_names()
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_public_names()))
