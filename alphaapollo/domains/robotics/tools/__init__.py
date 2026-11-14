"""Public Robotics tools; declarations live in catalog, binding and dispatch in executor."""

from __future__ import annotations

from alphacore.environments.robotics.protocol import (
    ActionCapabilityError,
    match_action_capabilities,
    require_action_capabilities,
    vla_action_requirements,
)
from alphacore.environments.robotics.schemas import ActionCapabilityMatch, RobotActionRequirements

from alphaapollo.domains.robotics.tools.catalog import (
    FINISH_SPEC,
    FINISH_TOOL_SOURCE,
    ROBOTICS_EXECUTABLE_SPECS,
    ROBOTICS_TOOL_SPECS,
)
from alphaapollo.domains.robotics.tools.control_arm import (
    CONTROL_ARM_ACTION_REQUIREMENTS,
    CONTROL_ARM_SPEC,
    EEF_POSE_WORLD_ACTION,
    DirectPoseTool,
)
from alphaapollo.domains.robotics.tools.executor import (
    RoboticsToolExecutor,
    build_robotics_tool_executors,
)
from alphaapollo.domains.robotics.tools.executor import (
    _merge_action_requirements as merge_action_requirements,
)
from alphaapollo.domains.robotics.tools.inspection import (
    BACK_PROJECT_SPEC,
    INSPECTION_TOOL_SOURCE,
    LOCATE_OBJECTS_SPEC,
    TRIANGULATE_SPEC,
    VIEW_CAMERA_META_SPEC,
    VIEW_ENV_STATE_SPEC,
    InspectionTools,
)
from alphaapollo.domains.robotics.tools.mcp import (
    MCPClientError,
    MCPPerceptionProvider,
    MCPProviderError,
    MCPToolClient,
    MCPVLAProvider,
    StreamableHTTPMCPClient,
)
from alphaapollo.domains.robotics.tools.observations import OBSERVATION_TOOL_SPECS
from alphaapollo.domains.robotics.tools.perception import (
    DETECT_OBJECTS_SPEC,
    SEGMENT_SPEC,
    PerceptionCapabilities,
    PerceptionProvider,
    PerceptionRequest,
    PerceptionResult,
    PerceptionTools,
    perception_tool_spec,
)
from alphaapollo.domains.robotics.tools.primitives import (
    MOVE_TO_SPEC,
    PICK_PLACE_SPEC,
    PRIMITIVE_ACTION_LAYOUT,
    PRIMITIVE_ACTION_REQUIREMENTS,
    PRIMITIVE_TOOL_SOURCE,
    RETREAT_SPEC,
    ROTATE_WRIST_SPEC,
    SET_GRIPPER_SPEC,
    PrimitiveFault,
    PrimitiveTools,
)
from alphaapollo.domains.robotics.tools.vla import (
    VLA_ACT_SPEC,
    VLAActTool,
    VLAProvider,
    VLARequest,
    VLAResult,
    vla_act_spec,
)

__all__ = [
    "ActionCapabilityError",
    "ActionCapabilityMatch",
    "CONTROL_ARM_SPEC",
    "CONTROL_ARM_ACTION_REQUIREMENTS",
    "DirectPoseTool",
    "OBSERVATION_TOOL_SPECS",
    "BACK_PROJECT_SPEC",
    "LOCATE_OBJECTS_SPEC",
    "DETECT_OBJECTS_SPEC",
    "FINISH_SPEC",
    "FINISH_TOOL_SOURCE",
    "EEF_POSE_WORLD_ACTION",
    "INSPECTION_TOOL_SOURCE",
    "InspectionTools",
    "MCPClientError",
    "MCPPerceptionProvider",
    "MCPProviderError",
    "MCPToolClient",
    "MCPVLAProvider",
    "MOVE_TO_SPEC",
    "PRIMITIVE_TOOL_SOURCE",
    "PRIMITIVE_ACTION_LAYOUT",
    "PRIMITIVE_ACTION_REQUIREMENTS",
    "PerceptionCapabilities",
    "PerceptionProvider",
    "PerceptionRequest",
    "PerceptionResult",
    "PerceptionTools",
    "perception_tool_spec",
    "PrimitiveFault",
    "PrimitiveTools",
    "RETREAT_SPEC",
    "ROBOTICS_EXECUTABLE_SPECS",
    "ROBOTICS_TOOL_SPECS",
    "PICK_PLACE_SPEC",
    "ROTATE_WRIST_SPEC",
    "RoboticsToolExecutor",
    "RobotActionRequirements",
    "SEGMENT_SPEC",
    "SET_GRIPPER_SPEC",
    "StreamableHTTPMCPClient",
    "TRIANGULATE_SPEC",
    "VIEW_CAMERA_META_SPEC",
    "VIEW_ENV_STATE_SPEC",
    "VLAActTool",
    "vla_act_spec",
    "VLAProvider",
    "VLARequest",
    "VLAResult",
    "VLA_ACT_SPEC",
    "build_robotics_tool_executors",
    "match_action_capabilities",
    "merge_action_requirements",
    "require_action_capabilities",
    "vla_action_requirements",
]
