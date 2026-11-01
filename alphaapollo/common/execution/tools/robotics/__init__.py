"""Public Robotics tools; declarations live in catalog, binding and dispatch in executor."""

from __future__ import annotations

from alphaapollo.common.execution.robotics.protocol import (
    ActionCapabilityError,
    match_action_capabilities,
    require_action_capabilities,
    vla_action_requirements,
)
from alphaapollo.common.execution.robotics.schemas import (
    ActionCapabilityMatch,
    RobotActionRequirements,
)
from alphaapollo.common.execution.tools.robotics.catalog import (
    FINISH_SPEC,
    FINISH_TOOL_SOURCE,
    ROBOTICS_EXECUTABLE_SPECS,
    ROBOTICS_TOOL_SPECS,
)
from alphaapollo.common.execution.tools.robotics.control_arm import (
    CONTROL_ARM_ACTION_REQUIREMENTS,
    CONTROL_ARM_SPEC,
    EEF_POSE_WORLD_ACTION,
    DirectPoseTool,
)
from alphaapollo.common.execution.tools.robotics.executor import (
    RoboticsToolExecutor,
    build_robotics_tool_executors,
)
from alphaapollo.common.execution.tools.robotics.executor import (
    _merge_action_requirements as merge_action_requirements,
)
from alphaapollo.common.execution.tools.robotics.inspection import (
    BACK_PROJECT_SPEC,
    INSPECTION_TOOL_SOURCE,
    VIEW_CAMERA_META_SPEC,
    VIEW_ENV_STATE_SPEC,
    InspectionTools,
)
from alphaapollo.common.execution.tools.robotics.mcp import (
    MCPClientError,
    MCPPerceptionProvider,
    MCPProviderError,
    MCPToolClient,
    MCPVLAProvider,
    StreamableHTTPMCPClient,
)
from alphaapollo.common.execution.tools.robotics.observations import OBSERVATION_TOOL_SPECS
from alphaapollo.common.execution.tools.robotics.perception import (
    DETECT_OBJECTS_SPEC,
    SEGMENT_SPEC,
    PerceptionCapabilities,
    PerceptionProvider,
    PerceptionRequest,
    PerceptionResult,
    PerceptionTools,
    perception_tool_spec,
)
from alphaapollo.common.execution.tools.robotics.primitives import (
    MOVE_TO_SPEC,
    PRIMITIVE_ACTION_LAYOUT,
    PRIMITIVE_ACTION_REQUIREMENTS,
    PRIMITIVE_TOOL_SOURCE,
    RETREAT_SPEC,
    ROTATE_WRIST_SPEC,
    SET_GRIPPER_SPEC,
    PrimitiveFault,
    PrimitiveTools,
)
from alphaapollo.common.execution.tools.robotics.vla import (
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
    "ROTATE_WRIST_SPEC",
    "RoboticsToolExecutor",
    "RobotActionRequirements",
    "SEGMENT_SPEC",
    "SET_GRIPPER_SPEC",
    "StreamableHTTPMCPClient",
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
