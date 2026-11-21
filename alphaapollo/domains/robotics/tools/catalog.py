"""Robotics tool declarations, including Environment-owned control and observation tools."""

from alphaapollo.domains.robotics.tools.act import ACT_SPEC
from alphaapollo.domains.robotics.tools.control_arm import CONTROL_ARM_SPEC
from alphaapollo.domains.robotics.tools.control_body import CONTROL_BODY_SPEC
from alphaapollo.domains.robotics.tools.grasp import GRASP_SPECS
from alphaapollo.domains.robotics.tools.inspection import (
    BACK_PROJECT_SPEC,
    LOCATE_OBJECTS_SPEC,
    VIEW_CAMERA_META_SPEC,
    VIEW_ENV_STATE_SPEC,
)
from alphaapollo.domains.robotics.tools.locate_tool import LOCATE_SPEC
from alphaapollo.domains.robotics.tools.navigation import NAVIGATE_TO_SPEC
from alphaapollo.domains.robotics.tools.observations import OBSERVATION_TOOL_SPECS
from alphaapollo.domains.robotics.tools.perception import DETECT_OBJECTS_SPEC, SEGMENT_SPEC
from alphaapollo.domains.robotics.tools.primitives import (
    MOVE_TO_SPEC,
    PICK_PLACE_SPEC,
    RETREAT_SPEC,
    ROTATE_WRIST_SPEC,
    SET_GRIPPER_SPEC,
)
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

ROBOTICS_EXPERIMENTAL_SPECS = (ACT_SPEC, LOCATE_SPEC)

DEFAULT_ROBOTICS_EXECUTABLE_SPECS = (
    CONTROL_ARM_SPEC,
    CONTROL_BODY_SPEC,
    NAVIGATE_TO_SPEC,
    VLA_ACT_SPEC,
    SEGMENT_SPEC,
    DETECT_OBJECTS_SPEC,
    VIEW_ENV_STATE_SPEC,
    VIEW_CAMERA_META_SPEC,
    BACK_PROJECT_SPEC,
    LOCATE_OBJECTS_SPEC,
    SET_GRIPPER_SPEC,
    RETREAT_SPEC,
    MOVE_TO_SPEC,
    PICK_PLACE_SPEC,
    ROTATE_WRIST_SPEC,
)
ROBOTICS_EXECUTABLE_SPECS = (*DEFAULT_ROBOTICS_EXECUTABLE_SPECS, *GRASP_SPECS)
ROBOTICS_TOOL_SPECS = (FINISH_SPEC, *ROBOTICS_EXECUTABLE_SPECS, *OBSERVATION_TOOL_SPECS)
