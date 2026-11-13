"""Schemas for tools owned by RobotEnvironment's public observation history."""

from alphaapollo.domains.robotics.tools._shared import object_schema
from alphaapollo.tool_execution.tools.base import ToolSpec

INSPECT_IMAGE_SPEC = ToolSpec(
    tool_id="inspect_image",
    description=(
        "Inspect an existing observation without moving the robot. Select a camera from "
        "visible_views and optionally crop its planner-visible upright image. bbox is "
        "[left, top, right, bottom] in normalized 0..1 coordinates of that observation, "
        "not pixels or coordinates from another frame. Omit bbox for the whole view. "
        "Crops are resized to a 512-pixel long edge; this adds no real detail. Costs a turn, "
        "zero simulator steps. Supply compare_to to see an earlier observation with the "
        "same crop first."
    ),
    parameters=object_schema(
        {
            "observation_id": {"type": "integer", "minimum": 0},
            "compare_to": {"type": "integer", "minimum": 0},
            "camera": {"type": "string"},
            "bbox": {
                "type": "array",
                "minItems": 4,
                "maxItems": 4,
                "items": {"type": "number", "minimum": 0, "maximum": 1},
            },
        },
        required=("observation_id", "camera"),
    ),
    source="AlphaApollo robotics observation tools",
)

REVIEW_HISTORY_SPEC = ToolSpec(
    tool_id="review_history",
    description=(
        "Review existing action-boundary observations from this episode without acting. "
        "Omit observation_ids to list the retained IDs, then request 1..4 IDs and one "
        "camera to compare labeled images, executed step counts and preceding tool names. "
        "Only the latest 32 distinct step-boundary observations are retained; no video "
        "between tool calls and no automatic progress or success inference is provided. "
        "Costs a turn, zero simulator steps."
    ),
    parameters=object_schema(
        {
            "observation_ids": {
                "type": "array",
                "minItems": 1,
                "maxItems": 4,
                "items": {"type": "integer", "minimum": 0},
            },
            "camera": {"type": "string"},
        }
    ),
    source="AlphaApollo robotics observation tools",
)

OBSERVATION_TOOL_SPECS = (INSPECT_IMAGE_SPEC, REVIEW_HISTORY_SPEC)
