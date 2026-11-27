# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Stable imports for agent-visible robotics projection and multimodal view assembly.

Implementations are split by responsibility under ``environment._projection``;
this module is the supported public import surface for callers and tests.
"""

from alphacore.media import (
    MAX_MODEL_CONTENT_BLOCKS as MAX_MODEL_CONTENT_BLOCKS,
)
from alphacore.media import (
    MAX_MODEL_INLINE_IMAGE_DATA_CHARS as MAX_MODEL_INLINE_IMAGE_DATA_CHARS,
)
from alphacore.media import (
    MAX_MODEL_PROJECTED_CONTENT_CHARS as MAX_MODEL_PROJECTED_CONTENT_CHARS,
)

from alphaapollo.domains.robotics.environment._projection.images import (
    _upright_png as _upright_png,
)
from alphaapollo.domains.robotics.environment._projection.images import (
    load_observation_image_blocks,
)
from alphaapollo.domains.robotics.environment._projection.messages import (
    continuation_from_response,
    initial_model_content,
    project_model_action,
    project_model_response,
    robot_continuation_messages,
    tool_call_payload,
)
from alphaapollo.domains.robotics.environment._projection.observation import (
    agent_observation_payload,
    format_observation,
    observation_payload,
    observation_to_payload,
)
from alphaapollo.domains.robotics.environment._projection.observation import (
    attach_action_feedback as attach_action_feedback,
)
from alphaapollo.domains.robotics.environment._projection.observation import (
    direct_pose_proprioception as direct_pose_proprioception,
)
from alphaapollo.domains.robotics.environment._projection.tool_results import (
    MAX_CAMERA_META_RESULT_BYTES as MAX_CAMERA_META_RESULT_BYTES,
)
from alphaapollo.domains.robotics.environment._projection.tool_results import (
    MAX_PERCEPTION_RESULT_BYTES as MAX_PERCEPTION_RESULT_BYTES,
)
from alphaapollo.domains.robotics.environment._projection.tool_results import (
    MAX_REVIEW_RESULT_BYTES as MAX_REVIEW_RESULT_BYTES,
)
from alphaapollo.domains.robotics.environment._projection.tool_results import (
    MAX_WORKSPACE_RESULT_BYTES as MAX_WORKSPACE_RESULT_BYTES,
)
from alphaapollo.domains.robotics.environment._projection.tool_results import (
    _project_tool_result as _project_tool_result,
)
from alphaapollo.domains.robotics.environment._projection.tool_results import (
    agent_tool_response_payload,
    is_review_proposal,
    perception_overlay,
)

__all__ = [
    "agent_observation_payload",
    "agent_tool_response_payload",
    "continuation_from_response",
    "format_observation",
    "initial_model_content",
    "is_review_proposal",
    "load_observation_image_blocks",
    "observation_payload",
    "observation_to_payload",
    "perception_overlay",
    "project_model_action",
    "project_model_response",
    "robot_continuation_messages",
    "tool_call_payload",
]
