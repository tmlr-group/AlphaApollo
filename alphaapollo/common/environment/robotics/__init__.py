# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Robot environment: the agent-facing boundary for one manipulation episode."""

from alphaapollo.common.environment.robotics._contracts import (
    RobotAction,
    RobotBackend,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.environment.robotics.environment import RobotEnvironment
from alphaapollo.common.environment.robotics.projection import (
    format_observation,
    observation_payload,
    observation_to_payload,
    project_model_action,
    robot_continuation_messages,
    tool_call_payload,
)

__all__ = [
    "RobotAction",
    "RobotBackend",
    "RobotEnvironment",
    "RobotObservation",
    "RobotResetResult",
    "RobotTask",
    "RobotTransition",
    "format_observation",
    "observation_payload",
    "observation_to_payload",
    "project_model_action",
    "robot_continuation_messages",
    "tool_call_payload",
]
