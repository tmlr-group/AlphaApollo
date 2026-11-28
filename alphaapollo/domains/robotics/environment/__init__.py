# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Robot environment: the agent-facing boundary for one manipulation episode."""

from alphaapollo.domains.robotics.environment.environment import RobotEnvironment
from alphaapollo.domains.robotics.environment.projection import (
    agent_observation_payload,
    agent_tool_response_payload,
    format_observation,
    observation_payload,
    observation_to_payload,
    project_model_action,
    robot_continuation_messages,
)
from alphaapollo.domains.robotics.runtime import (
    RobotBackend,
    RobotObservation,
    RobotTask,
)

__all__ = [
    "RobotBackend",
    "RobotEnvironment",
    "RobotObservation",
    "RobotTask",
    "agent_observation_payload",
    "agent_tool_response_payload",
    "format_observation",
    "observation_payload",
    "observation_to_payload",
    "project_model_action",
    "robot_continuation_messages",
]
