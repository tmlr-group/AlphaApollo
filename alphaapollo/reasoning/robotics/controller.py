# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Supported import surface for one robotics evaluation Episode.

Implementation lives in ``_controller``; this module preserves public imports.
"""

from alphaapollo.reasoning.robotics._controller.contracts import (
    ActionAttemptEvidence,
    ActionEvidence,
    ActionPhase,
    DriverAttemptEvidence,
    DriverCallEvidence,
    DriverDecision,
    DriverRequest,
    DriverStopReason,
    EpisodeFailureStage,
    EpisodeOutcome,
    EpisodeResult,
    EpisodeSpec,
    EpisodeValidity,
    InteractiveRoboticsEvaluationMethod,
    RoboticsEvaluationMethod,
)
from alphaapollo.reasoning.robotics._controller.runner import run_robot_episode

__all__ = [
    "ActionEvidence",
    "ActionAttemptEvidence",
    "ActionPhase",
    "DriverCallEvidence",
    "DriverAttemptEvidence",
    "DriverDecision",
    "DriverRequest",
    "DriverStopReason",
    "EpisodeFailureStage",
    "EpisodeOutcome",
    "EpisodeResult",
    "EpisodeSpec",
    "EpisodeValidity",
    "InteractiveRoboticsEvaluationMethod",
    "RoboticsEvaluationMethod",
    "run_robot_episode",
]
