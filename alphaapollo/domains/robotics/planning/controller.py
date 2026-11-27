# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Execute exactly one profile-resolved robot evaluation Episode.

This module is the supported public import surface for the single-episode
robotics controller; implementations are split by responsibility under the
sibling private package ``_controller``:
- ``schemas``: enums, immutable Episode/Driver/Action contracts, and protocols.
- ``deadline``: POSIX wall-clock budget and model-call clock pausing.
- ``validation``: reset provenance auditing, backend invariant checks, and
  public DriverRequest projection.
- ``phases``: interactive and decision-mode execution loops and policy ledger
  projection.
- ``runner``: ``run_robot_episode``, ``iterate_robot_episode``, reset/settling,
  and capability preflight.
"""

from __future__ import annotations

import signal as signal
from uuid import uuid4 as uuid4

from alphaapollo.domains.robotics.planning._controller.phases import (
    _project_policy_evidence as _project_policy_evidence,
)
from alphaapollo.domains.robotics.planning._controller.runner import (
    iterate_robot_episode as iterate_robot_episode,
)
from alphaapollo.domains.robotics.planning._controller.runner import (
    run_robot_episode,
)
from alphaapollo.domains.robotics.planning._controller.schemas import (
    ActionAttemptEvidence,
    ActionEvidence,
    ActionPhase,
    DriverAttemptEvidence,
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

__all__ = [
    "ActionEvidence",
    "ActionAttemptEvidence",
    "ActionPhase",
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
