# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Immutable robotics manifests and pure Episode resume validation.

Implementations are split by responsibility under ``planning._manifests``;
this module exposes the supported public import surface for those contracts.
"""

from alphaapollo.domains.robotics.planning._manifests.identity import (
    RoboticsRunManifest,
    robot_episode_fingerprint,
    robot_episode_plan_digest,
    validate_location_free_identity,
)
from alphaapollo.domains.robotics.planning._manifests.models import (
    EpisodeEvidenceRejection,
    EpisodeProjection,
    EvaluationEvidence,
)
from alphaapollo.domains.robotics.planning._manifests.payload import (
    build_episode_evidence_payload,
    project_episode_result,
)
from alphaapollo.domains.robotics.planning._manifests.schema import (
    ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION,
    ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION,
)
from alphaapollo.domains.robotics.planning._manifests.validation import (
    project_episode_evidence,
    validate_episode_evidence,
    validate_episode_projection,
)

__all__ = [
    "EpisodeEvidenceRejection",
    "EpisodeProjection",
    "EvaluationEvidence",
    "ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION",
    "ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION",
    "RoboticsRunManifest",
    "build_episode_evidence_payload",
    "project_episode_evidence",
    "project_episode_result",
    "robot_episode_fingerprint",
    "robot_episode_plan_digest",
    "validate_episode_evidence",
    "validate_episode_projection",
    "validate_location_free_identity",
]
