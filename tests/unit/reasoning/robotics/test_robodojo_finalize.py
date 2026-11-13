# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Native RoboDojo evidence reconciliation for episodes stopped before the horizon."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from alphaapollo.domains.robotics.planning.controller import (
    EpisodeFailureStage,
    EpisodeOutcome,
    EpisodeValidity,
)
from alphaapollo.domains.robotics.planning.robodojo import finalize_robodojo


@dataclass(frozen=True)
class _Result:
    validity: EpisodeValidity = EpisodeValidity.VALID
    outcome: EpisodeOutcome | None = EpisodeOutcome.FAILURE
    terminal_reason: str = "episode_wall_time_exhausted"
    failure_stage: EpisodeFailureStage | None = EpisodeFailureStage.DRIVER
    error: str | None = None
    policy_steps: int = 456
    execution_evidence: dict = field(default_factory=dict)
    spec: object = field(
        default_factory=lambda: SimpleNamespace(
            task=SimpleNamespace(backend_metadata={"max_episode_steps": 1100})
        )
    )


def _native(**changes):
    outcome = dict(
        status="incomplete",
        complete=False,
        valid_for_success_rate=False,
        state_uncertain=False,
        native_control_steps=456,
        native_step_limit=1100,
        native_success=False,
        reason="stopped_before_native_terminal",
    )
    outcome.update(changes)
    return {"native_outcome": outcome, "cleanup_errors": []}


def test_confirmed_stop_before_native_terminal_is_a_valid_failure():
    final = finalize_robodojo(_Result(), _native())

    assert final.validity is EpisodeValidity.VALID
    assert final.outcome is EpisodeOutcome.FAILURE
    assert final.terminal_reason == "episode_wall_time_exhausted"
    assert final.execution_evidence["robodojo"]["native_outcome"]["status"] == "incomplete"


@pytest.mark.parametrize(
    "changes",
    [
        {"state_uncertain": True},
        {"state_uncertain": None},
        {"native_control_steps": 455},
        {"native_success": True},
        {"status": "budget_censored"},
    ],
)
def test_unconfirmed_incomplete_episode_stays_excluded(changes):
    final = finalize_robodojo(_Result(), _native(**changes))

    assert final.validity is EpisodeValidity.EVIDENCE_INVALID
    assert final.outcome is None


def test_incomplete_native_episode_never_supports_a_success():
    final = finalize_robodojo(_Result(outcome=EpisodeOutcome.SUCCESS), _native())

    assert final.validity is EpisodeValidity.EVIDENCE_INVALID
    assert final.outcome is None
