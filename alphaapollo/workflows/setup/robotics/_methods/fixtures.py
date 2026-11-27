# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Validate fake and replay Robotics evaluation fixture methods."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from alphaapollo.records.values import _thaw_json
from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    _closed_options,
    _non_empty_string_value,
)
from alphaapollo.workflows.setup.robotics._methods.specs import _robotics_workflow_digest

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.planning.controller import (
        InteractiveRoboticsEvaluationMethod,
        RoboticsEvaluationMethod,
    )


def _fake_evaluation_method_spec(resource: ResourceConfig) -> tuple[str, object]:
    """Parse and validate the fake method once at the composition boundary."""

    from alphaapollo.domains.robotics.planning import DriverDecision
    from alphaapollo.domains.robotics.runtime import RobotAction

    options = _closed_options(
        _thaw_json(resource.options),
        allowed={"actions", "stop_reason", "usage", "identity"},
        required={"identity"},
        where="driver.options",
    )
    identity = _non_empty_string_value(options["identity"], "driver.options.identity")
    raw_actions = options.get("actions", ())
    if isinstance(raw_actions, (str, bytes)) or not isinstance(raw_actions, Sequence):
        raise ConfigError("driver.options.actions must be a sequence")
    try:
        actions = tuple(
            RobotAction(
                kind=_non_empty_string_value(
                    item.get("kind"), f"driver.options.actions[{index}].kind"
                ),
                arguments=item.get("arguments", {}),
                provenance=item.get("provenance", {"provider": "fake-driver"}),
            )
            for index, item in enumerate(raw_actions)
            if isinstance(item, Mapping)
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid driver.options.actions: {exc}") from exc
    if len(actions) != len(raw_actions):
        raise ConfigError("driver.options.actions entries must be mappings")
    try:
        decision = DriverDecision(
            actions=actions,
            stop_reason=options.get("stop_reason"),
            usage=options.get("usage", {}),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid driver.options: {exc}") from exc
    return identity, decision


class _FakeEvaluationMethod:
    def __init__(self, decision: object) -> None:
        self._decision = decision

    def decide(self, _request: object) -> object:
        return self._decision

    def close(self) -> None:
        return None


def _build_fake_evaluation_method(
    resource: ResourceConfig,
) -> tuple[RoboticsEvaluationMethod | InteractiveRoboticsEvaluationMethod, Mapping[str, Any]]:
    fixture_identity, decision = _fake_evaluation_method_spec(resource)
    evaluation_method = _FakeEvaluationMethod(decision)
    decision_identity = {
        "actions": [action.to_dict() for action in decision.actions],
        "stop_reason": (None if decision.stop_reason is None else decision.stop_reason.value),
        "usage": dict(decision.usage),
    }
    return evaluation_method, {
        "driver": "fake",
        "fixture": fixture_identity,
        "decision_sha256": _robotics_workflow_digest(decision_identity),
    }


def _replay_method_spec(resource: ResourceConfig) -> object:
    """Load and verify the replay file once at the composition boundary."""

    from alphaapollo.domains.robotics.planning.methods.replay import load_replay_actions

    options = _closed_options(
        _thaw_json(resource.options),
        allowed={"actions", "actions_sha256"},
        required={"actions", "actions_sha256"},
        where="driver.options",
    )
    path = _non_empty_string_value(options["actions"], "driver.options.actions")
    if not Path(path).is_absolute():
        raise ConfigError("driver.options.actions must be an absolute path")
    digest = options["actions_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ConfigError("driver.options.actions_sha256 must be a SHA-256 digest")
    try:
        return load_replay_actions(path, expected_sha256=digest)
    except (OSError, ValueError, TypeError) as exc:
        raise ConfigError(f"invalid replay actions: {exc}") from exc


def _build_replay_evaluation_method(
    replay: object,
) -> tuple[InteractiveRoboticsEvaluationMethod, Mapping[str, Any]]:
    from alphaapollo.domains.robotics.planning.methods.replay import ReplayEvaluationMethod

    return ReplayEvaluationMethod(replay), {"driver": "replay", **replay.identity()}
