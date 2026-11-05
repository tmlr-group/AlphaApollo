"""Native and external runtimes retain equivalent Environment transition evidence."""

import json
from dataclasses import asdict, dataclass
from typing import Any

import pytest

from alphaapollo.reasoning.agents.model.base import SamplingOptions
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.alphaapollo_agent_runtime import _normalize_transition
from alphaapollo.reasoning.runtime.evidence import (
    agent_trajectory_record,
    environment_transition_record,
)
from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
    normalize_environment_transition,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalRunOutcome, project_outcome
from alphaapollo.tool_execution.environments.base import EnvironmentTransition


@dataclass
class _StructuralTransition:
    observation: Any
    reward: float
    done: bool
    success: bool | None
    response_format_valid: bool
    env_action_valid: bool
    termination_reason: str | None
    metadata: dict[str, Any]
    previous_observation: Any | None
    raw_observation: Any | None
    executed_action: Any | None


def _transition() -> EnvironmentTransition:
    return EnvironmentTransition(
        observation="accepted",
        reward=0.5,
        done=True,
        success=True,
        termination_reason="completed",
        metadata={"source": "constructed compatibility fixture", "details": {"calls": 1}},
        previous_observation={"candidate": "parent"},
        raw_observation={"geometry": [1, 2]},
        executed_action={"candidate": "materialized answer"},
    )


@pytest.mark.parametrize("normalize", [_normalize_transition, normalize_environment_transition])
@pytest.mark.parametrize("form", ["legacy", "structural", "canonical"])
def test_runtime_transition_compatibility_preserves_fields_and_evidence(normalize, form):
    expected = _transition()
    if form == "legacy":
        value = expected.to_legacy_output()
        metadata = value["metadata"]
    elif form == "structural":
        value = _StructuralTransition(**asdict(expected))
        value.metadata.update(
            previous_observation="metadata parent",
            raw_observation="metadata observation",
            executed_action="metadata action",
        )
        metadata = value.metadata
    else:
        value = expected
        metadata = value.metadata

    transition = normalize(value)

    assert transition.executed_action == expected.executed_action
    assert transition.previous_observation == expected.previous_observation
    assert transition.raw_observation == expected.raw_observation
    record = json.loads(json.dumps(environment_transition_record(transition)))
    assert record["executed_action"] == expected.executed_action
    assert record["metadata"] == metadata
    if form == "canonical" and normalize is normalize_environment_transition:
        assert transition is value


@pytest.mark.parametrize("action", [{"candidate": "top-level answer"}, {}, None])
def test_external_legacy_top_level_action_takes_precedence(action):
    value = _transition().to_legacy_output()
    value["executed_action"] = action

    transition = normalize_environment_transition(value)

    assert transition.executed_action == action
    assert transition.metadata == value["metadata"]


def test_external_legacy_action_reaches_durable_evidence():
    value = _transition().to_legacy_output()

    transition = normalize_environment_transition(value)
    result = project_outcome(
        AgentTask(task_id="compatibility", system="Evaluate the candidate", prompt="Candidate"),
        ExternalRunOutcome(final_text="answer"),
        agent="fake",
        model="fake",
        sampling=SamplingOptions(temperature=1.0, max_tokens=1024),
        environment_mode="final_response",
        environment_transitions=[transition],
    )
    record = json.loads(json.dumps(agent_trajectory_record(result)))
    durable_transition = record["turns"][-1]["environment_transition"]

    assert durable_transition["executed_action"] == value["metadata"]["executed_action"]
