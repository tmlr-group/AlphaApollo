"""The full review candidate survives projection without provider/private data."""

import json

from alphaapollo.common.environment.robotics.projection import agent_tool_response_payload
from alphaapollo.common.execution.tools import ToolResponse


def test_full_candidate_is_public_and_provider_provenance_is_not():
    output = {
        "review_protocol": "gpt6_vla_review_v1",
        "phase": "proposed",
        "proposal_id": "current-observation-proposal",
        "episode_steps_used": 0,
        "simulator_steps_executed": 0,
        "candidate_actions": [
            {
                "kind": "continuous",
                "values": [0.123456] * 6 + [1],
                "provenance": {"bddl_file": "PRIVATE-CANARY"},
            }
            for _ in range(50)
        ],
        "preview": {
            "kind": "controller_targets",
            "frame": "world",
            "limitations": "Reference targets only, without contact prediction.",
            "steps": [
                {
                    "position": [0.123456 * i, 0.3, 0.4],
                    "quaternion_xyzw": [0, 0, 0, 1],
                    "gripper_closed": True,
                    "hidden_objects": "PRIVATE-CANARY",
                }
                for i in range(50)
            ],
            "backend_metadata": "PRIVATE-CANARY",
        },
        "previous_result": {
            "mode": "student",
            "actions_executed": 2,
            "assessment": {
                "execution_status": "progressing",
                "task_progress": {
                    "verified_completed": [],
                    "currently_attempting": "reach",
                    "remaining": ["grasp"],
                    "private_state": "PRIVATE-CANARY",
                },
                "backend_metadata": "PRIVATE-CANARY",
            },
            "inference_metadata": "PRIVATE-CANARY",
            "previous_result": {"private": "PRIVATE-CANARY"},
        },
        "inference_metadata": [{"hidden_state": "PRIVATE-CANARY"}],
    }
    response = ToolResponse(call_id="proposal", tool_id="vla_act", stdout=json.dumps(output))
    payload = agent_tool_response_payload(response)
    result = payload["result"]
    assert isinstance(result, dict)
    assert len(json.dumps(result)) > 1024
    assert len(result["candidate_actions"]) == len(result["preview"]["steps"]) == 50
    assert result["simulator_steps_executed"] == 0
    assert result["previous_result"]["assessment"]["task_progress"]["remaining"] == ["grasp"]
    assert "PRIVATE-CANARY" not in json.dumps(payload)


def test_normal_vla_feedback_does_not_gain_proposal_fields():
    response = ToolResponse(
        call_id="normal",
        tool_id="vla_act",
        stdout=json.dumps({"actions_executed": 3, "candidate_actions": ["PRIVATE-CANARY"]}),
    )
    assert agent_tool_response_payload(response)["result"] == {"actions_executed": 3}
