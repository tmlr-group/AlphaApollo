"""A/D recipes share body grants while declaring distinct VLA contracts."""

from pathlib import Path

import pytest

from alphaapollo.workflows._robotics.config import parse_robotics_run_config as parse_run_config
from alphaapollo.workflows._robotics.resources import validate_composition_config
from alphaapollo.workflows.config import compose_config_mapping


@pytest.mark.parametrize("reviewed", [False, True])
def test_agent_recipe_has_body_feedback_and_explicit_vla_contract(monkeypatch, reviewed):
    for name in (
        "ALPHAAPOLLO_ROBOCASA_DATASET",
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT",
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR",
    ):
        monkeypatch.setenv(name, "/tmp/body-config-test")
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "deepseek-flash")
    monkeypatch.setenv("ALPHAAPOLLO_ROBOCASA_TASK_UID", "composite_seen:0:DeliverStraw")
    monkeypatch.setenv("ALPHAAPOLLO_ROBOCASA_CKPT_IDENTITY", "test-checkpoint")
    path = (
        Path(__file__).parents[2]
        / "examples/robotics/configs/runs"
        / ("robocasa365_agent_reviewed.yaml" if reviewed else "robocasa365_agent_direct.yaml")
    )
    raw = compose_config_mapping(path)
    validate_composition_config(parse_run_config(raw))
    if reviewed:
        assert raw["deployment"]["type"] == "openpi"
        assert raw["driver"]["options"]["vla_review"] is True
        assert raw["driver"]["options"]["max_vla_actions"] == 15
        assert (
            raw["driver"]["options"]["system_prompt"]
            == compose_config_mapping(path.parent / "robotics_vla_review.yaml")["driver"][
                "options"
            ]["system_prompt"]
        )
    else:
        assert raw["deployment"] is None
        assert "max_vla_actions" not in raw["driver"]["options"]
    assert raw["runtimes"]["robot_agent"]["options"]["tools"] == [
        "control_arm",
        "control_body",
        *(["vla_act"] if reviewed else []),
    ]
    assert raw["environment"]["options"]["backend"]["type"] == "robocasa"
    assert "torso_joint_limits_m" in raw["driver"]["options"]["system_prompt"]
    assert "task_progress" in raw["driver"]["options"]["system_prompt"]
