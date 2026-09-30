"""The A recipe grants mobile-body control without introducing a VLA service."""

from pathlib import Path

from alphaapollo.workflows.config import compose_config_mapping, parse_run_config
from alphaapollo.workflows.resources import validate_composition_config


def test_agent_direct_recipe_has_body_feedback_and_no_vla(monkeypatch):
    for name in (
        "ALPHAAPOLLO_ROBOCASA_DATASET",
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT",
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR",
    ):
        monkeypatch.setenv(name, "/tmp/body-config-test")
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "deepseek-flash")
    monkeypatch.setenv("ALPHAAPOLLO_ROBOCASA_TASK_UID", "composite_seen:0:DeliverStraw")
    path = (
        Path(__file__).parents[2] / "examples/robotics/configs/runs/robocasa365_agent_direct.yaml"
    )
    raw = compose_config_mapping(path)
    validate_composition_config(parse_run_config(raw))
    assert raw["deployment"] is None
    assert raw["runtimes"]["robot_agent"]["options"]["tools"] == ["control_arm", "control_body"]
    assert raw["environment"]["options"]["backend"]["type"] == "robocasa"
    assert "torso_joint_positions_m" in raw["driver"]["options"]["system_prompt"]
    assert "max_vla_actions" not in raw["driver"]["options"]
