"""The four-tool recipe keeps RoboCasa geometry and inference contracts together."""

from pathlib import Path

from alphaapollo.workflows.config import compose_config_mapping, parse_run_config


def test_robocasa_v24_recipe_binds_four_tools_depth_and_native_profile(monkeypatch):
    for name in (
        "ALPHAAPOLLO_ROBOCASA_DATASET",
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT",
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR",
    ):
        monkeypatch.setenv(name, "/tmp/robocasa-config-test")
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_BASE_URL", "http://127.0.0.1:8101/v1")
    monkeypatch.setenv("ALPHAAPOLLO_AGENT_MODEL", "qwen-test")
    monkeypatch.setenv("ALPHAAPOLLO_ROBOCASA_CKPT_IDENTITY", "robocasa-test-checkpoint")
    monkeypatch.setenv("ALPHAAPOLLO_SAM3_ENDPOINT", "http://127.0.0.1:8503/mcp")
    path = (
        Path(__file__).parents[2]
        / "examples/robotics/configs/runs/robocasa365_openpi_pi05_v24.yaml"
    )
    raw = compose_config_mapping(path)
    parse_run_config(raw)
    backend = raw["environment"]["options"]["backend"]
    assert backend["type"] == "robocasa"
    assert backend["options"]["enable_depth"] is True
    agent = raw["runtimes"]["robot_agent"]["options"]
    assert agent["tools"] == ["vla_act", "view_env_state", "segment", "detect_objects"]
    assert agent["max_turns"] == 60
    assert agent["image_history_messages"] == 2
    assert (
        agent["sampling"]["provider_options"]["extra_body"]["chat_template_kwargs"][
            "enable_thinking"
        ]
        is False
    )
    assert raw["driver"]["options"]["max_vla_actions"] == 100
    assert raw["evaluation_profile"]["benchmark"] == "robocasa"
    assert raw["execution"]["coverage"] == {
        "suites": ["atomic_seen", "composite_seen", "composite_unseen"],
        "tasks": "all",
        "rollouts": "all",
    }
