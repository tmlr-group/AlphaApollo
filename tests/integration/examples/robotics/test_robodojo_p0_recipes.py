"""A prompt ablation must not silently change execution, budgets or permissions."""

from copy import deepcopy
from pathlib import Path

from alphaapollo.workflows.config import compose_config_mapping
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared

RUNS = Path("examples/robotics/configs/runs")


def _compose(prepared, monkeypatch, tmp_path, name):
    audit = tmp_path / "audit"
    audit.mkdir(mode=0o700, exist_ok=True)
    monkeypatch.setenv("ALPHAAPOLLO_PI_AUDIT_DIR", str(audit))
    raw = compose_config_mapping(RUNS / name)
    config = parse_robotics_run_config(raw)
    validate_composition_config(config)
    return raw


def test_only_declared_variables_change(prepared, monkeypatch, tmp_path):
    c0, c1, c2a = [
        _compose(prepared, monkeypatch, tmp_path, name)
        for name in (
            "robodojo_p0_c0_vla.yaml",
            "robodojo_p0_c1_default.yaml",
            "robodojo_p0_c2a_l0.yaml",
        )
    ]
    assert c0["runtimes"]["robot_agent"]["options"]["tools"] == ["vla_act"]
    assert len(c1["runtimes"]["robot_agent"]["options"]["tools"]) == 9
    assert c1["driver"]["options"]["system_prompt"] != c2a["driver"]["options"]["system_prompt"]
    normalized = [deepcopy(raw) for raw in (c0, c1, c2a)]
    for raw in normalized:
        raw["execution"].pop("run_id")
    normalized[0]["runtimes"]["robot_agent"]["options"]["tools"] = normalized[1]["runtimes"][
        "robot_agent"
    ]["options"]["tools"]
    normalized[2]["driver"]["options"]["system_prompt"] = normalized[1]["driver"]["options"][
        "system_prompt"
    ]
    assert normalized[0] == normalized[1] == normalized[2]


def test_development_conditions_preserve_native_execution(prepared, monkeypatch, tmp_path):
    raw = _compose(prepared, monkeypatch, tmp_path, "robodojo_p0_c0_vla.yaml")
    native = compose_config_mapping(RUNS / "robodojo_pi05_direct.yaml")
    assert {
        k: v for k, v in raw["evaluation_profile"].items() if k != "episode_timeout_s"
    } == native["evaluation_profile"]
    assert raw["deployment"] == native["deployment"]
    assert raw["environment"] == native["environment"]
    assert raw["dataset"] == native["dataset"]
    assert raw["evaluation_profile"]["episode_timeout_s"] == 6000
    assert raw["execution"]["scope"] == "diagnostic"
    assert raw["execution"]["coverage"]["rollouts"] == [0]
    assert not raw["execution"]["resume"]
    session = raw["runtimes"]["robot_agent"]["options"]["session"]
    assert "max_tokens" not in session["sampling"]
    assert session["image_history_messages"] == 4
    assert session["context_limit"] == 131072
