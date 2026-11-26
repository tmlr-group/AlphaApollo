"""GPU-free contracts for the ALFWorld example and action projection."""

from pathlib import Path

from alphaapollo.tool_execution.environments.alfworld import alfworld_projection


def test_alfworld_example_config_uses_portable_data_root():
    config_path = (
        Path(__file__).resolve().parents[3]
        / "examples/software/alfworld/configs/alfworld_textworld.yaml"
    )
    config_text = config_path.read_text(encoding="utf-8")

    assert "/home/" not in config_text
    assert config_text.count("$ALFWORLD_DATA/") == 5


def test_alfworld_projection_validates_admissible_actions_without_mutating_input():
    responses = ["<think>open it</think><action>OPEN FRIDGE 1</action>"]
    original = list(responses)

    actions, valids = alfworld_projection(
        responses,
        action_pools=[["look", "open fridge 1"]],
    )

    assert responses == original
    assert actions == ["open fridge 1"]
    assert valids == [1]
    assert alfworld_projection(
        ["<think>guess</think><action>open oven 1</action>"],
        action_pools=[["look"]],
    )[1] == [0]
    assert alfworld_projection(
        ["<action>look</action>"],
        action_pools=[["look"]],
    )[1] == [0]

    actions, combined, format_valid, env_valid = alfworld_projection(
        ["<action>look</action>", "<think>guess</think><action>open oven 1</action>"],
        action_pools=[["look"], ["look"]],
        return_validity_details=True,
    )
    assert actions == ["look", "open oven 1"]
    assert combined == [0, 0]
    assert format_valid == [0, 1]
    assert env_valid == [1, 0]
