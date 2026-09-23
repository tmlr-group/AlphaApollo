"""Robot action requirements published by the two supported OpenPI adapters."""

from dataclasses import replace

import pytest

from alphaapollo.common.execution.robotics import RobotActionCapabilities
from alphaapollo.common.execution.tools.robotics import (
    PRIMITIVE_ACTION_REQUIREMENTS,
    match_action_capabilities,
    vla_action_requirements,
)
from alphaapollo.common.generation.vla.adapters.libero_openpi import (
    LIBERO_OPENPI_ACTION_LAYOUT,
    LiberoOpenPIAdapter,
)
from alphaapollo.common.generation.vla.adapters.robocasa_openpi import (
    ROBOCASA_OPENPI_ACTION_LAYOUT,
    RoboCasaOpenPIAdapter,
)


def test_libero_adapter_declares_the_existing_seven_channel_osc_semantics() -> None:
    assert LiberoOpenPIAdapter.action_layout is LIBERO_OPENPI_ACTION_LAYOUT
    assert LIBERO_OPENPI_ACTION_LAYOUT.dimensions == 7
    assert tuple(component.name for component in LIBERO_OPENPI_ACTION_LAYOUT.components) == (
        "position",
        "rotation",
        "gripper",
    )
    assert match_action_capabilities(
        PRIMITIVE_ACTION_REQUIREMENTS,
        RobotActionCapabilities(native_layout=LIBERO_OPENPI_ACTION_LAYOUT),
    ).compatible


def test_robocasa_adapter_declares_the_official_twelve_channel_wrapper_order() -> None:
    assert RoboCasaOpenPIAdapter.action_layout is ROBOCASA_OPENPI_ACTION_LAYOUT
    assert ROBOCASA_OPENPI_ACTION_LAYOUT.dimensions == 12
    assert tuple(component.name for component in ROBOCASA_OPENPI_ACTION_LAYOUT.components) == (
        "position",
        "rotation",
        "gripper",
        "base_motion",
        "control_mode",
    )


@pytest.mark.parametrize(
    ("unit", "value_range", "compatible"),
    [
        ("normalized_command", (-1.0, 1.0), True),
        ("radian", (-1.0, 1.0), False),
        ("normalized_command", (-3.15, 3.15), False),
    ],
)
def test_robocasa_rotation_matches_controller_input_before_scaling(
    unit: str, value_range: tuple[float, float], compatible: bool
) -> None:
    # Constructed backend facts based on robosuite@5ce6643f's
    # controllers/config/robots/default_pandaomron.json: OSC inputs are [-1, 1];
    # only the controller scales rotation to [-0.5, 0.5] radians. Gym passes
    # these channels through. This fixture does not exercise a live simulator.
    native_layout = replace(
        ROBOCASA_OPENPI_ACTION_LAYOUT,
        components=tuple(
            replace(component, unit=unit, value_range=value_range)
            if component.name == "rotation"
            else component
            for component in ROBOCASA_OPENPI_ACTION_LAYOUT.components
        ),
    )

    result = match_action_capabilities(
        vla_action_requirements(RoboCasaOpenPIAdapter),
        RobotActionCapabilities(native_layout=native_layout),
    )

    assert result.compatible is compatible, result
