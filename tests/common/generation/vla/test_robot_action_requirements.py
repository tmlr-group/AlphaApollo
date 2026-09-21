"""Robot action requirements published by the two supported OpenPI adapters."""

from alphaapollo.common.execution.robotics import RobotActionCapabilities
from alphaapollo.common.execution.tools.robotics import (
    PRIMITIVE_ACTION_REQUIREMENTS,
    match_action_capabilities,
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
