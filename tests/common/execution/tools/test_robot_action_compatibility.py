"""B-02 robot action requirement and pre-handler matching contracts."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

import pytest

from alphaapollo.common.execution.robotics import RobotActionCapabilities
from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.common.execution.tools.robotics import (
    EEF_POSE_WORLD_ACTION,
    PRIMITIVE_ACTION_LAYOUT,
    PRIMITIVE_ACTION_REQUIREMENTS,
    RoboticsToolExecutor,
    build_robotics_tool_executors,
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
from tests.common.execution.tools.test_robotics_semantic import _Backend, _episode


def test_public_action_exports_share_their_canonical_owners() -> None:
    from alphaapollo.common.execution import robotics
    from alphaapollo.common.execution.robotics import protocol, schemas
    from alphaapollo.common.execution.tools import robotics as tools
    from alphaapollo.common.execution.tools.robotics import control_arm, executor, primitives

    for name in ("RobotActionComponent", "RobotActionLayout", "RobotActionCapabilities"):
        assert getattr(robotics, name) is getattr(schemas, name)
    for name in ("RobotActionCapabilityProvider", "read_robot_action_capabilities"):
        assert getattr(robotics, name) is getattr(protocol, name)
    for name in ("RobotActionRequirements", "ActionCapabilityMatch"):
        assert getattr(tools, name) is getattr(schemas, name)
    for name in (
        "ActionCapabilityError",
        "match_action_capabilities",
        "require_action_capabilities",
        "vla_action_requirements",
    ):
        assert getattr(tools, name) is getattr(protocol, name)
    assert tools.PRIMITIVE_ACTION_LAYOUT is primitives.PRIMITIVE_ACTION_LAYOUT
    assert tools.PRIMITIVE_ACTION_REQUIREMENTS is primitives.PRIMITIVE_ACTION_REQUIREMENTS
    assert tools.CONTROL_ARM_ACTION_REQUIREMENTS is control_arm.CONTROL_ARM_ACTION_REQUIREMENTS
    assert tools.EEF_POSE_WORLD_ACTION == control_arm.EEF_POSE_WORLD_ACTION
    assert tools.merge_action_requirements is executor._merge_action_requirements


@dataclass
class _CapableBackend(_Backend):
    capabilities: RobotActionCapabilities | None = None

    def action_capabilities(self) -> RobotActionCapabilities | None:
        return self.capabilities


@dataclass
class _SpyExecutor:
    calls: int = 0

    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        self.calls += 1
        return ToolResponse(call_id=request.call_id, tool_id=request.tool_id, stdout="ok")

    def close(self) -> None:
        return None


def _request() -> ToolRequest:
    return ToolRequest(
        call_id="capability-check",
        tool_id="move_to",
        arguments={"x": 0.1, "y": 0.2, "z": 0.3},
    )


def test_same_shape_with_different_frame_is_incompatible() -> None:
    components = list(PRIMITIVE_ACTION_LAYOUT.components)
    components[0] = replace(components[0], frame="robot_base")
    same_shape_different_semantics = replace(
        PRIMITIVE_ACTION_LAYOUT,
        layout_id="same_shape_different_frame",
        components=tuple(components),
    )

    result = match_action_capabilities(
        PRIMITIVE_ACTION_REQUIREMENTS,
        RobotActionCapabilities(native_layout=same_shape_different_semantics),
    )

    assert result.compatible is False
    assert result.code == "robot_action_capability_mismatch"
    assert result.mismatches == (
        "native_layout.components.position.frame: expected 'world', got 'robot_base'",
    )


def test_missing_episode_capabilities_are_explicitly_incompatible() -> None:
    result = match_action_capabilities(PRIMITIVE_ACTION_REQUIREMENTS, None)

    assert result.compatible is False
    assert result.code == "robot_action_capabilities_unavailable"


def test_compatible_capabilities_reach_the_bound_handler() -> None:
    spy = _SpyExecutor()
    backend = _CapableBackend(
        capabilities=RobotActionCapabilities(native_layout=PRIMITIVE_ACTION_LAYOUT)
    )
    dispatch = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=_episode(backend),
            tool_ids=("move_to",),
            overrides={"move_to": spy},
        ),
        enforce_action_capabilities=True,
    )

    response = dispatch.execute(_request(), ExecutionContext(session_id="compatible"))

    assert response.exit_code == 0
    assert spy.calls == 1


def test_incompatible_capabilities_refuse_before_the_bound_handler() -> None:
    spy = _SpyExecutor()
    incompatible = replace(PRIMITIVE_ACTION_LAYOUT, control_mode="absolute")
    backend = _CapableBackend(capabilities=RobotActionCapabilities(native_layout=incompatible))
    dispatch = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=_episode(backend),
            tool_ids=("move_to",),
            overrides={"move_to": spy},
        ),
        enforce_action_capabilities=True,
    )

    response = dispatch.execute(_request(), ExecutionContext(session_id="incompatible"))
    payload = json.loads(response.stdout)

    assert response.exit_code == 1
    assert "robot_action_capability_mismatch" in payload["error"]
    assert payload["simulator_steps_executed"] == 0
    assert spy.calls == 0


def test_third_party_episode_without_optional_capabilities_is_refused_at_first_action() -> None:
    spy = _SpyExecutor()
    dispatch = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=_episode(_Backend()),
            tool_ids=("move_to",),
            overrides={"move_to": spy},
        ),
        enforce_action_capabilities=True,
    )

    response = dispatch.execute(_request(), ExecutionContext(session_id="missing"))

    assert response.exit_code == 1
    assert "robot_action_capabilities_unavailable" in json.loads(response.stdout)["error"]
    assert spy.calls == 0


def test_reviewed_control_requires_both_vla_layout_and_semantic_pose_action() -> None:
    class ProviderDeclaration:
        action_layout = PRIMITIVE_ACTION_LAYOUT

    spy = _SpyExecutor()
    backend = _CapableBackend(
        capabilities=RobotActionCapabilities(native_layout=PRIMITIVE_ACTION_LAYOUT)
    )
    dispatch = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=_episode(backend),
            tool_ids=("vla_act", "control_arm"),
            vla_provider=ProviderDeclaration(),
            overrides={"vla_act": spy, "control_arm": spy},
        ),
        enforce_action_capabilities=True,
    )
    request = ToolRequest(call_id="reviewed", tool_id="control_arm", arguments={})

    refused = dispatch.execute(request, ExecutionContext(session_id="reviewed"))

    assert refused.exit_code == 1
    assert "semantic_actions" in json.loads(refused.stdout)["error"]
    assert spy.calls == 0

    backend.capabilities = RobotActionCapabilities(
        native_layout=PRIMITIVE_ACTION_LAYOUT,
        semantic_actions=frozenset({EEF_POSE_WORLD_ACTION}),
    )
    accepted = dispatch.execute(request, ExecutionContext(session_id="reviewed"))

    assert accepted.exit_code == 0
    assert spy.calls == 1


def test_vla_override_without_adapter_requirement_is_refused_before_handler() -> None:
    spy = _SpyExecutor()
    backend = _CapableBackend(
        capabilities=RobotActionCapabilities(native_layout=PRIMITIVE_ACTION_LAYOUT)
    )
    dispatch = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=_episode(backend),
            tool_ids=("vla_act",),
            overrides={"vla_act": spy},
        ),
        enforce_action_capabilities=True,
    )

    response = dispatch.execute(
        ToolRequest(call_id="vla", tool_id="vla_act", arguments={}),
        ExecutionContext(session_id="vla"),
    )

    assert response.exit_code == 1
    assert "action_requirements_unavailable" in json.loads(response.stdout)["error"]
    assert spy.calls == 0


def test_preflight_refusal_records_zero_handler_and_backend_entries():
    from alphaapollo.common.execution.robotics.evidence import ExecutionJournal, execution_scope

    backend = _CapableBackend(capabilities=RobotActionCapabilities())
    episode = _episode(backend)
    spy = _SpyExecutor()
    executor = RoboticsToolExecutor(
        build_robotics_tool_executors(
            episode=episode,
            tool_ids=("move_to",),
            overrides={"move_to": spy},
        ),
        enforce_action_capabilities=True,
    )
    journal = ExecutionJournal("environment")
    with execution_scope(journal, "environment/request/1"):
        response = executor.execute(_request(), ExecutionContext(session_id="test"))
    assert response.exit_code != 0 and spy.calls == 0
    [row] = journal.snapshot()["occurrences"]
    assert row["kind"] == "capability_check" and row["compatible"] is False
    assert row["code"] == "robot_action_capability_mismatch"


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
