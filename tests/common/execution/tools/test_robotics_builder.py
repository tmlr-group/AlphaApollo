"""Tool binding contracts using constructed episode and provider fixtures."""

from __future__ import annotations

import pytest

from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest, robotics
from alphaapollo.common.execution.tools.robotics import catalog, executor
from alphaapollo.common.execution.tools.robotics.review import ReviewedVLAControl
from alphaapollo.common.execution.tools.robotics.vla import MAX_ACTIONS_LIMIT
from tests.common.execution.tools.test_robotics_semantic import (
    _Backend,
    _episode,
    _PerceptionProvider,
    _VLAProvider,
)


def test_public_imports_keep_one_catalog_and_executor_implementation() -> None:
    assert robotics.RoboticsToolExecutor is executor.RoboticsToolExecutor
    assert robotics.build_robotics_tool_executors is executor.build_robotics_tool_executors
    for name in (
        "FINISH_SPEC",
        "FINISH_TOOL_SOURCE",
        "ROBOTICS_EXECUTABLE_SPECS",
        "ROBOTICS_TOOL_SPECS",
    ):
        assert getattr(robotics, name) is getattr(catalog, name)


def test_legacy_builder_keeps_full_catalog_defaults_and_shared_families() -> None:
    vla, perception = _VLAProvider(), _PerceptionProvider()
    episode = _episode(_Backend())
    handlers = robotics.build_robotics_tool_executors(
        episode=episode, vla_provider=vla, perception_provider=perception
    )
    assert list(handlers) == [spec.tool_id for spec in robotics.ROBOTICS_EXECUTABLE_SPECS]
    assert handlers["vla_act"].provider is vla
    assert handlers["vla_act"].default_max_actions == 25
    assert handlers["vla_act"].max_actions_limit == MAX_ACTIONS_LIMIT == 200
    assert handlers["segment"] is handlers["detect_objects"]
    assert handlers["segment"].provider is perception
    assert handlers["view_env_state"] is handlers["view_camera_meta"] is handlers["back_project"]
    assert handlers["set_gripper"] is handlers["retreat"] is handlers["move_to"]
    assert handlers["move_to"] is handlers["rotate_wrist"]
    with pytest.raises(TypeError):
        handlers["finish"] = handlers["vla_act"]
    dispatch = robotics.RoboticsToolExecutor(handlers)
    dispatch.close()
    dispatch.close()
    assert vla.closes == perception.closes == 1


@pytest.mark.parametrize(
    ("tool_ids", "expected_constructors", "expected_ids"),
    [
        ((), [], []),
        (("finish", "inspect_image", "review_history"), [], []),
        (("control_arm",), ["DirectPoseTool"], ["control_arm"]),
        (("set_gripper", "retreat", "finish"), ["PrimitiveTools"], ["set_gripper", "retreat"]),
        (
            ("view_env_state", "view_camera_meta"),
            ["InspectionTools"],
            ["view_env_state", "view_camera_meta"],
        ),
        (("segment", "detect_objects"), ["PerceptionTools"], ["segment", "detect_objects"]),
        (("vla_act",), ["VLAActTool"], ["vla_act"]),
    ],
)
def test_explicit_grants_construct_only_the_needed_family(
    monkeypatch: pytest.MonkeyPatch, tool_ids, expected_constructors, expected_ids
) -> None:
    constructed = []
    for name in (
        "DirectPoseTool",
        "PrimitiveTools",
        "InspectionTools",
        "PerceptionTools",
        "VLAActTool",
    ):
        constructor = getattr(executor, name)

        def record(*args, _name=name, _constructor=constructor, **kwargs):
            constructed.append(_name)
            return _constructor(*args, **kwargs)

        monkeypatch.setattr(executor, name, record)
    handlers = robotics.build_robotics_tool_executors(
        episode=_episode(_Backend()),
        tool_ids=tool_ids,
        vla_provider=_VLAProvider() if "vla_act" in tool_ids else None,
        perception_provider=_PerceptionProvider() if "segment" in tool_ids else None,
    )
    assert constructed == expected_constructors
    assert list(handlers) == expected_ids
    robotics.RoboticsToolExecutor(handlers).close()


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"tool_ids": ["unknown"]}, ValueError, "unknown tool ids"),
        ({"tool_ids": "vla_act"}, TypeError, "sequence"),
        ({"tool_ids": [1]}, TypeError, "strings"),
        ({"tool_ids": ["vla_act"]}, TypeError, "vla_provider"),
        ({"tool_ids": ["control_arm", "segment"]}, TypeError, "perception_provider"),
        (
            {"tool_ids": ["vla_act", "segment"], "vla_provider": _VLAProvider()},
            TypeError,
            "perception_provider",
        ),
        ({"vla_provider": _VLAProvider()}, TypeError, "perception_provider"),
        ({"perception_provider": _PerceptionProvider()}, TypeError, "vla_provider"),
        ({"tool_ids": [], "overrides": {"finish": object()}}, ValueError, "executable"),
        ({"tool_ids": [], "overrides": {"unknown": object()}}, ValueError, "executable"),
        ({"tool_ids": [], "overrides": {"vla_act": object()}}, ValueError, "ungranted"),
        (
            {"tool_ids": ["control_arm"], "overrides": {"control_arm": object()}},
            TypeError,
            "ToolExecutor",
        ),
    ],
)
def test_invalid_binding_fails_before_constructing_any_family(
    monkeypatch: pytest.MonkeyPatch, kwargs, error, message
) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("invalid bindings must fail before constructing any tool family")

    for name in (
        "DirectPoseTool",
        "PrimitiveTools",
        "InspectionTools",
        "PerceptionTools",
        "VLAActTool",
    ):
        monkeypatch.setattr(executor, name, forbidden)
    with pytest.raises(error, match=message):
        robotics.build_robotics_tool_executors(episode=_episode(_Backend()), **kwargs)


def test_vla_limits_reach_execution_and_reject_requests_above_the_bound() -> None:
    provider, backend = _VLAProvider(), _Backend()
    handlers = robotics.build_robotics_tool_executors(
        episode=_episode(backend),
        tool_ids=("vla_act",),
        vla_provider=provider,
        vla_default_max_actions=3,
        vla_max_actions_limit=5,
    )
    dispatch = robotics.RoboticsToolExecutor(handlers)
    try:
        response = dispatch.execute(
            ToolRequest(call_id="default", tool_id="vla_act", arguments={"instruction": "move"}),
            ExecutionContext(session_id="limits"),
        )
        assert response.exit_code == 0
        assert len(backend.calls) == 3
        assert provider.requests[0].max_actions == 3
        calls_before = len(provider.requests)
        response = dispatch.execute(
            ToolRequest(
                call_id="too-many",
                tool_id="vla_act",
                arguments={"instruction": "move", "max_actions": 6},
            ),
            ExecutionContext(session_id="limits"),
        )
        assert response.exit_code == 1
        assert len(provider.requests) == calls_before
        assert len(backend.calls) == 3
    finally:
        dispatch.close()
    assert provider.closes == 1


@pytest.mark.parametrize("default, maximum", [(0, 5), (6, 5), (3, 201)])
def test_invalid_vla_limits_fail_during_binding(default, maximum) -> None:
    with pytest.raises(ValueError, match="default_max_actions|max_actions_limit"):
        robotics.build_robotics_tool_executors(
            episode=_episode(_Backend()),
            tool_ids=("vla_act",),
            vla_provider=_VLAProvider(),
            vla_default_max_actions=default,
            vla_max_actions_limit=maximum,
        )


def test_reviewed_control_override_retains_one_shared_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _VLAProvider()
    episode = _episode(_Backend())
    reviewed = ReviewedVLAControl(provider, episode, "move", 2, lambda actions: {"steps": []})
    closes = []
    close = reviewed.close

    def record_close():
        closes.append(True)
        close()

    monkeypatch.setattr(reviewed, "close", record_close)
    handlers = robotics.build_robotics_tool_executors(
        episode=episode,
        tool_ids=("vla_act", "control_arm", "finish"),
        overrides={"vla_act": reviewed, "control_arm": reviewed},
    )
    assert handlers["vla_act"] is handlers["control_arm"] is reviewed
    dispatch = robotics.RoboticsToolExecutor(handlers)
    dispatch.close()
    dispatch.close()
    assert closes == [True]
    # Reviewed control borrows its provider; binding preserves that ownership.
    assert provider.closes == 0
