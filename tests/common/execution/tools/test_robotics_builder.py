"""Tool binding contracts using constructed episode and provider fixtures."""

from __future__ import annotations

import pytest

from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest, robotics
from alphaapollo.common.execution.tools.robotics import catalog, executor
from alphaapollo.common.execution.tools.robotics.review import ReviewedVLAControl
from tests.common.execution.tools.test_robotics_semantic import (
    _Backend,
    _episode,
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


def test_ungranted_tool_never_reaches_a_handler() -> None:
    provider, backend = _VLAProvider(), _Backend()
    handlers = robotics.build_robotics_tool_executors(
        episode=_episode(backend), tool_ids=("vla_act",), vla_provider=provider
    )
    dispatch = robotics.RoboticsToolExecutor(handlers)
    try:
        with pytest.raises(ValueError, match="no robotics executor"):
            dispatch.execute(
                ToolRequest(call_id="ungranted", tool_id="segment", arguments={"query": "cup"}),
                ExecutionContext(session_id="grants"),
            )
        assert provider.requests == []
        assert backend.calls == []
    finally:
        dispatch.close()
    assert provider.closes == 1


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
