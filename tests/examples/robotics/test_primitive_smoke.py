"""Completion criteria for the real-simulator primitive diagnostic."""

import pytest

from examples.robotics.diagnostics.primitive_smoke import _tool_passed


@pytest.mark.parametrize(
    "tool,field",
    [
        ("control_arm", "command_completed"),
        ("control_body", "command_completed"),
        ("move_to", "reached"),
    ],
)
def test_smoke_requires_explicit_completion_for_each_tool(tool, field):
    def passed(result, exit_code=0):
        return _tool_passed({"tool": tool, "result": result, "exit_code": exit_code})

    assert passed({field: True})
    assert not passed({field: False, "stop_reason": "timeout"})
    assert not passed({})
    assert not passed({field: True}, exit_code=1)
