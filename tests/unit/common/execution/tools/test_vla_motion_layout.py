"""Layout, re-export, monkeypatch, and lazy-import tests for split vla and motion modules."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import get_type_hints

from alphacore.generation.vla.result import VLAResult

from alphaapollo.domains.robotics.runtime import (
    BackendRobotEpisode,
    EpisodeResetContext,
    RobotAction,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.domains.robotics.runtime.backends.fake import FakeBackend
from alphaapollo.domains.robotics.tools import vla
from alphaapollo.domains.robotics.tools._default_toolset import (
    _motion_gripper,
    _motion_kinematics,
    _motion_move,
    motion,
)
from alphaapollo.domains.robotics.tools._vla import (
    contracts as vla_contracts,
)
from alphaapollo.domains.robotics.tools._vla import (
    executor as vla_executor,
)
from alphaapollo.domains.robotics.tools._vla import (
    receipts as vla_receipts,
)
from alphaapollo.domains.robotics.tools._vla import (
    stepping as vla_stepping,
)
from alphaapollo.domains.robotics.tools._vla import (
    telemetry as vla_telemetry,
)
from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolRequest


class _MinimalVLAProvider:
    def predict(self, request: vla.VLARequest) -> VLAResult:
        return VLAResult(
            actions=tuple(
                RobotAction(kind="continuous", arguments={"values": [0.0] * 7})
                for _ in range(min(2, request.max_actions))
            ),
            provider="fake",
            model="fake-v1",
            metadata={"checkpoint": "fake"},
        )


def test_vla_facade_reexports_all_public_and_private_symbols() -> None:
    assert vla.__all__ == [
        "VLA_TOOL_SOURCE",
        "VLA_ACT_SPEC",
        "VLAActTool",
        "VLAProvider",
        "VLARequest",
        "VLAResult",
        "VLAStallPolicy",
        "detect_stall",
    ]
    assert vla.VLA_TOOL_SOURCE is vla_contracts.VLA_TOOL_SOURCE
    assert vla.MAX_ACTIONS_LIMIT == vla_contracts.MAX_ACTIONS_LIMIT
    assert vla.VLA_ACT_SPEC is vla_contracts.VLA_ACT_SPEC
    assert vla.vla_act_spec is vla_contracts.vla_act_spec
    assert vla.PolicyPredictionError is vla_contracts.PolicyPredictionError
    assert vla.VLARequest is vla_contracts.VLARequest
    assert vla.VLAProvider is vla_contracts.VLAProvider
    assert vla.VLAResult is VLAResult
    assert vla.VLAStallPolicy is vla_telemetry.VLAStallPolicy
    assert vla.detect_stall is vla_telemetry.detect_stall
    assert vla._lifted_arm is vla_telemetry._lifted_arm
    assert vla._measured_motion is vla_telemetry._measured_motion
    assert vla._chunk_motion_summary is vla_telemetry._chunk_motion_summary
    assert vla._VLACallState is vla_receipts._VLACallState
    assert vla._resolve_stop_reason is vla_receipts._resolve_stop_reason
    assert vla.VLAActTool is vla_executor.VLAActTool
    assert get_type_hints(vla.VLAProvider.predict) == {
        "request": vla.VLARequest,
        "return": VLAResult,
    }


def test_motion_facade_reexports_split_modules() -> None:
    assert motion.execute_move is _motion_move.execute_move
    assert motion._drive is _motion_move._drive
    assert motion._parse_move_args is _motion_move._parse_move_args
    assert motion._resolve_move_budget is _motion_move._resolve_move_budget
    assert motion._execute_move_legs is _motion_move._execute_move_legs
    assert motion._build_move_receipt is _motion_move._build_move_receipt

    assert motion.execute_grasp is _motion_gripper.execute_grasp
    assert motion.execute_release is _motion_gripper.execute_release
    assert motion.execute_wait is _motion_gripper.execute_wait
    assert motion._send is _motion_gripper._send
    assert motion._hold_steps is _motion_gripper._hold_steps
    assert motion._budget is _motion_gripper._budget
    assert motion._hold_targets is _motion_gripper._hold_targets
    assert motion._arms_argument is _motion_gripper._arms_argument
    assert motion._gripper_steps is _motion_gripper._gripper_steps
    assert motion._partial_opening_supported is _motion_gripper._partial_opening_supported

    assert motion._within_reach is _motion_kinematics._within_reach
    assert motion._departure is _motion_kinematics._departure
    assert motion._errors is _motion_kinematics._errors
    assert motion._interpolate is _motion_kinematics._interpolate
    assert motion._unreachable is _motion_kinematics._unreachable
    assert motion._reach_limit is _motion_kinematics._reach_limit


def test_vla_facade_monkeypatching_reaches_split_executor(monkeypatch) -> None:
    arm = {
        "joint_positions_rad": [0.0] * 6,
        "end_effector_position_m": [0.0, 0.0, 0.8],
        "end_effector_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        "end_effector_frame": "environment_origin",
        "gripper_opening": 0.5,
    }
    obs = RobotObservation(state={"arms": {"left": arm}})
    backend = FakeBackend(
        initial_observation=obs,
        transitions=(
            RobotTransition(
                observation=obs, steps_used=1, terminated=False, truncated=False, success=None
            ),
            RobotTransition(
                observation=obs, steps_used=2, terminated=False, truncated=False, success=None
            ),
        ),
    )
    episode = BackendRobotEpisode(
        backend=backend,
        task=RobotTask(
            task_id="t1",
            benchmark="fake",
            instruction="lift",
            environment_version="fake-1",
        ),
        reset_context=EpisodeResetContext("ep1", 0, 0),
    )
    episode.reset()

    seen_lifted: list[dict[str, float]] = []
    monkeypatch.setattr(vla, "jaw_openings_m", lambda _ep: {"left": 0.02})

    def fake_lifted(gaps, _obs, _closing):
        seen_lifted.append(dict(gaps))
        return "left"

    monkeypatch.setattr(vla, "_lifted_arm", fake_lifted)
    tool = vla.VLAActTool(
        provider=_MinimalVLAProvider(),
        episode=episode,
        action_receipts=True,
        measured_jaw_openings=True,
    )
    response = tool.execute(
        ToolRequest(
            call_id="lift-patch",
            tool_id="vla_act",
            arguments={"instruction": "lift", "max_actions": 4, "stop_when_object_lifted": True},
        ),
        ExecutionContext(session_id="s1", timeout_s=10, max_steps=10),
    )
    payload = json.loads(response.stdout)
    assert response.exit_code == 0
    assert payload["stop_reason"] == "object_lifted"
    assert payload["holding_arm"] == "left"
    assert payload["actions_executed"] == 1
    assert seen_lifted == [{"left": 0.02}]


def test_split_motion_modules_do_not_eagerly_import_scipy_or_facade() -> None:
    for mod in (motion, _motion_gripper, _motion_kinematics, _motion_move):
        source = Path(mod.__file__).read_text(encoding="utf-8")
        assert "tools.default_toolset" not in source
        assert "import default_toolset" not in source

    script = """
import sys
sys.modules['scipy'] = None
from alphaapollo.domains.robotics.tools._default_toolset import (
    _motion_gripper,
    _motion_kinematics,
    _motion_move,
    motion,
)
assert motion.execute_move is _motion_move.execute_move
print('OK')
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"


def test_decomposed_vla_and_motion_modules_stay_below_450_lines() -> None:
    modules = (
        vla,
        vla_contracts,
        vla_telemetry,
        vla_receipts,
        vla_stepping,
        vla_executor,
        motion,
        _motion_gripper,
        _motion_kinematics,
        _motion_move,
    )
    for mod in modules:
        lines = Path(mod.__file__).read_text(encoding="utf-8").splitlines()
        assert len(lines) < 450, f"{mod.__name__} has {len(lines)} lines (must be < 450)"
