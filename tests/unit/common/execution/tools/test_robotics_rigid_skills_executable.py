"""Unit, relay-enforcing mock-robot, and Hydra composition tests for rigid_skills."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from alphaapollo.domains.robotics.environment import robot_relay
from alphaapollo.domains.robotics.skills import (
    OPT_IN_SKILLS,
    SKILLS_ROOT,
    discover_skills,
    inline_skills,
    skill_files,
    skills_identity,
)
from alphaapollo.domains.robotics.tools import default_toolset as dt
from alphaapollo.workflows.setup.robotics._methods import workspace as method_workspace
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from tests.integration.examples.robotics.test_robodojo_default_toolset_recipes import (
    _compose_v1,
    _validate,
)
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared

SKILL_DIR = SKILLS_ROOT / "rigid_skills"
SCRIPTS_DIR = SKILL_DIR / "scripts"
FAKE_ROBOT_DIR = Path(__file__).resolve().parent / "skill_fakes"
RUNS_DIR = Path("examples/robotics/configs/runs")
RIGID_SKILLS_RECIPE = "robodojo_default_toolset_programs_single_view_vla_skills_gpt.yaml"
CHAMPION_RECIPE = "robodojo_default_toolset_programs_single_view_vla_gpt.yaml"

# Faithful relay-enforcing fake robot wrapper (S11): enforces max_actions_per_call and
# stop_after_failure (matching robot_relay._failed_action + 2 recovery actions), raises
# RobotStop (a SystemExit subclass identical to _robot_module.RobotStop), and supports
# scripted partial_slip on move calls.
_RELAY_ROBOT_PY = """
import importlib.util
import json
import os
from pathlib import Path

_BASE_PATH = Path(os.environ["FAKE_ROBOT_BASE"])
_SPEC = importlib.util.spec_from_file_location("_fake_robot_base", _BASE_PATH)
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)

_CFG = json.loads(os.environ.get("FAKE_RELAY_CFG", "{}"))
_MAX_ACTIONS = int(_CFG.get("max_actions_per_call", 32))
_STOP_AFTER_FAILURE = bool(_CFG.get("stop_after_failure", True))
_STALL_TOL = 0.015
_RECOVERY_TOOLS = frozenset({"release", "move"})
_PARTIAL_SLIP = _CFG.get("partial_slip", {})
_AT_REACH_LIMIT = set(str(x) for x in _CFG.get("at_reach_limit_moves", []))
_STOP_ON_ACTION = _CFG.get("stop_on_action", {})
_STATE = {"actions": 0, "recovery_left": None, "move_calls": 0}


class RobotStop(SystemExit):
    def __init__(self, code, message):
        super().__init__(message)
        self.reason = code


def _failed_action(tool, result):
    arms = result.get("arms")
    arms_list = list(arms.values()) if isinstance(arms, dict) else []
    if tool == "grasp":
        return any(isinstance(a, dict) and a.get("contact") is False for a in arms_list)
    if tool != "move":
        return False
    if result.get("stop_reason") == "unreachable":
        return True
    if result.get("stop_reason") != "stalled":
        return False
    errs = [
        a.get("position_error_m")
        for a in arms_list
        if isinstance(a, dict) and "pose_reached" in a
    ]
    if not errs or any(not isinstance(e, (int, float)) for e in errs):
        return True
    return max(errs) > _STALL_TOL


def _admit(tool):
    next_idx = str(_STATE["actions"] + 1)
    if next_idx in _STOP_ON_ACTION:
        code = _STOP_ON_ACTION[next_idx]
        if code == "sys_exit_7":
            raise SystemExit(7)
        raise RobotStop(code, f"scripted {code}")
    if _STATE["actions"] >= _MAX_ACTIONS:
        raise RobotStop("action_limit", f"used all {_MAX_ACTIONS} robot actions")
    if _STATE["recovery_left"] is not None:
        if _STATE["recovery_left"] <= 0 or tool not in _RECOVERY_TOOLS:
            raise RobotStop("stopped_after_failure", "program stopped after failure")


def _record(tool, result):
    _STATE["actions"] += 1
    if _STATE["recovery_left"] is not None:
        _STATE["recovery_left"] -= 1
    elif _STOP_AFTER_FAILURE and _failed_action(tool, result):
        _STATE["recovery_left"] = 2
    return result


def move(targets, profile="approach", max_steps=24):
    _admit("move")
    _STATE["move_calls"] += 1
    res = _BASE.move(targets, profile=profile, max_steps=max_steps)
    delta = _PARTIAL_SLIP.get(str(_STATE["move_calls"]))
    if delta is not None and isinstance(res.get("arms"), dict):
        arm = targets[0]["arm"]
        if arm in res["arms"] and isinstance(res["arms"][arm].get("opening_m"), (int, float)):
            new_open = max(0.005, round(res["arms"][arm]["opening_m"] - float(delta), 4))
            res["arms"][arm]["opening_m"] = new_open
            _BASE._opening[arm] = new_open
    if str(_STATE["move_calls"]) in _AT_REACH_LIMIT and isinstance(res.get("arms"), dict):
        arm = targets[0]["arm"]
        if arm in res["arms"]:
            res["arms"][arm]["at_reach_limit"] = True
    return _record("move", res)


def grasp(arms, steps=10):
    _admit("grasp")
    return _record("grasp", _BASE.grasp(arms, steps=steps))


def release(arms, opening_m=None, steps=10):
    _admit("release")
    return _record("release", _BASE.release(arms, opening_m=opening_m, steps=steps))


def observe(cameras=None):
    _admit("observe")
    return _record("observe", _BASE.observe(cameras=cameras))


def wait(steps):
    _admit("wait")
    return _record("wait", _BASE.wait(steps))


above = _BASE.above
distance = _BASE.distance
top_down_pose = _BASE.top_down_pose
"""


def _run_skill(
    code: str,
    tmp_path: Path,
    scenario: dict | None = None,
    relay_cfg: dict | None = None,
) -> tuple[dict, list[dict]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    wrapper_dir = tmp_path / "_relay_fake"
    wrapper_dir.mkdir(exist_ok=True)
    (wrapper_dir / "robot.py").write_text(_RELAY_ROBOT_PY, encoding="utf-8")
    log_path = tmp_path / "robot_log.jsonl"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(wrapper_dir), str(SCRIPTS_DIR)])
    env["FAKE_ROBOT_BASE"] = str(FAKE_ROBOT_DIR / "robot.py")
    env["FAKE_ROBOT_SCENARIO"] = json.dumps(scenario or {})
    env["FAKE_RELAY_CFG"] = json.dumps(relay_cfg or {})
    env["FAKE_ROBOT_LOG"] = str(log_path)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    calls = (
        [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
        if log_path.exists()
        else []
    )
    return out, calls


def test_rigid_skills_is_opt_in_compact_and_zero_task_leakage():
    assert "rigid_skills" in OPT_IN_SKILLS
    default_names = [name for name, _ in discover_skills(SKILLS_ROOT)]
    assert "rigid_skills" not in default_names
    assert not any(path.startswith("skills/rigid_skills/") for path in skill_files(SKILLS_ROOT))

    entries = inline_skills(SKILLS_ROOT, names=["rigid_skills"])
    assert len(entries) == 1
    name, description, body = entries[0]
    assert name == "rigid_skills"
    assert description
    assert len(body) <= 325, f"API index too long ({len(body)} chars): {body!r}"
    assert len(body.split()) <= 35
    # Verify card explicitly documents action budget and required bottom_offset.
    assert "bottom_offset" in body
    assert "32/bash" in body

    lower = (description + "\n" + body).lower()
    for forbidden in (
        "tower",
        "block",
        "cushion",
        "number",
        "classify",
        "basket",
        "clothes",
        "fold",
        "t3",
        "t5",
        "t6",
        "t8",
        "t10",
    ):
        assert not re.search(rf"\b{re.escape(forbidden)}\b", lower), f"leaked {forbidden!r}"

    id_inline = skills_identity(SKILLS_ROOT, names=["rigid_skills"], mode="inline")
    id_pull = skills_identity(SKILLS_ROOT, names=["rigid_skills"], mode="pull")
    assert id_inline["names"] == ["rigid_skills"]
    assert id_inline["sha256"] != id_pull["sha256"]


def test_rigid_skills_constants_stay_synced_with_toolset_relay_and_recipe(tmp_path):
    """S12: pin shared physical/relay constants against DefaultToolset & RobotRelay."""

    code = (
        "import json, rigid_skills as rs\n"
        "print(json.dumps({\n"
        "  'TABLE_Z_M': rs.TABLE_Z_M,\n"
        "  'ARM_BASE_XY_M': rs.ARM_BASE_XY_M,\n"
        "  'MIN_HELD_OPENING_M': rs.MIN_HELD_OPENING_M,\n"
        "  'GRIPPER_MAX_OPENING_M': rs.GRIPPER_MAX_OPENING_M,\n"
        "  'STALL_TOLERANCE_M': rs.STALL_TOLERANCE_M,\n"
        "  'SET_MARGIN_M': rs.SET_MARGIN_M,\n"
        "  'DEFAULT_MAX_ACTIONS': rs.DEFAULT_MAX_ACTIONS,\n"
        "}))\n"
    )
    vals, _ = _run_skill(code, tmp_path)
    champion_yaml = yaml.safe_load((RUNS_DIR / CHAMPION_RECIPE).read_text(encoding="utf-8"))
    assert vals["TABLE_Z_M"] == dt.TABLE_HEIGHT_M
    assert vals["ARM_BASE_XY_M"]["left"][0] == dt.ARM_BASE_X_M["left"]
    assert vals["ARM_BASE_XY_M"]["right"][0] == dt.ARM_BASE_X_M["right"]
    assert vals["MIN_HELD_OPENING_M"] == dt.CONTACT_MIN_OPENING_M
    assert vals["GRIPPER_MAX_OPENING_M"] == dt.GRIPPER_MAX_OPENING_M
    assert vals["STALL_TOLERANCE_M"] == robot_relay.STALL_TOLERANCE_M
    assert vals["SET_MARGIN_M"] == dt.PROFILES["precision"]["tol_m"]
    assert (
        vals["DEFAULT_MAX_ACTIONS"]
        == champion_yaml["driver"]["options"]["workspace"]["robot_cli"]["max_actions_per_call"]
    )


def test_rigid_skills_pick_positional_numpy_guarded_open_and_holding_safety(tmp_path):
    # S13: positional args matching SKILL.md AND numpy array coordinates both work.
    code = (
        "import json, numpy as np\n"
        "from rigid_skills import pick\n"
        "print(json.dumps(pick('left', np.array([-0.12, 0.05, 0.805]), 1.57, 0.02)))\n"
    )
    res, calls = _run_skill(code, tmp_path / "open_np", {"gripper_settles": True})
    assert res["ok"] is True
    assert res["bottom_offset"] == pytest.approx(0.02, abs=1e-4)
    assert [c["tool"] for c in calls] == ["observe", "move", "move", "grasp", "move"]
    assert [c["arguments"]["profile"] for c in calls if c["tool"] == "move"] == [
        "approach",
        "precision",
        "precision",
    ]

    # S13: gripper partially closed (holding object, 0.03 m) -> pick refuses to blindly drop it!
    res, calls = _run_skill(
        code,
        tmp_path / "already_holding",
        {"holding": ["left"], "start_opening": {"left": 0.03}},
    )
    assert res["ok"] is False
    assert res["stage"] == "observe"
    assert res["reason"] == "already_holding"
    assert res["holding"] is True
    assert [c["tool"] for c in calls] == ["observe"]

    # Gripper closed empty (0.0 m) -> opens cleanly and picks thin object clamped to table floor.
    thin_code = (
        "import json\n"
        "from rigid_skills import pick\n"
        "print(json.dumps(pick('right', [0.10, 0.05, 0.775], 1.57, 0.02)))\n"
    )
    res, calls = _run_skill(
        thin_code,
        tmp_path / "closed_empty",
        {"start_opening": {"right": 0.0}, "gripper_settles": True},
    )
    assert res["ok"] is True
    assert res["bottom_offset"] == pytest.approx(0.004, abs=1e-4)
    assert [c["tool"] for c in calls] == ["observe", "release", "move", "move", "grasp", "move"]


def test_rigid_skills_s9_tall_object_no_6cm_truncation_and_upper_bound_error(tmp_path):
    """S9: 12 cm tall object gets exact 0.10 m bottom_offset (never clamped to 0.06 m);
    > 0.25 m fails explicitly instead of silently clamping."""

    tall_code = (
        "import json\n"
        "from rigid_skills import pick_and_place\n"
        "print(json.dumps(pick_and_place('left', [-0.12, 0.05, 0.885], [0.05, 0.10, 0.765])))\n"
    )
    res, calls = _run_skill(tall_code, tmp_path / "tall_12cm", {"gripper_settles": True})
    assert res["ok"] is True
    assert res["bottom_offset"] == pytest.approx(0.10, abs=1e-4)
    # set_z = 0.765 + 0.10 + 0.005 = 0.870 (exact object bottom clearance, no 3.7 cm crash!)
    assert res["set_z"] == pytest.approx(0.870, abs=1e-4)
    assert len(calls) <= 10

    too_tall_code = (
        "import json\n"
        "from rigid_skills import pick\n"
        "print(json.dumps(pick('left', [-0.12, 0.05, 1.08], depth=0.02)))\n"
    )
    res, _ = _run_skill(too_tall_code, tmp_path / "too_tall", {"gripper_settles": True})
    assert res["ok"] is False
    assert res["stage"] == "grasp"
    assert res["holding"] is True
    assert "exceeds max 0.25m" in res["reason"]


def test_rigid_skills_s10_place_requires_bottom_offset_and_preserves_current_yaw(tmp_path):
    """S10: standalone place() requires bottom_offset and defaults yaw=None to current yaw."""

    missing_offset = (
        "import json\n"
        "from rigid_skills import place\n"
        "try:\n"
        "    place('left', [0.05, 0.12, 0.845])\n"
        "except TypeError as exc:\n"
        "    print(json.dumps({'err': str(exc)}))\n"
    )
    res, calls = _run_skill(missing_offset, tmp_path / "missing_offset")
    assert "bottom_offset" in res["err"]
    assert calls == []

    # Standalone place in a 2nd bash program with non-pi/2 current yaw (0.42 rad) -> preserves 0.42!
    # Target [-0.15, -0.15] is within mid-workspace (r = 0.335 m <= 0.42 m), so no retract.
    preserve_yaw = (
        "import json\n"
        "from rigid_skills import place\n"
        "print(json.dumps(place('left', [-0.15, -0.15, 0.845], 0.02, park=True)))\n"
    )
    res, calls = _run_skill(
        preserve_yaw,
        tmp_path / "preserve_yaw",
        {
            "holding": ["left"],
            "start_pose": {"left": [-0.20, -0.15, 0.835, 0.0, 1.5708, 0.42]},
            "gripper_settles": True,
        },
    )
    assert res["ok"] is True
    assert res["stage"] == "park"
    assert res["yaw"] == pytest.approx(0.42, abs=1e-4)
    assert res["set_z"] == pytest.approx(0.870, abs=1e-4)
    moves = [c["arguments"] for c in calls if c["tool"] == "move"]
    assert moves[1]["targets"][0]["pose"][5] == pytest.approx(0.42, abs=1e-4)
    assert moves[2]["targets"][0]["pose"][:3] == pytest.approx([-0.15, -0.15, 0.870], abs=1e-4)
    # Pure vertical depart before parking at home_pose.
    assert moves[3]["targets"][0]["pose"][:2] == pytest.approx([-0.15, -0.15], abs=1e-4)
    assert moves[4]["targets"][0]["pose"] == pytest.approx([-0.30, -0.35, 0.92, 0.0, 0.0, 0.0])

    # S13: when cur_z is already >= set_z + CARRY_CLEAR_MARGIN_M, carry_up MUST be skipped!
    no_carry_up = (
        "import json\n"
        "from rigid_skills import place\n"
        "print(json.dumps(place('left', [-0.15, -0.15, 0.765], 0.02)))\n"
    )
    res, calls = _run_skill(
        no_carry_up,
        tmp_path / "skip_carry_up",
        {
            "holding": ["left"],
            "start_pose": {"left": [-0.20, -0.15, 0.90, 0.0, 1.5708, 0.42]},
            "gripper_settles": True,
        },
    )
    assert res["ok"] is True
    assert [s["stage"] for s in res["stages"]] == ["observe", "above", "set", "release", "depart"]
    assert len(calls) == 5


def test_rigid_skills_s8_s11_three_consecutive_pnp_within_32_actions_and_budget_guard(tmp_path):
    """S8 & S11: 3 consecutive pick_and_place calls succeed inside the 32-action relay limit
    (both without park and with park=True), and a 4th call stops cleanly at stage='budget'
    with exit code 0 instead of hitting RobotStop('action_limit') mid-carry."""

    # Mid-workspace table-level objects (r <= 0.42 m): 9 + 8 + 8 = 25 actions, 4th blocked cleanly
    # under max_actions=30 (or 3 objects + park=True = 28 actions <= 32).
    code_3_plus_4 = (
        "import json\n"
        "from rigid_skills import pick_and_place\n"
        "out = [\n"
        "  pick_and_place('left', [-0.25, -0.15, 0.805], [-0.15, -0.10, 0.765], max_actions=30),\n"
        "  pick_and_place('left', [-0.20, -0.15, 0.805], [-0.12, -0.10, 0.765], max_actions=30),\n"
        "  pick_and_place('left', [-0.15, -0.15, 0.805], [-0.09, -0.10, 0.765], max_actions=30),\n"
        "  pick_and_place('left', [-0.12, -0.15, 0.805], [-0.06, -0.10, 0.765], max_actions=30),\n"
        "]\n"
        "print(json.dumps(out))\n"
    )
    out, calls = _run_skill(
        code_3_plus_4,
        tmp_path / "three_no_park",
        {"gripper_settles": True},
        {"max_actions_per_call": 30, "stop_after_failure": True},
    )
    assert [r["ok"] for r in out[:3]] == [True, True, True]
    assert out[0]["actions_used"] <= 9
    assert out[1]["actions_used"] <= 8
    assert out[2]["actions_used"] <= 8
    assert len(calls) <= 25
    # 4th call refused cleanly BEFORE touching the robot, with per-call actions_used == 0.
    assert out[3]["ok"] is False
    assert out[3]["stage"] == "budget"
    assert out[3]["stop_reason"] == "action_budget"
    assert out[3]["actions_used"] == 0
    assert out[3]["session_actions"] == len(calls)

    # Even with park=True on all 3 objects, all 3 complete within 32 relay actions!
    code_3_park = (
        "import json\n"
        "from rigid_skills import pick_and_place\n"
        "out = [\n"
        "  pick_and_place('left', [-0.25, -0.15, 0.805], [-0.15, -0.10, 0.765], park=True),\n"
        "  pick_and_place('left', [-0.20, -0.15, 0.805], [-0.12, -0.10, 0.765], park=True),\n"
        "  pick_and_place('left', [-0.15, -0.15, 0.805], [-0.09, -0.10, 0.765], park=True),\n"
        "]\n"
        "print(json.dumps(out))\n"
    )
    out_p, calls_p = _run_skill(
        code_3_park,
        tmp_path / "three_with_park",
        {"gripper_settles": True},
        {"max_actions_per_call": 32, "stop_after_failure": True},
    )
    assert [r["ok"] for r in out_p] == [True, True, True]
    assert len(calls_p) <= 29


def test_rigid_skills_s11_relay_stop_after_failure_partial_slip_errors_and_episode_end(tmp_path):
    """S11: exercise stop_after_failure, RobotStop, partial slip, raise/refused, episode end,
    and place-side failures under the real relay counting rules."""

    pick_code = (
        "import json; from rigid_skills import pick; "
        "print(json.dumps(pick('left', [-0.12, 0.05, 0.805])))"
    )

    # 1. Approach unreachable under stop_after_failure -> stops immediately, 0 recovery calls.
    res, calls = _run_skill(
        pick_code,
        tmp_path / "unreach",
        {"move": {"1": "unreachable"}},
        {"stop_after_failure": True},
    )
    assert res["ok"] is False and res["stage"] == "approach" and res["stop_reason"] == "unreachable"
    assert [c["tool"] for c in calls] == ["observe", "move"]

    # 2. Hard descend stall (> 0.015 m) -> 1 recovery rise, stays under 2-action recovery cap.
    res, calls = _run_skill(
        pick_code,
        tmp_path / "desc_stall",
        {"move": {"2": "stalled"}, "stall_error_m": 0.04},
        {"stop_after_failure": True},
    )
    assert res["ok"] is False and res["stage"] == "descend"
    assert [c["tool"] for c in calls] == ["observe", "move", "move", "move"]

    # 3. Grasp no_contact -> release + vertical rise (exactly 2 recovery actions, no RobotStop).
    res, calls = _run_skill(
        pick_code,
        tmp_path / "nocontact",
        {"grasp": {"1": "no_contact"}},
        {"stop_after_failure": True},
    )
    assert res["ok"] is False and res["stage"] == "grasp" and res["reason"] == "no_contact"
    assert [c["tool"] for c in calls] == ["observe", "move", "move", "grasp", "release", "move"]

    # 4. Partial slip on lift (opening shrinks >= 0.004 m while staying > 0.004 m) -> backs off!
    res, calls = _run_skill(
        pick_code,
        tmp_path / "partial_slip",
        {"gripper_settles": True},
        {"stop_after_failure": True, "partial_slip": {"3": 0.006}},
    )
    assert res["ok"] is False and res["stage"] == "lift" and res["reason"] == "slipped"
    assert [c["tool"] for c in calls][-2:] == ["release", "move"]

    # 5. RobotStop('action_limit') mid-sequence (3-action relay cap vs skill max_actions=32)
    # -> caught cleanly instead of crashing with SystemExit(1)!
    res, _ = _run_skill(
        pick_code,
        tmp_path / "robot_stop",
        {"gripper_settles": True},
        {"max_actions_per_call": 3, "stop_after_failure": True},
    )
    assert res["ok"] is False
    assert res["stop_reason"] == "action_limit"

    # 6. Robot call raises exception or is refused -> clean ok=False without crashing.
    res, _ = _run_skill(pick_code, tmp_path / "raise", {"move": {"1": "raise"}})
    assert res["ok"] is False and res["stage"] == "approach" and "ConnectionError" in res["reason"]

    res, _ = _run_skill(pick_code, tmp_path / "refused", {"move": {"1": "refused"}})
    assert res["ok"] is False and res["stage"] == "approach" and "bad_argument" in res["reason"]

    # 7. Episode ends mid-skill -> stops immediately with episode_ended, no extra calls.
    res, _ = _run_skill(pick_code, tmp_path / "ep_end", {"steps_remaining": 5})
    assert res["ok"] is False and res["stop_reason"] == "episode_ended"

    # 8. Place-side failures: above drop, set stall (holds!), release timeout, depart stall.
    place_code = (
        "import json; from rigid_skills import place; "
        "print(json.dumps(place('left', [-0.15, -0.15, 0.80], 0.02)))"
    )
    base_hold = {
        "holding": ["left"],
        "start_pose": {"left": [-0.20, -0.15, 0.92, 0.0, 1.5708, 1.5708]},
    }
    res, calls = _run_skill(
        place_code, tmp_path / "place_drop", {**base_hold, "move": {"1": "drop"}}
    )
    assert res["ok"] is False and res["stage"] == "above" and res["reason"] == "slipped"

    res, calls = _run_skill(
        place_code,
        tmp_path / "place_set_stall",
        {**base_hold, "move": {"2": "stalled"}, "stall_error_m": 0.04},
        {"stop_after_failure": True},
    )
    assert res["ok"] is False and res["stage"] == "set" and res["holding"] is True
    assert "release" not in [c["tool"] for c in calls]

    # Gentle set stall (<= 0.015 m) succeeds and completes release + depart!
    res, _ = _run_skill(
        place_code,
        tmp_path / "place_gentle_stall",
        {**base_hold, "move": {"2": "stalled"}, "stall_error_m": 0.01, "gripper_settles": True},
        {"stop_after_failure": True},
    )
    assert res["ok"] is True and res["stage"] == "depart"

    res, _ = _run_skill(
        place_code, tmp_path / "place_rel_timeout", {**base_hold, "release": {"1": "timeout"}}
    )
    assert res["ok"] is False and res["stage"] == "release"

    # Place carry_up unreachable & depart stalled.
    res, _ = _run_skill(
        place_code,
        tmp_path / "place_carry_up_fail",
        {
            "holding": ["left"],
            "start_pose": {"left": [-0.20, -0.15, 0.82, 0.0, 1.5708, 1.5708]},
            "move": {"1": "unreachable"},
        },
        {"stop_after_failure": True},
    )
    assert res["ok"] is False and res["stage"] == "carry_up" and res["stop_reason"] == "unreachable"

    res, _ = _run_skill(
        place_code,
        tmp_path / "place_depart_stall",
        {**base_hold, "move": {"3": "stalled"}, "stall_error_m": 0.04, "gripper_settles": True},
        {"stop_after_failure": True},
    )
    assert res["ok"] is False and res["stage"] == "depart" and res["stop_reason"] == "stalled"


def test_rigid_skills_pr_review_regressions(tmp_path):
    """Regressions found in the rigid-skills code review (majors 1-3, minors 1-4)."""

    # Major #1: exact SKILL.md signatures (positional + keyword-only park) + single-use generators.
    sig_code = (
        "import json\n"
        "from rigid_skills import pick, place, pick_and_place\n"
        "g = pick('left', [-0.15, 0.05, 0.805], 1.57, 0.02)\n"
        "p = place('left', [0.02, 0.10, 0.765], g['bottom_offset'], 1.57, park=True)\n"
        "pp = pick_and_place('right', (v for v in [0.15, 0.05, 0.805]), "
        "(v for v in [0.05, 0.10, 0.765]), 1.57, 1.57, park=True)\n"
        "print(json.dumps({'g': g['ok'], 'p': p['ok'], 'pp': pp['ok']}))\n"
    )
    res, _ = _run_skill(sig_code, tmp_path / "sig_alt_arms", {"gripper_settles": True})
    assert res == {"g": True, "p": True, "pp": True}

    # Major #2: recovery hitting action_limit must NOT overwrite stop_reason to episode_ended;
    # non-allowlisted RobotStop codes (deadline_exhausted) must be preserved verbatim.
    rec_limit_code = (
        "import json; from rigid_skills import pick; "
        "print(json.dumps(pick('left', [-0.12, 0.05, 0.805], max_actions=5)))"
    )
    res, _ = _run_skill(
        rec_limit_code,
        tmp_path / "rec_action_limit",
        {"move": {"2": "stalled"}, "stall_error_m": 0.04},
        {"max_actions_per_call": 3, "stop_after_failure": True},
    )
    assert res["ok"] is False
    assert res["stage"] == "descend"
    assert res["stop_reason"] == "stalled"

    deadline_code = (
        "import json; from rigid_skills import pick; "
        "print(json.dumps(pick('left', [-0.12, 0.05, 0.805])))"
    )
    res, _ = _run_skill(
        deadline_code,
        tmp_path / "deadline",
        {},
        {"stop_on_action": {"2": "deadline_exhausted"}},
    )
    assert res["ok"] is False
    assert res["stop_reason"] == "deadline_exhausted"

    # Regular SystemExit (without .reason) must propagate, never be swallowed.
    env_dir = tmp_path / "sys_exit"
    env_dir.mkdir(parents=True, exist_ok=True)
    wrapper_dir = env_dir / "_relay_fake"
    wrapper_dir.mkdir(exist_ok=True)
    (wrapper_dir / "robot.py").write_text(_RELAY_ROBOT_PY, encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(wrapper_dir), str(SCRIPTS_DIR)])
    env["FAKE_ROBOT_BASE"] = str(FAKE_ROBOT_DIR / "robot.py")
    env["FAKE_ROBOT_SCENARIO"] = "{}"
    env["FAKE_RELAY_CFG"] = json.dumps({"stop_on_action": {"2": "sys_exit_7"}})
    proc = subprocess.run(
        [sys.executable, "-c", deadline_code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 7

    # RobotStop('stopped_after_failure') triggered on a 2nd pick() after a 1st pick() failed grasp.
    saf_code = (
        "import json; from rigid_skills import pick\n"
        "r1 = pick('left', [-0.12, 0.05, 0.805])\n"
        "r2 = pick('left', [-0.12, 0.05, 0.805])\n"
        "print(json.dumps({'r1': r1['stage'], 'r2_stop': r2['stop_reason']}))\n"
    )
    res, _ = _run_skill(
        saf_code,
        tmp_path / "stopped_after_failure",
        {"grasp": {"1": "no_contact"}},
        {"stop_after_failure": True},
    )
    assert res == {"r1": "grasp", "r2_stop": "stopped_after_failure"}

    # Major #3: pick_and_place where pick() uses a max_steps retry pushing place() into budget
    # must report exact per-call actions_used (not double-counted session_actions).
    retry_budget_code = (
        "import json; from rigid_skills import pick_and_place\n"
        "r = pick_and_place('left', [-0.20, -0.15, 0.805], [-0.15, -0.10, 0.765], max_actions=9)\n"
        "print(json.dumps(r))\n"
    )
    res, calls = _run_skill(
        retry_budget_code,
        tmp_path / "retry_budget",
        {"move": {"1": "max_steps"}, "gripper_settles": True},
        {"max_actions_per_call": 9, "stop_after_failure": True},
    )
    assert res["ok"] is False
    assert res["stage"] == "place:budget"
    assert res["place"]["actions_used"] == 0
    assert res["actions_used"] == len(calls) <= 9

    # Quiet episode end (stop_reason='reached' + episode_ended=True) reports episode_ended.
    res, _ = _run_skill(
        deadline_code,
        tmp_path / "quiet_end",
        {"move": {"1": "done"}, "quiet_end": "flag"},
    )
    assert res["ok"] is False
    assert res["stop_reason"] == "episode_ended"
    assert res["reason"] == "episode_ended"


def test_rigid_skills_reach_envelope_clamp_skip_carry_up_and_far_reach_retract(tmp_path):
    """Kinematic reach-envelope safety & efficiency regressions:
    1) Spherical top-down ceiling clamps approach_z/above_z/depart_z at far reach (r ~ 0.46 m)
       below the ARX-X5 straight-elbow singularity shell while preserving >= 3 cm clearance.
    2) Table-level pick_and_place skips redundant carry_up; elevated stacking runs carry_up
       clamped safely at the pickup radius.
    3) Far-reach place (r > 0.42 m) and unexpected at_reach_limit depart pull radially inward
       to r = 0.36 m at pitch = pi/2 (both standalone and before park=True).
    4) 3 consecutive far-reach pick_and_place calls stay within the 32-action relay cap.
    """

    import math

    # 1. Far-reach pick + place (left base = (-0.30, -0.45); (-0.02, -0.09) -> r = 0.4561 m).
    # Safe cap at r = 0.4561 m: 0.60 + sqrt(0.525^2 - 0.4561^2) = 0.8601 m (< 0.895 / 0.905 m!).
    far_code = (
        "import json\n"
        "from rigid_skills import pick_and_place\n"
        "res = pick_and_place('left', [-0.02, -0.09, 0.815], [-0.02, -0.09, 0.795], park=True)\n"
        "print(json.dumps(res))\n"
    )
    res, calls = _run_skill(
        far_code,
        tmp_path / "far_pnp_park",
        {"gripper_settles": True},
        {"max_actions_per_call": 32, "stop_after_failure": True},
    )
    assert res["ok"] is True
    assert res["stage"] == "park"
    moves = [c["arguments"]["targets"][0]["pose"] for c in calls if c["tool"] == "move"]
    expected_cap = 0.60 + math.sqrt(0.525**2 - math.hypot(-0.02 + 0.30, -0.09 + 0.45) ** 2)
    # Pick approach_z clamped to safe sphere (~0.860 m instead of 0.895 m).
    assert moves[0][2] == pytest.approx(expected_cap, abs=1e-3)
    # Place stages include depart -> retract (r=0.36, pitch=pi/2) -> park (home_pose).
    place_stages = [s["stage"] for s in res["place"]["stages"]]
    assert place_stages[-3:] == ["depart", "retract", "park"]
    # above_z and depart_z both stay <= expected_cap (never pushing q3 >= 2.80 rad!).
    above_pose = moves[place_stages.index("above") + 3]  # 3 pick moves before place
    depart_pose = moves[-3]
    retract_pose = moves[-2]
    park_pose = moves[-1]
    assert above_pose[2] <= expected_cap + 1e-3
    assert depart_pose[:2] == pytest.approx([-0.02, -0.09], abs=1e-4)
    assert depart_pose[2] <= expected_cap + 1e-3
    assert math.hypot(retract_pose[0] + 0.30, retract_pose[1] + 0.45) == pytest.approx(
        0.36, abs=1e-3
    )
    assert retract_pose[2] == pytest.approx(depart_pose[2], abs=1e-4)
    assert retract_pose[4] == pytest.approx(math.pi / 2, abs=1e-3)
    assert park_pose == pytest.approx([-0.30, -0.35, 0.92, 0.0, 0.0, 0.0])

    # 2. Standalone far-reach place without park still retracts radially inward after depart!
    far_place_no_park = (
        "import json\n"
        "from rigid_skills import place\n"
        "print(json.dumps(place('left', [-0.02, -0.09, 0.765], 0.02)))\n"
    )
    res, calls = _run_skill(
        far_place_no_park,
        tmp_path / "far_place_no_park",
        {
            "holding": ["left"],
            "start_pose": {"left": [-0.20, -0.15, 0.835, 0.0, 1.5708, 1.5708]},
            "gripper_settles": True,
        },
    )
    assert res["ok"] is True
    assert res["stage"] == "retract"
    assert [s["stage"] for s in res["stages"]] == [
        "observe",
        "above",
        "set",
        "release",
        "depart",
        "retract",
    ]
    assert math.hypot(res["pose"][0] + 0.30, res["pose"][1] + 0.45) == pytest.approx(0.36, abs=1e-3)

    # 3. Mid-workspace depart unexpectedly flagged at_reach_limit=True still triggers retract!
    # (-0.05, -0.15) -> r = hypot(0.25, 0.30) = 0.3905 m (<= 0.42 m, > 0.36 m).
    rl_place = (
        "import json\n"
        "from rigid_skills import place\n"
        "print(json.dumps(place('left', [-0.05, -0.15, 0.765], 0.02)))\n"
    )
    res, _ = _run_skill(
        rl_place,
        tmp_path / "unexpected_rl",
        {
            "holding": ["left"],
            "start_pose": {"left": [-0.20, -0.15, 0.835, 0.0, 1.5708, 1.5708]},
            "gripper_settles": True,
        },
        {"at_reach_limit_moves": [3]},  # move 1=above, 2=set, 3=depart
    )
    assert res["ok"] is True
    assert res["stage"] == "retract"
    assert math.hypot(res["pose"][0] + 0.30, res["pose"][1] + 0.45) == pytest.approx(0.36, abs=1e-3)

    # 4. Pick at far reach (r=0.456 m) -> stack on taller tower at mid-reach (r=0.335 m):
    # carry_up clamps safely at r_pick (<= 0.860 m) while above rises to full 0.920 m at r_place!
    stack_code = (
        "import json\n"
        "from rigid_skills import pick_and_place\n"
        "print(json.dumps(pick_and_place('left', [-0.02, -0.09, 0.805], [-0.15, -0.15, 0.815])))\n"
    )
    res, calls = _run_skill(stack_code, tmp_path / "far_pick_mid_stack", {"gripper_settles": True})
    assert res["ok"] is True
    place_stages = [s["stage"] for s in res["place"]["stages"]]
    assert place_stages == ["carry_up", "above", "set", "release", "depart"]
    moves = [c["arguments"]["targets"][0]["pose"] for c in calls if c["tool"] == "move"]
    assert moves[3][2] == pytest.approx(expected_cap, abs=1e-3)  # carry_up clamped at r_pick!
    # Full 0.08 m clearance at mid-reach destination r_place:
    assert moves[4][2] == pytest.approx(0.815 + 0.02 + 0.005 + 0.08, abs=1e-3)

    # 5. 3 consecutive far-reach pick_and_place calls fit inside 32 relay actions cleanly!
    far_3 = (
        "import json\n"
        "from rigid_skills import pick_and_place\n"
        "out = [\n"
        "  pick_and_place('left', [-0.02, -0.09, 0.805], [-0.02, -0.09, 0.765]),\n"
        "  pick_and_place('left', [-0.02, -0.09, 0.805], [-0.02, -0.09, 0.765]),\n"
        "  pick_and_place('left', [-0.02, -0.09, 0.805], [-0.02, -0.09, 0.765]),\n"
        "]\n"
        "print(json.dumps(out))\n"
    )
    out3, calls3 = _run_skill(
        far_3,
        tmp_path / "far_three",
        {"gripper_settles": True},
        {"max_actions_per_call": 32, "stop_after_failure": True},
    )
    assert [r["ok"] for r in out3] == [True, True, True]
    assert len(calls3) <= 28

    # 6. Retract failure (stalled / episode_ended) reports ok=False, stage='retract', placed=True,
    # and skips park cleanly without raising.
    far_park = (
        "import json\n"
        "from rigid_skills import place\n"
        "print(json.dumps(place('left', [-0.02, -0.09, 0.765], 0.02, park=True)))\n"
    )
    res_rs, calls_rs = _run_skill(
        far_park,
        tmp_path / "retract_stalled",
        {
            "holding": ["left"],
            "start_pose": {"left": [-0.20, -0.15, 0.835, 0.0, 1.5708, 1.5708]},
            "move": {"4": "stalled"},  # 1=above, 2=set, 3=depart, 4=retract
            "stall_error_m": 0.04,
            "gripper_settles": True,
        },
        {"stop_after_failure": True},
    )
    assert res_rs["ok"] is False
    assert res_rs["stage"] == "retract"
    assert res_rs["stop_reason"] == "stalled"
    assert res_rs["placed"] is True
    assert res_rs["set_z"] == pytest.approx(0.790, abs=1e-4)
    assert [s["stage"] for s in res_rs["stages"]] == [
        "observe",
        "above",
        "set",
        "release",
        "depart",
        "retract",
    ]
    assert len(calls_rs) == 6  # park skipped!

    # 7. Tight-budget retract skip guard: unexpected at_reach_limit with 0 remaining actions
    # (park=None) or 1 remaining action (park=True) skips retract instead of hitting action_limit!
    rl_no_park = (
        "import json\n"
        "from rigid_skills import place\n"
        "print(json.dumps(place('left', [-0.05, -0.15, 0.765], 0.02, max_actions=5)))\n"
    )
    res_tb0, _ = _run_skill(
        rl_no_park,
        tmp_path / "tight_budget_no_park",
        {
            "holding": ["left"],
            "start_pose": {"left": [-0.20, -0.15, 0.835, 0.0, 1.5708, 1.5708]},
            "gripper_settles": True,
        },
        {"max_actions_per_call": 5, "at_reach_limit_moves": [3]},
    )
    assert res_tb0["ok"] is True and res_tb0["stage"] == "depart"

    rl_with_park = (
        "import json\n"
        "from rigid_skills import place\n"
        "print(json.dumps(place('left', [-0.05, -0.15, 0.765], 0.02, park=True, max_actions=6)))\n"
    )
    res_tb1, _ = _run_skill(
        rl_with_park,
        tmp_path / "tight_budget_with_park",
        {
            "holding": ["left"],
            "start_pose": {"left": [-0.20, -0.15, 0.835, 0.0, 1.5708, 1.5708]},
            "gripper_settles": True,
        },
        {"max_actions_per_call": 6, "at_reach_limit_moves": [3]},
    )
    assert res_tb1["ok"] is True and res_tb1["stage"] == "park"

    # 8. at_reach_limit inside RETRACT_TARGET_R_M (r=0.30 m) OR within < 1 cm of 0.36 m
    # (r=0.365 m) does NOT burn a sub-cm retract move.
    for tag, xy in (("inside_36", [-0.30, -0.15]), ("subcm_365", [-0.30, -0.085])):
        code_skip = (
            f"import json\nfrom rigid_skills import place\n"
            f"print(json.dumps(place('left', [{xy[0]}, {xy[1]}, 0.765], 0.02)))\n"
        )
        res_sk, _ = _run_skill(
            code_skip,
            tmp_path / tag,
            {
                "holding": ["left"],
                "start_pose": {"left": [-0.20, -0.15, 0.835, 0.0, 1.5708, 1.5708]},
                "gripper_settles": True,
            },
            {"at_reach_limit_moves": [3]},
        )
        assert res_sk["ok"] is True and res_sk["stage"] == "depart"

    # 9. Outer-sphere _safe_topdown_z (r >= 0.525 m), pick() lift_z clamping, right-arm base,
    # and gravity-sag tolerance buffer (cur_z settling 4.9 mm below lift_z still skips carry_up).
    edge_code = (
        "import json, rigid_skills as rs\n"
        "out = {\n"
        "  'outer': rs._safe_topdown_z('left', 0.25, -0.45, 0.90, 0.83),\n"
        "  'right_pick': rs.pick('right', [0.02, -0.09, 0.855], depth=0.02),\n"
        "}\n"
        "print(json.dumps(out))\n"
    )
    res_edge, calls_edge = _run_skill(
        edge_code, tmp_path / "edge_right_lift", {"gripper_settles": True}
    )
    assert res_edge["outer"] == pytest.approx(0.83, abs=1e-4)
    assert res_edge["right_pick"]["ok"] is True
    # Right arm at (0.02, -0.09) -> r = hypot(-0.28, 0.36) = 0.4561 m, cap = 0.8601 m.
    # grasp_z = 0.835 -> nominal lift_z = 0.885 clamped to max(0.835 + 0.03, 0.8601) = 0.865!
    right_moves = [c["arguments"]["targets"][0]["pose"] for c in calls_edge if c["tool"] == "move"]
    assert right_moves[2][2] == pytest.approx(0.865, abs=1e-3)

    # Gravity-sag check: lift stops 4.9 mm below 0.835 (cur_z=0.830) on table place (set_z=0.790)
    # -> cur_z (0.830) >= set_z + CARRY_CLEAR_MARGIN_M (0.825) -> skips carry_up cleanly!
    sag_code = (
        "import json\n"
        "from rigid_skills import place\n"
        "print(json.dumps(place('left', [-0.15, -0.15, 0.765], 0.02)))\n"
    )
    res_sag, _ = _run_skill(
        sag_code,
        tmp_path / "gravity_sag",
        {
            "holding": ["left"],
            "start_pose": {"left": [-0.20, -0.15, 0.830, 0.0, 1.5708, 1.5708]},
            "gripper_settles": True,
        },
    )
    assert res_sag["ok"] is True
    assert [s["stage"] for s in res_sag["stages"]] == [
        "observe",
        "above",
        "set",
        "release",
        "depart",
    ]


def test_rigid_skills_composed_recipe_validates_and_preserves_champion_invariants(
    prepared, monkeypatch, tmp_path
):
    from alphaapollo.workflows.setup.robotics import methods

    monkeypatch.setattr(method_workspace, "PiFileTools", lambda node, package: None)
    monkeypatch.setenv("APOLLO_ROBODOJO_CHECKPOINT_SHA256", "e" * 64)
    raw_yaml = yaml.safe_load((RUNS_DIR / RIGID_SKILLS_RECIPE).read_text(encoding="utf-8"))
    assert raw_yaml["driver"]["options"]["workspace"]["skills"] == {
        "enabled": True,
        "mode": "inline",
        "names": ["rigid_skills"],
    }

    cand_dir = tmp_path / "cand"
    ctrl_dir = tmp_path / "ctrl"
    cand_dir.mkdir(parents=True, exist_ok=True)
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    raw_cand = _compose_v1(monkeypatch, cand_dir, RIGID_SKILLS_RECIPE)
    raw_ctrl = _compose_v1(monkeypatch, ctrl_dir, CHAMPION_RECIPE)

    cfg_cand = parse_robotics_run_config(raw_cand)
    validate_composition_config(cfg_cand)
    spec_cand = _validate(raw_cand)

    cfg_ctrl = parse_robotics_run_config(raw_ctrl)
    validate_composition_config(cfg_ctrl)
    spec_ctrl = _validate(raw_ctrl)

    assert spec_cand.toolset == spec_ctrl.toolset == dt.TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID
    assert spec_cand.capabilities.runtime_tool_ids == spec_ctrl.capabilities.runtime_tool_ids
    assert spec_cand.workspace["robot_cli"] == spec_ctrl.workspace["robot_cli"]
    assert spec_cand.workspace["skills"] == {"mode": "inline", "names": ["rigid_skills"]}
    assert "skills" not in spec_ctrl.workspace
    assert dt.is_system_prompt(spec_cand.toolset, spec_cand.system_prompt)
    assert "### rigid_skills" in spec_cand.system_prompt
    assert len(spec_cand.system_prompt) - len(spec_ctrl.system_prompt) <= 460

    raw_off = deepcopy(raw_cand)
    raw_off["driver"]["options"]["workspace"]["skills"] = {"enabled": False}
    spec_off = _validate(raw_off)
    assert spec_off.system_prompt == spec_ctrl.system_prompt
    assert "skills" not in spec_off.workspace

    monkeypatch.setattr(
        method_workspace, "workspace_interface_sha256", lambda *args, **kwargs: kwargs
    )
    vla_id = {
        "checkpoint_sha256": "e" * 64,
        "config": "pi05_arx",
        "implementation": "shared",
    }
    id_cand = methods._agent_method_identity(
        cfg_cand,
        spec=spec_cand,
        pi_configured_default=False,
        pi_runner_version=None,
        locate_service_identity={"model": "moge2", "version": "1"},
        vla_service_identity=vla_id,
    )
    id_ctrl = methods._agent_method_identity(
        cfg_ctrl,
        spec=spec_ctrl,
        pi_configured_default=False,
        pi_runner_version=None,
        locate_service_identity={"model": "moge2", "version": "1"},
        vla_service_identity=vla_id,
    )
    assert id_cand["toolset"]["sha256"] != id_ctrl["toolset"]["sha256"]
    assert id_cand["toolset"]["skills"] == ["rigid_skills"]


def test_rigid_skills_decomposed_modules_staging_packaging_and_import_modes(tmp_path):
    """Verify sibling helper modules are staged, packaged as package-data, and importable
    both with scripts/ on PYTHONPATH and directly via importlib or namespace package."""

    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    from types import SimpleNamespace

    from alphaapollo.tool_execution.tools._episode_workspace.mounts import build_shell_environment
    from alphaapollo.tool_execution.tools.readonly import (
        MAX_FILE_BYTES,
        MAX_FILES,
        MAX_TOTAL_BYTES,
    )

    files = skill_files(SKILLS_ROOT, names=["rigid_skills"])
    expected_scripts = {
        "skills/rigid_skills/SKILL.md",
        "skills/rigid_skills/scripts/_rigid_skills_common.py",
        "skills/rigid_skills/scripts/_rigid_skills_pick.py",
        "skills/rigid_skills/scripts/_rigid_skills_place.py",
        "skills/rigid_skills/scripts/_rigid_skills_runner.py",
        "skills/rigid_skills/scripts/rigid_skills.py",
    }
    assert set(files) == expected_scripts
    assert len(files) < MAX_FILES
    sizes = [len(text.encode("utf-8")) for text in files.values()]
    assert max(sizes) <= MAX_FILE_BYTES and sum(sizes) < MAX_TOTAL_BYTES - 16384

    pyproject = Path(__file__).parents[5] / "pyproject.toml"
    patterns = tomllib.loads(pyproject.read_text(encoding="utf-8"))["tool"]["setuptools"][
        "package-data"
    ]["alphaapollo.domains.robotics.skills"]
    for name in files:
        relative = Path(name).relative_to("skills")
        assert any(relative.match(pattern) for pattern in patterns), name

    robot_stub = SimpleNamespace(container_environment={"PYTHONPATH": "/opt/robot"})
    assert build_shell_environment(files, robot_stub) == {
        "PYTHONPATH": "/opt/robot:/workspace/skills/rigid_skills/scripts"
    }

    # Direct importlib load without scripts/ on PYTHONPATH must resolve sibling modules & _SESSION.
    wrapper_dir = tmp_path / "_relay_fake"
    wrapper_dir.mkdir(exist_ok=True)
    (wrapper_dir / "robot.py").write_text(_RELAY_ROBOT_PY, encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(wrapper_dir)
    env["FAKE_ROBOT_BASE"] = str(FAKE_ROBOT_DIR / "robot.py")
    env["FAKE_ROBOT_SCENARIO"] = json.dumps({"gripper_settles": True})
    env["FAKE_RELAY_CFG"] = "{}"
    facade_path = str((SCRIPTS_DIR / "rigid_skills.py").resolve())
    importlib_code = (
        "import importlib.util, json\n"
        f"spec = importlib.util.spec_from_file_location('rigid_skills', {facade_path!r})\n"
        "rs = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(rs)\n"
        "res = rs.pick_and_place('left', [-0.15, -0.15, 0.805], [-0.12, -0.10, 0.765])\n"
        "used = rs._SESSION['actions']\n"
        "rs.reset_session()\n"
        "print(json.dumps({'ok': res['ok'], 'used': used, 'after_reset': rs._SESSION['actions'], "
        "'actions_used': res['actions_used']}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", importlib_code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    assert parsed["ok"] is True
    assert parsed["used"] == parsed["actions_used"]
    assert parsed["after_reset"] == 0
