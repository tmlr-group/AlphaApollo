"""Composable, fail-fast precision rigid manipulation skills built on ``robot``.

Usage inside a workspace bash program (``PYTHONPATH`` includes this directory):

    from rigid_skills import pick, place, pick_and_place

Design invariants:
- Validates all arguments (including 1D numpy arrays) before any robot motion.
- Tracks per-bash relay action count and caches arm state returned by prior calls to avoid
  redundant ``observe()`` actions (~8-10 relay actions per ``pick_and_place``, allowing 3
  consecutive objects within the 32-action relay limit) and fails cleanly before starting an
  unfinishable operation.
- Uses ``profile="precision"`` on contact-critical descend, lift, and set motions, measures
  ``bottom_offset = actual_grasp_z - support_z`` without silent truncation (aligned 0..0.25 m
  across ``pick`` and ``place``), requires ``bottom_offset`` on standalone ``place()``,
  defaults ``place(yaw=None)`` to the arm's current yaw, and departs straight vertically
  before any optional ``park``.
- Never raises on physical failures or ``robot.RobotStop``; always returns ``{"ok": bool, ...}``.
"""

from __future__ import annotations

import math
import numbers
import os
from typing import Any

from robot import grasp, move, observe, release

ARMS = ("left", "right")
# --- Constants synced with DefaultToolset & RobotRelay (pinned by unit tests) ---
# World-frame table top height (default_toolset.TABLE_HEIGHT_M).
TABLE_Z_M = 0.765
# Arm bases on the table top (dual_x5.yml; x matches default_toolset.ARM_BASE_X_M).
ARM_BASE_XY_M = {"left": (-0.30, -0.45), "right": (0.30, -0.45)}
# Minimum gripper gap indicating an object is held (default_toolset.CONTACT_MIN_OPENING_M).
MIN_HELD_OPENING_M = 0.004
# Maximum ARX X5 parallel-jaw opening (default_toolset.GRIPPER_MAX_OPENING_M).
GRIPPER_MAX_OPENING_M = 0.088
# Gentle touch-down stall tolerance (robot_relay.STALL_TOLERANCE_M).
STALL_TOLERANCE_M = 0.015
# Placement clearance above support surface (matches PROFILES["precision"]["tol_m"]).
SET_MARGIN_M = 0.005
# Default per-bash relay action limit (robodojo_default_toolset_programs_* max_actions_per_call).
DEFAULT_MAX_ACTIONS = 32

# --- Constants inherited from shipped skills/pick_and_place/scripts/pick_place.py ---
GRASP_DEPTH_M = 0.02
MAX_GRASP_DEPTH_M = 0.08
LIFT_M = 0.05
DOWN_PITCH = math.pi / 2
GRIPPER_DONE = ("completed", "settled")

# --- Derived / operational thresholds ---
# Default top-down wrist-neutral yaw for ARX X5 (fingers perpendicular to +x).
DEFAULT_YAW = math.pi / 2
# Vertical approach/carry/depart clearance (0.08 m in mid-workspace, clamped to the
# ARX X5 top-down spherical reach ceiling at far horizontal reach).
CLEARANCE_M = 0.08
# ARX X5 top-down spherical safe-reach envelope around (ARM_BASE_XY_M[arm], ref_z):
# keeps elbow joint q3 safely below the straight-elbow DLS IK bifurcation (~2.80 rad)
# and avoids unreachable high-clearance waypoints at far horizontal reach (r >= 0.43 m).
TOPDOWN_REACH_REF_Z_M = 0.60
TOPDOWN_SAFE_RADIUS_M = 0.525
# Minimum vertical clearance retained when clamping near the reach boundary.
MIN_SAFE_CLEARANCE_M = 0.03
# Skip redundant vertical carry_up in place() when cur_z is already >= set_z + 0.035 m
# (table-level pick lift of 0.05 m provides 0.045 m nominal clearance above set_z, leaving
# a 10 mm = 2 * precision tol_m buffer against gravity sag and float rounding).
CARRY_CLEAR_MARGIN_M = 0.035
# Pull radially inward after vertical depart when horizontal reach exceeds this radius
# (or depart hits at_reach_limit) so subsequent pitch-to-home moves start with a folded elbow.
FAR_REACH_RETRACT_R_M = 0.42
RETRACT_TARGET_R_M = 0.36
# Upper bound for bottom_offset (0.25 m tabletop object height; aligned in pick & place).
MAX_BOTTOM_OFFSET_M = 0.25
# Skip redundant release() in pick() when fingers are already within 8 mm of max opening.
OPEN_THRESHOLD_M = GRIPPER_MAX_OPENING_M - 0.008  # 0.080 m
# Empty open-gripper threshold for place() (within 3 mm of max opening).
FULLY_OPEN_M = GRIPPER_MAX_OPENING_M - 0.003  # 0.085 m
# Breakaway slip threshold: >= 4 mm closure during 5 cm precision lift (= CONTACT_MIN_OPENING_M).
MAX_LIFT_SLIP_M = MIN_HELD_OPENING_M
# 1 retry on max_steps (max 2 calls/move stage to stay within 32-action bash budget).
MOVE_RETRIES = 2

__all__ = [
    "ARM_BASE_XY_M",
    "ARMS",
    "CARRY_CLEAR_MARGIN_M",
    "CLEARANCE_M",
    "DEFAULT_MAX_ACTIONS",
    "DEFAULT_YAW",
    "FAR_REACH_RETRACT_R_M",
    "FULLY_OPEN_M",
    "GRASP_DEPTH_M",
    "GRIPPER_MAX_OPENING_M",
    "LIFT_M",
    "MAX_BOTTOM_OFFSET_M",
    "MAX_LIFT_SLIP_M",
    "MIN_HELD_OPENING_M",
    "MIN_SAFE_CLEARANCE_M",
    "OPEN_THRESHOLD_M",
    "RETRACT_TARGET_R_M",
    "SET_MARGIN_M",
    "STALL_TOLERANCE_M",
    "TABLE_Z_M",
    "TOPDOWN_REACH_REF_Z_M",
    "TOPDOWN_SAFE_RADIUS_M",
    "pick",
    "pick_and_place",
    "place",
    "reset_session",
]

# Process-local session state for one bash invocation (tracks relay action count & cached arms).
_SESSION: dict[str, Any] = {"actions": 0, "arms": {}, "home_poses": {}}


def reset_session() -> None:
    """Reset process-local action counter and cached arm states.

    Call after mixing raw ``robot.*`` calls with ``rigid_skills`` in the same bash script
    so cached arm poses/openings stay accurate (also useful in tests).
    """

    _SESSION["actions"] = 0
    _SESSION["arms"].clear()
    _SESSION["home_poses"].clear()


def _default_max_actions() -> int:
    raw = os.environ.get("RIGID_SKILLS_MAX_ACTIONS")
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_MAX_ACTIONS


def _is_real_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, numbers.Real)
        and math.isfinite(float(value))
    )


def _require_arm(arm: Any) -> str:
    if arm not in ARMS:
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
    return str(arm)


def _require_number(name: str, value: Any, low: float, high: float) -> float:
    if not _is_real_number(value):
        raise ValueError(f"{name}={value!r} must be a finite number in [{low:g}, {high:g}]")
    num = float(value)
    if not low <= num <= high:
        raise ValueError(f"{name}={value!r} must be a finite number in [{low:g}, {high:g}]")
    return num


def _to_float_seq(name: str, value: Any, allowed_lens: tuple[int, ...]) -> list[float]:
    if isinstance(value, (str, bytes, dict)):
        raise ValueError(f"{name} must be a numeric sequence of length {allowed_lens}")
    try:
        items = list(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a numeric sequence of length {allowed_lens}") from exc
    if len(items) not in allowed_lens or any(not _is_real_number(v) for v in items):
        raise ValueError(f"{name} must be {allowed_lens} finite numbers")
    return [float(v) for v in items]


def _require_xyz(name: str, value: Any) -> tuple[float, float, float]:
    vals = _to_float_seq(name, value, (3,))
    return vals[0], vals[1], vals[2]


def _require_park(park: Any) -> bool | list[float] | None:
    if park is None or park is False:
        return None
    if park is True:
        return True
    return _to_float_seq("park", park, (3, 6))


def _resolve_support_z(support_z: Any, table_z: Any) -> float:
    if table_z is not None:
        if support_z != TABLE_Z_M:
            raise ValueError("pass either support_z or table_z, not both")
        support_z = table_z
    return _require_number("support_z", support_z, 0.0, 1.5)


def _require_max_actions(max_actions: Any) -> int:
    if max_actions is None:
        return _default_max_actions()
    if isinstance(max_actions, bool) or not isinstance(max_actions, int) or max_actions < 1:
        raise ValueError(f"max_actions={max_actions!r} must be a positive integer")
    return max_actions


def _update_session_arms(result: dict[str, Any]) -> None:
    arms = result.get("arms")
    if not isinstance(arms, dict):
        return
    for arm_name, state in arms.items():
        if not isinstance(state, dict):
            continue
        cached = _SESSION["arms"].setdefault(arm_name, {})
        if isinstance(state.get("pose"), list) and len(state["pose"]) >= 6:
            cached["pose"] = [float(v) for v in state["pose"][:6]]
        opening = state.get("opening_m")
        if _is_real_number(opening):
            cached["opening_m"] = float(opening)
        home = state.get("home_pose")
        if isinstance(home, list) and len(home) == 6:
            _SESSION["home_poses"][arm_name] = [float(v) for v in home]


def _cached_arm(arm: str) -> dict[str, Any]:
    state = _SESSION["arms"].get(arm)
    return dict(state) if isinstance(state, dict) else {}


def _budget_fail(arm: str, need: int, max_actions: int) -> dict[str, Any]:
    used = int(_SESSION["actions"])
    rem = max(0, max_actions - used)
    return {
        "ok": False,
        "arm": arm,
        "stage": "budget",
        "stop_reason": "action_budget",
        "reason": f"need at least {need} actions, only {rem} remaining of {max_actions}",
        "actions_used": 0,
        "session_actions": used,
        "actions_remaining": rem,
        "steps_used": 0,
        "stages": [],
    }


def _arm_reach_r(arm: str, x: float, y: float) -> float:
    bx, by = ARM_BASE_XY_M[arm]
    return math.hypot(x - bx, y - by)


def _safe_topdown_z(arm: str, x: float, y: float, desired_z: float, floor_z: float) -> float:
    """Clamp top-down grasp-site height to ARX X5's non-singular reach sphere at (x, y).

    Never raises above ``desired_z`` and never drops below ``min(desired_z, floor_z)``.
    """

    r = _arm_reach_r(arm, x, y)
    if r >= TOPDOWN_SAFE_RADIUS_M:
        return min(desired_z, floor_z)
    cap = TOPDOWN_REACH_REF_Z_M + math.sqrt(TOPDOWN_SAFE_RADIUS_M**2 - r**2)
    return min(desired_z, max(floor_z, cap))


def _retract_xy(
    arm: str, x: float, y: float, target_r: float = RETRACT_TARGET_R_M
) -> tuple[float, float]:
    """Pull (x, y) radially toward the arm's base to ``target_r``."""

    bx, by = ARM_BASE_XY_M[arm]
    dx, dy = x - bx, y - by
    r = math.hypot(dx, dy)
    if r <= target_r or r < 1e-6:
        return x, y
    scale = target_r / r
    return round(bx + dx * scale, 4), round(by + dy * scale, 4)


def _pick_min_actions(arm: str) -> int:
    cached = _cached_arm(arm)
    opening = cached.get("opening_m")
    if opening is None:
        # Unknown gripper state: observe + approach + descend + grasp + lift (5)
        return 5
    need_open = 1 if opening <= MIN_HELD_OPENING_M else 0
    return 4 + need_open


def _place_min_actions(
    arm: str,
    qx: float,
    qy: float,
    set_z: float,
    clearance: float,
    park_spec: bool | list[float] | None,
    *,
    after_pick_z: float | None = None,
    after_pick_xy: tuple[float, float] | None = None,
) -> int:
    cached = _cached_arm(arm)
    need_obs = 0
    if after_pick_z is None:
        if cached.get("opening_m") is None or cached.get("pose") is None:
            need_obs = 1
        elif park_spec is True and arm not in _SESSION["home_poses"]:
            need_obs = 1
        cur_pose = cached.get("pose")
        cur_z = float(cur_pose[2]) if cur_pose is not None else None
        cur_xy = (float(cur_pose[0]), float(cur_pose[1])) if cur_pose is not None else None
    else:
        cur_z = after_pick_z
        cur_xy = after_pick_xy
        if (
            park_spec is True
            and arm not in _SESSION["home_poses"]
            and cached.get("opening_m") is not None
        ):
            # Warm pick() skips observe(), so place() will call observe() for home_pose.
            need_obs = 1
    carry_up = 0
    if cur_z is not None and cur_z < set_z + CARRY_CLEAR_MARGIN_M:
        min_clear = min(clearance, MIN_SAFE_CLEARANCE_M)
        above_z = _safe_topdown_z(arm, qx, qy, max(set_z + clearance, cur_z), set_z + min_clear)
        if cur_xy is not None:
            carry_up_z = _safe_topdown_z(arm, cur_xy[0], cur_xy[1], above_z, cur_z)
        else:
            carry_up_z = above_z
        if carry_up_z > cur_z + 0.01:
            carry_up = 1
    retract_n = 1 if _arm_reach_r(arm, qx, qy) > FAR_REACH_RETRACT_R_M else 0
    park_n = 1 if park_spec is not None else 0
    # above + set + release + depart = 4
    return need_obs + carry_up + 4 + retract_n + park_n


class _Runner:
    """Thin step/action/termination tracker for one skill invocation."""

    def __init__(self, arm: str, max_actions: int) -> None:
        self.arm = arm
        self.max_actions = max_actions
        self.steps_used = 0
        self.actions_start = int(_SESSION["actions"])
        self.ended = False
        self.episode_ended = False
        self.stages: list[dict[str, Any]] = []

    @property
    def actions_used_in_call(self) -> int:
        return int(_SESSION["actions"]) - self.actions_start

    def call(self, stage: str, fn: Any, *, calls: int = 1, **kwargs: Any) -> dict[str, Any]:
        result: dict[str, Any] = {}
        stage_steps = 0
        for _ in range(calls):
            if self.ended:
                result = {"stop_reason": "episode_ended" if self.episode_ended else "action_limit"}
                break
            if int(_SESSION["actions"]) >= self.max_actions:
                self.ended = True
                result = {
                    "stop_reason": "action_limit",
                    "error": f"reached {self.max_actions} relay actions in this bash call",
                }
                break
            _SESSION["actions"] = int(_SESSION["actions"]) + 1
            try:
                result = dict(fn(**kwargs))
            except SystemExit as stop:
                reason = getattr(stop, "reason", None)
                if reason is None:
                    raise
                self.ended = True
                stop_code = str(reason)
                if stop_code == "episode_ended":
                    self.episode_ended = True
                result = {"stop_reason": stop_code, "error": str(stop)}
            except Exception as error:
                result = {"stop_reason": "error", "error": f"{type(error).__name__}: {error}"}
            if "stop_reason" not in result:
                result["stop_reason"] = "error" if result.get("error") else "ok"
            _update_session_arms(result)
            stage_steps += int(result.get("steps_used") or 0)
            if (
                result["stop_reason"] == "episode_ended"
                or result.get("episode_ended")
                or result.get("steps_remaining") == 0
            ):
                self.ended = True
                self.episode_ended = True
            if result["stop_reason"] != "max_steps":
                break
        self.steps_used += stage_steps
        self.stages.append(
            {"stage": stage, "stop_reason": result["stop_reason"], "steps": stage_steps}
        )
        return result

    def go(
        self,
        stage: str,
        x: float,
        y: float,
        z: float,
        yaw: float,
        *,
        profile: str = "approach",
        calls: int = MOVE_RETRIES,
    ) -> dict[str, Any]:
        return self.go_pose(
            stage,
            [x, y, z, 0.0, DOWN_PITCH, yaw],
            profile=profile,
            calls=calls,
        )

    def go_pose(
        self,
        stage: str,
        pose: list[float],
        *,
        profile: str = "approach",
        calls: int = MOVE_RETRIES,
    ) -> dict[str, Any]:
        return self.call(
            stage,
            move,
            calls=calls,
            targets=[{"arm": self.arm, "pose": pose}],
            profile=profile,
        )

    def arm_state(self, result: dict[str, Any]) -> dict[str, Any]:
        arms = result.get("arms")
        if isinstance(arms, dict):
            state = arms.get(self.arm)
            if isinstance(state, dict):
                return state
        return {}

    def gentle_stall(self, result: dict[str, Any]) -> bool:
        if result.get("stop_reason") != "stalled":
            return False
        err = self.arm_state(result).get("position_error_m")
        return _is_real_number(err) and float(err) <= STALL_TOLERANCE_M

    def opening(self, result: dict[str, Any]) -> float | None:
        val = self.arm_state(result).get("opening_m")
        return float(val) if _is_real_number(val) else None

    def lost(self, result: dict[str, Any]) -> bool:
        val = self.opening(result)
        return val is not None and val <= MIN_HELD_OPENING_M

    _OK_STOPS = frozenset({"", "ok", "reached", "completed", "settled", "episode_ended"})

    def reason(self, result: dict[str, Any]) -> str:
        if result.get("error"):
            return str(result["error"])
        raw_stop = str(result.get("stop_reason") or "")
        if self.episode_ended and raw_stop in self._OK_STOPS:
            return "episode_ended"
        if raw_stop and raw_stop != "ok":
            return raw_stop
        return "episode_ended" if self.episode_ended else (raw_stop or "unknown")

    def fail(self, stage: str, result: dict[str, Any], **extra: Any) -> dict[str, Any]:
        raw_stop = str(result.get("stop_reason", "error"))
        stop_reason = (
            "episode_ended" if self.episode_ended and raw_stop in self._OK_STOPS else raw_stop
        )
        out: dict[str, Any] = {
            "ok": False,
            "arm": self.arm,
            "stage": stage,
            "stop_reason": stop_reason,
            "reason": self.reason(result),
            "steps_used": self.steps_used,
            "actions_used": self.actions_used_in_call,
            "actions_remaining": max(0, self.max_actions - int(_SESSION["actions"])),
            "stages": self.stages,
        }
        pose = self.arm_state(result).get("pose")
        if pose is not None:
            out["pose"] = pose
        out.update(extra)
        return out


def pick(
    arm: str,
    xyz: Any,
    yaw: float = DEFAULT_YAW,
    depth: float = GRASP_DEPTH_M,
    *,
    clearance: float = CLEARANCE_M,
    lift: float = LIFT_M,
    support_z: float = TABLE_Z_M,
    table_z: float | None = None,
    max_actions: int | None = None,
) -> dict[str, Any]:
    """Precision top-down pick with guarded open, contact check, and slip-checked lift.

    Uses 4 relay actions when gripper state is cached open (5 on cold start). Returns
    ``{"ok": True, "arm", "stage", "bottom_offset", "opening_m", "pose", "yaw",
    "steps_used", "actions_used", "actions_remaining", "stages"}`` on success.
    Pass ``bottom_offset`` into :func:`place`.
    """

    arm_id = _require_arm(arm)
    px, py, pz = _require_xyz("xyz", xyz)
    yaw_f = _require_number("yaw", yaw, -2 * math.pi, 2 * math.pi)
    depth_f = _require_number("depth", depth, 0.0, MAX_GRASP_DEPTH_M)
    clearance_f = _require_number("clearance", clearance, 0.02, 0.30)
    lift_f = _require_number("lift", lift, 0.01, 0.12)
    sup_z = _resolve_support_z(support_z, table_z)
    budget = _require_max_actions(max_actions)

    min_need = _pick_min_actions(arm_id)
    if budget - int(_SESSION["actions"]) < min_need:
        return _budget_fail(arm_id, min_need, budget)

    grasp_z = max(sup_z + 0.004, pz - depth_f)
    min_clear = min(clearance_f, MIN_SAFE_CLEARANCE_M)
    approach_z = _safe_topdown_z(
        arm_id,
        px,
        py,
        max(pz, grasp_z) + clearance_f,
        max(pz, grasp_z) + min_clear,
    )
    run = _Runner(arm_id, budget)

    def _back_off(need_open: bool, last_result: dict[str, Any]) -> None:
        if run.ended:
            return
        pose = run.arm_state(last_result).get("pose")
        if need_open:
            opened = run.call("recover_open", release, arms=[arm_id])
            pose = run.arm_state(opened).get("pose") or pose
            if run.ended:
                return
        rx = float(pose[0]) if isinstance(pose, list) and len(pose) >= 3 else px
        ry = float(pose[1]) if isinstance(pose, list) and len(pose) >= 3 else py
        rz = float(pose[2]) if isinstance(pose, list) and len(pose) >= 3 else grasp_z
        if rz < approach_z - 0.01:
            run.go("recover_rise", rx, ry, approach_z, yaw_f, profile="approach", calls=1)

    cached = _cached_arm(arm_id)
    cur_opening = cached.get("opening_m")
    obs: dict[str, Any] | None = None
    if cur_opening is None:
        obs = run.call("observe", observe, cameras=["head"])
        if run.ended or obs["stop_reason"] == "error":
            return run.fail("observe", obs)
        cur_opening = run.opening(obs)

    if cur_opening is not None and MIN_HELD_OPENING_M < cur_opening < OPEN_THRESHOLD_M:
        # Gripper is partially closed (likely holding an object); refuse to blindly drop it.
        ref = (
            obs if obs is not None else {"stop_reason": "already_holding", "arms": {arm_id: cached}}
        )
        return run.fail(
            "observe",
            ref,
            holding=True,
            opening_m=cur_opening,
            reason="already_holding",
        )
    if cur_opening is None or cur_opening <= MIN_HELD_OPENING_M:
        opened = run.call("open", release, arms=[arm_id])
        if run.ended or opened["stop_reason"] not in GRIPPER_DONE:
            return run.fail("open", opened)

    app = run.go("approach", px, py, approach_z, yaw_f, profile="approach")
    if run.ended or app["stop_reason"] != "reached":
        return run.fail("approach", app)

    desc = run.go("descend", px, py, grasp_z, yaw_f, profile="precision")
    if run.ended:
        return run.fail("descend", desc)
    if desc["stop_reason"] != "reached" and not run.gentle_stall(desc):
        _back_off(need_open=False, last_result=desc)
        return run.fail("descend", desc)

    closed = run.call("grasp", grasp, arms=[arm_id])
    if run.ended:
        return run.fail("grasp", closed)
    if closed["stop_reason"] not in GRIPPER_DONE:
        _back_off(need_open=True, last_result=closed)
        return run.fail("grasp", closed, contact=False)
    closed_state = run.arm_state(closed)
    contact = bool(closed_state.get("contact"))
    if not contact:
        _back_off(need_open=True, last_result=closed)
        return run.fail("grasp", closed, contact=False, reason="no_contact")

    closed_pose = closed_state.get("pose")
    actual_grasp_z = (
        float(closed_pose[2])
        if isinstance(closed_pose, list) and len(closed_pose) >= 3
        else grasp_z
    )
    grasp_opening = run.opening(closed)
    raw_offset = actual_grasp_z - sup_z
    if raw_offset > MAX_BOTTOM_OFFSET_M:
        return run.fail(
            "grasp",
            closed,
            holding=True,
            bottom_offset=round(raw_offset, 4),
            reason=f"bottom_offset {raw_offset:.4f}m exceeds max {MAX_BOTTOM_OFFSET_M}m",
        )
    bottom_offset = round(max(0.0, raw_offset), 4)

    lift_z = _safe_topdown_z(
        arm_id,
        px,
        py,
        actual_grasp_z + lift_f,
        actual_grasp_z + min(lift_f, MIN_SAFE_CLEARANCE_M),
    )
    lifted = run.go("lift", px, py, lift_z, yaw_f, profile="precision")
    if run.ended:
        return run.fail("lift", lifted, bottom_offset=bottom_offset)
    lift_opening = run.opening(lifted)
    slipped = run.lost(lifted) or (
        grasp_opening is not None
        and lift_opening is not None
        and (grasp_opening - lift_opening) >= MAX_LIFT_SLIP_M
    )
    if slipped:
        _back_off(need_open=True, last_result=lifted)
        return run.fail(
            "lift",
            lifted,
            reason="slipped",
            opening_m=lift_opening,
            bottom_offset=bottom_offset,
        )
    if lifted["stop_reason"] != "reached":
        return run.fail(
            "lift",
            lifted,
            holding=True,
            opening_m=lift_opening,
            bottom_offset=bottom_offset,
        )

    return {
        "ok": True,
        "arm": arm_id,
        "stage": "lift",
        "bottom_offset": bottom_offset,
        "opening_m": lift_opening,
        "pose": run.arm_state(lifted).get("pose"),
        "yaw": yaw_f,
        "steps_used": run.steps_used,
        "actions_used": run.actions_used_in_call,
        "actions_remaining": max(0, budget - int(_SESSION["actions"])),
        "stages": run.stages,
    }


def place(
    arm: str,
    xyz: Any,
    bottom_offset: float,
    yaw: float | None = None,
    *,
    clearance: float = CLEARANCE_M,
    set_margin: float = SET_MARGIN_M,
    retreat_z: float | None = None,
    park: Any = None,
    max_actions: int | None = None,
) -> dict[str, Any]:
    """Carry clear, precision set-down using ``bottom_offset``, release, and vertical depart.

    ``bottom_offset`` (metres from grasp site to held object bottom, as returned by
    :func:`pick`) is required so objects are never pressed blindly into the support surface.
    ``yaw=None`` preserves the arm's current yaw. Uses 4-5 relay actions when arm state is
    cached (5-6 on cold start, +1 for automatic radial ``retract`` at far reach or
    ``at_reach_limit``, +1 with ``park``).
    """

    arm_id = _require_arm(arm)
    qx, qy, qz = _require_xyz("xyz", xyz)
    offset_f = _require_number("bottom_offset", bottom_offset, 0.0, MAX_BOTTOM_OFFSET_M)
    yaw_arg = None if yaw is None else _require_number("yaw", yaw, -2 * math.pi, 2 * math.pi)
    clearance_f = _require_number("clearance", clearance, 0.02, 0.30)
    margin_f = _require_number("set_margin", set_margin, 0.0, 0.03)
    retreat_f = None if retreat_z is None else _require_number("retreat_z", retreat_z, 0.5, 1.5)
    park_spec = _require_park(park)
    budget = _require_max_actions(max_actions)

    set_z = qz + offset_f + margin_f
    min_need = _place_min_actions(arm_id, qx, qy, set_z, clearance_f, park_spec)
    if budget - int(_SESSION["actions"]) < min_need:
        return _budget_fail(arm_id, min_need, budget)

    run = _Runner(arm_id, budget)
    cached = _cached_arm(arm_id)
    need_obs = (
        cached.get("opening_m") is None
        or cached.get("pose") is None
        or (park_spec is True and arm_id not in _SESSION["home_poses"])
    )
    obs: dict[str, Any] | None = None
    if need_obs:
        obs = run.call("observe", observe, cameras=["head"])
        if run.ended or obs["stop_reason"] == "error":
            return run.fail("observe", obs)
        cached = _cached_arm(arm_id)

    obs_opening = cached.get("opening_m")
    if obs_opening is None or obs_opening <= MIN_HELD_OPENING_M or obs_opening >= FULLY_OPEN_M:
        ref = obs if obs is not None else {"stop_reason": "not_holding", "arms": {arm_id: cached}}
        return run.fail("observe", ref, reason="not_holding", opening_m=obs_opening)

    cur_pose = cached.get("pose")
    cur_x = float(cur_pose[0]) if isinstance(cur_pose, list) and len(cur_pose) >= 3 else qx
    cur_y = float(cur_pose[1]) if isinstance(cur_pose, list) and len(cur_pose) >= 3 else qy
    cur_z = float(cur_pose[2]) if isinstance(cur_pose, list) and len(cur_pose) >= 3 else set_z
    cur_yaw = (
        float(cur_pose[5]) if isinstance(cur_pose, list) and len(cur_pose) >= 6 else DEFAULT_YAW
    )
    yaw_f = cur_yaw if yaw_arg is None else yaw_arg
    home_pose = _SESSION["home_poses"].get(arm_id)

    min_clear = min(clearance_f, MIN_SAFE_CLEARANCE_M)
    above_z = _safe_topdown_z(arm_id, qx, qy, max(set_z + clearance_f, cur_z), set_z + min_clear)
    # Default vertical depart reuses the already reach-clamped above_z (at extreme reach
    # r >= 0.48 m with deep grasps, set_z + min_clear trades extra clearance for staying inside
    # ARX X5's reachable envelope before retracting).
    depart_z = retreat_f if retreat_f is not None else above_z

    if cur_z < set_z + CARRY_CLEAR_MARGIN_M:
        carry_up_z = _safe_topdown_z(arm_id, cur_x, cur_y, above_z, cur_z)
        if carry_up_z > cur_z + 0.01:
            up = run.go("carry_up", cur_x, cur_y, carry_up_z, cur_yaw, profile="approach")
            if run.ended or up["stop_reason"] != "reached":
                return run.fail("carry_up", up, holding=not run.lost(up))
            if run.lost(up):
                return run.fail("carry_up", up, reason="slipped", holding=False)

    above = run.go("above", qx, qy, above_z, yaw_f, profile="approach")
    if run.ended or above["stop_reason"] != "reached":
        return run.fail("above", above, holding=not run.lost(above))
    if run.lost(above):
        return run.fail("above", above, reason="slipped", holding=False)

    down = run.go("set", qx, qy, set_z, yaw_f, profile="precision")
    if run.ended:
        return run.fail("set", down, set_z=round(set_z, 4))
    if down["stop_reason"] != "reached" and not run.gentle_stall(down):
        holding = not run.lost(down)
        if holding and not run.ended:
            run.go("recover_rise", qx, qy, above_z, yaw_f, profile="approach", calls=1)
        return run.fail("set", down, holding=holding, set_z=round(set_z, 4))
    if run.lost(down):
        return run.fail("set", down, reason="slipped", holding=False, set_z=round(set_z, 4))

    opened = run.call("release", release, arms=[arm_id])
    if run.ended or opened["stop_reason"] not in GRIPPER_DONE:
        return run.fail("release", opened, set_z=round(set_z, 4))

    away = run.go("depart", qx, qy, depart_z, yaw_f, profile="approach")
    if run.ended or away["stop_reason"] != "reached":
        return run.fail("depart", away, set_z=round(set_z, 4))

    last_result = away
    final_stage = "depart"
    away_state = run.arm_state(away)
    away_pose = away_state.get("pose")
    ax = float(away_pose[0]) if isinstance(away_pose, list) and len(away_pose) >= 3 else qx
    ay = float(away_pose[1]) if isinstance(away_pose, list) and len(away_pose) >= 3 else qy
    az = float(away_pose[2]) if isinstance(away_pose, list) and len(away_pose) >= 3 else depart_z
    away_r = _arm_reach_r(arm_id, ax, ay)
    need_retract = (away_r > FAR_REACH_RETRACT_R_M) or (
        bool(away_state.get("at_reach_limit")) and away_r > RETRACT_TARGET_R_M
    )
    min_after_retract = 1 if park_spec is not None else 0
    if need_retract and (budget - int(_SESSION["actions"])) > min_after_retract:
        rx, ry = _retract_xy(arm_id, ax, ay, RETRACT_TARGET_R_M)
        if math.hypot(rx - ax, ry - ay) >= 0.01:
            retracted = run.go("retract", rx, ry, az, yaw_f, profile="approach", calls=1)
            if run.ended or retracted["stop_reason"] != "reached":
                return run.fail("retract", retracted, placed=True, set_z=round(set_z, 4))
            last_result = retracted
            final_stage = "retract"
    if park_spec is not None:
        if park_spec is True:
            park_pose = (
                list(home_pose) if isinstance(home_pose, list) and len(home_pose) == 6 else None
            )
        elif len(park_spec) == 3:
            park_pose = [park_spec[0], park_spec[1], park_spec[2], 0.0, DOWN_PITCH, yaw_f]
        else:
            park_pose = list(park_spec)
        if park_pose is not None:
            parked = run.go_pose("park", park_pose, profile="approach")
            if run.ended or parked["stop_reason"] != "reached":
                return run.fail("park", parked, set_z=round(set_z, 4))
            last_result = parked
            final_stage = "park"

    return {
        "ok": True,
        "arm": arm_id,
        "stage": final_stage,
        "set_z": round(set_z, 4),
        "pose": run.arm_state(last_result).get("pose"),
        "yaw": yaw_f,
        "steps_used": run.steps_used,
        "actions_used": run.actions_used_in_call,
        "actions_remaining": max(0, budget - int(_SESSION["actions"])),
        "stages": run.stages,
    }


def pick_and_place(
    arm: str,
    pick_xyz: Any,
    place_xyz: Any,
    pick_yaw: float = DEFAULT_YAW,
    place_yaw: float | None = None,
    *,
    depth: float = GRASP_DEPTH_M,
    clearance: float = CLEARANCE_M,
    lift: float = LIFT_M,
    support_z: float = TABLE_Z_M,
    table_z: float | None = None,
    set_margin: float = SET_MARGIN_M,
    retreat_z: float | None = None,
    park: Any = None,
    max_actions: int | None = None,
) -> dict[str, Any]:
    """Chain :func:`pick` into :func:`place`, propagating ``bottom_offset`` automatically.

    Uses ~8-10 relay actions per object (~25-31 for 3 objects within the 32-action bash
    limit). Checks action budget upfront before moving so an unfinishable call stops
    cleanly with ``{"ok": False, "stage": "budget"}`` instead of being truncated mid-carry.
    """

    arm_id = _require_arm(arm)
    pick_pt = _require_xyz("pick_xyz", pick_xyz)
    place_pt = _require_xyz("place_xyz", place_xyz)
    _, _, pz = pick_pt
    _, _, qz = place_pt
    pick_yaw_f = _require_number("pick_yaw", pick_yaw, -2 * math.pi, 2 * math.pi)
    place_yaw_f = _require_number(
        "place_yaw", pick_yaw_f if place_yaw is None else place_yaw, -2 * math.pi, 2 * math.pi
    )
    depth_f = _require_number("depth", depth, 0.0, MAX_GRASP_DEPTH_M)
    clearance_f = _require_number("clearance", clearance, 0.02, 0.30)
    lift_f = _require_number("lift", lift, 0.01, 0.12)
    sup_z = _resolve_support_z(support_z, table_z)
    margin_f = _require_number("set_margin", set_margin, 0.0, 0.03)
    if retreat_z is not None:
        _require_number("retreat_z", retreat_z, 0.5, 1.5)
    park_spec = _require_park(park)
    budget = _require_max_actions(max_actions)

    est_grasp_z = max(sup_z + 0.004, pz - depth_f)
    est_offset = max(0.0, est_grasp_z - sup_z)
    est_set_z = qz + est_offset + margin_f
    est_lift_z = _safe_topdown_z(
        arm_id,
        pick_pt[0],
        pick_pt[1],
        est_grasp_z + lift_f,
        est_grasp_z + min(lift_f, MIN_SAFE_CLEARANCE_M),
    )
    min_need = _pick_min_actions(arm_id) + _place_min_actions(
        arm_id,
        place_pt[0],
        place_pt[1],
        est_set_z,
        clearance_f,
        park_spec,
        after_pick_z=est_lift_z,
        after_pick_xy=(pick_pt[0], pick_pt[1]),
    )
    if budget - int(_SESSION["actions"]) < min_need:
        return _budget_fail(arm_id, min_need, budget)

    picked = pick(
        arm_id,
        pick_pt,
        yaw=pick_yaw_f,
        depth=depth_f,
        clearance=clearance_f,
        lift=lift_f,
        support_z=sup_z,
        max_actions=budget,
    )
    if not picked["ok"]:
        return {
            "ok": False,
            "arm": arm_id,
            "stage": f"pick:{picked['stage']}",
            "stop_reason": picked["stop_reason"],
            "reason": picked["reason"],
            "pick": picked,
            "place": None,
            "steps_used": picked["steps_used"],
            "actions_used": picked.get("actions_used", 0),
            "actions_remaining": max(0, budget - int(_SESSION["actions"])),
        }

    placed = place(
        arm_id,
        place_pt,
        picked["bottom_offset"],
        yaw=place_yaw_f,
        clearance=clearance_f,
        set_margin=margin_f,
        retreat_z=retreat_z,
        park=park_spec,
        max_actions=budget,
    )
    total_steps = picked["steps_used"] + placed["steps_used"]
    total_actions = picked.get("actions_used", 0) + placed.get("actions_used", 0)
    if not placed["ok"]:
        return {
            "ok": False,
            "arm": arm_id,
            "stage": f"place:{placed['stage']}",
            "stop_reason": placed["stop_reason"],
            "reason": placed["reason"],
            "pick": picked,
            "place": placed,
            "steps_used": total_steps,
            "actions_used": total_actions,
            "actions_remaining": max(0, budget - int(_SESSION["actions"])),
        }
    return {
        "ok": True,
        "arm": arm_id,
        "stage": placed["stage"],
        "bottom_offset": picked["bottom_offset"],
        "set_z": placed["set_z"],
        "pose": placed["pose"],
        "pick": picked,
        "place": placed,
        "steps_used": total_steps,
        "actions_used": total_actions,
        "actions_remaining": max(0, budget - int(_SESSION["actions"])),
    }
