"""Relay action/step/termination runner for ``rigid_skills``."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from robot import move

try:
    if not __package__:
        raise ImportError
    from . import _rigid_skills_common as _c
except ImportError:
    _scripts_dir = str(Path(__file__).resolve().parent)
    if _scripts_dir not in sys.path:
        sys.path.append(_scripts_dir)
    import _rigid_skills_common as _c


class _Runner:
    """Thin step/action/termination tracker for one skill invocation."""

    _OK_STOPS = frozenset({"", "ok", "reached", "completed", "settled", "episode_ended"})

    def __init__(self, arm: str, max_actions: int) -> None:
        self.arm = arm
        self.max_actions = max_actions
        self.steps_used = 0
        self.actions_start = int(_c._SESSION["actions"])
        self.ended = False
        self.episode_ended = False
        self.stages: list[dict[str, Any]] = []

    @property
    def actions_used_in_call(self) -> int:
        return int(_c._SESSION["actions"]) - self.actions_start

    def _invoke_once(self, fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        _c._SESSION["actions"] = int(_c._SESSION["actions"]) + 1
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
        return result

    def _mark_if_episode_ended(self, result: dict[str, Any]) -> None:
        if (
            result["stop_reason"] == "episode_ended"
            or result.get("episode_ended")
            or result.get("steps_remaining") == 0
        ):
            self.ended = True
            self.episode_ended = True

    def call(self, stage: str, fn: Any, *, calls: int = 1, **kwargs: Any) -> dict[str, Any]:
        result: dict[str, Any] = {}
        stage_steps = 0
        for _ in range(calls):
            if self.ended:
                result = {"stop_reason": "episode_ended" if self.episode_ended else "action_limit"}
                break
            if int(_c._SESSION["actions"]) >= self.max_actions:
                self.ended = True
                result = {
                    "stop_reason": "action_limit",
                    "error": f"reached {self.max_actions} relay actions in this bash call",
                }
                break
            result = self._invoke_once(fn, kwargs)
            _c._update_session_arms(result)
            stage_steps += int(result.get("steps_used") or 0)
            self._mark_if_episode_ended(result)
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
        calls: int = _c.MOVE_RETRIES,
    ) -> dict[str, Any]:
        return self.go_pose(
            stage,
            [x, y, z, 0.0, _c.DOWN_PITCH, yaw],
            profile=profile,
            calls=calls,
        )

    def go_pose(
        self,
        stage: str,
        pose: list[float],
        *,
        profile: str = "approach",
        calls: int = _c.MOVE_RETRIES,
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
        return _c._is_real_number(err) and float(err) <= _c.STALL_TOLERANCE_M

    def opening(self, result: dict[str, Any]) -> float | None:
        val = self.arm_state(result).get("opening_m")
        return float(val) if _c._is_real_number(val) else None

    def lost(self, result: dict[str, Any]) -> bool:
        val = self.opening(result)
        return val is not None and val <= _c.MIN_HELD_OPENING_M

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
            "actions_remaining": max(0, self.max_actions - int(_c._SESSION["actions"])),
            "stages": self.stages,
        }
        pose = self.arm_state(result).get("pose")
        if pose is not None:
            out["pose"] = pose
        out.update(extra)
        return out
