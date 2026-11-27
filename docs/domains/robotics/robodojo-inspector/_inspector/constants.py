"""Shared constants, regex patterns, and pure scalar helpers for the inspector."""

from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any

ENV_ROOTS_VAR = "ROBODOJO_INSPECTOR_ROOTS"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
GRASP_SITE_LOCAL_M = (0.1493, 0.0, -0.00085)
GRIPPER_MAX_OPENING_M = 0.088
CAM_TO_ROLE = {
    "head": "fixed_camera",
    "left_wrist": "left_wrist_camera",
    "right_wrist": "right_wrist_camera",
}
SKELETON_LINKS = (
    "base_link",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
    "link6",
    "link7",
    "link8",
    "camera",
)
ROBOT_TOOLS = ("observe", "locate", "move", "grasp", "release", "wait", "finish")
OPTIONAL_ROBOT_TOOLS = ("vla_act", "pick_and_place")
GENERAL_TOOLS = ("bash", "read", "edit", "write")
PROGRAM_TOOLS = ("bash", "run_python")
MOTION_TOOLS = ("move", "grasp", "release", "wait")
SENSING_TOOLS = ("observe", "locate")
CONTACT_MIN_OPENING_M = 0.004
GRASP_LIFT_MIN_DZ_M = 0.02
GRASP_LIFT_WINDOW_STEPS = 120
CARRY_DROP_LOCAL_DRIFT_M = 0.04
RELEASE_SETTLE_WINDOW_STEPS = 20
TRANSPORT_MIN_XY_DISP_M = 0.05
TRANSPORT_MIN_REST_Z_M = 0.70
FINAL_REFUSAL_CODES = (
    "episode_ended",
    "action_limit",
    "stopped_after_failure",
    "relay_failed",
    "deadline_exhausted",
)
S2_CLASSES = (
    "completed",
    "grasp_no_contact",
    "slip",
    "error",
    "ended_episode",
    "refused_episode_ended",
    "refused_action_limit",
    "refused_stopped_after_failure",
    "refused_relay_failed",
    "refused_deadline_exhausted",
)
TRACEBACK_MARK = "Traceback (most recent call last)"
NO_EXIT_CODE_MARK = "terminated without an exit code"
SHIPPED_SCRIPT_RE = re.compile(
    r"(?<![\w.-])(?:/workspace/)?skills/[\w.-]+/(?:[\w.-]+/)*[\w.-]+\.py"
)
HEREDOC_RE = re.compile(
    r"python3?\s+-\s*<<[-~]?\s*['\"]?([A-Za-z0-9_]+)['\"]?[ \t]*\r?\n(.*?)"
    r"(?:\r?\n[ \t]*\1(?=[ \t]*(?:\r?\n|$))|\Z)",
    re.DOTALL,
)
SKILL_BULLET_RE = re.compile(
    r"^\s*[-*]\s+([A-Za-z0-9][A-Za-z0-9_-]*)\s*"
    r"\((?:[^)]*?/)?skills/([A-Za-z0-9][A-Za-z0-9_-]*)/SKILL\.md\)\s*:\s*(.+)$"
)
SKILL_MD_PATH_RE = re.compile(r"(?:^|[\s'\"(\[/])skills/([A-Za-z0-9][A-Za-z0-9_-]*)/SKILL\.md\b")
SKILL_REF_RE = re.compile(
    r"(?:^|[\s'\"(\[/])skills/([A-Za-z0-9][A-Za-z0-9_-]*)(?:/([^\s'\"`;|&)\]]+))?"
)
RECIPE_SKILLS_ENABLED_RE = re.compile(
    r"(?ms)^\s*skills:\s*(?:\{\s*enabled:\s*true\s*\}|\n(?:\s+[^\n]*\n)*?\s+enabled:\s*true\b)"
)
RECIPE_SKILLS_DEFAULT_RE = re.compile(r"(?m)^\s*-\s+[A-Za-z0-9_.-]*skills[A-Za-z0-9_.-]*\s*$")


def round_nested(obj: Any, digits: int = 5) -> Any:
    if isinstance(obj, float):
        return round(obj, digits) if math.isfinite(obj) else None
    if isinstance(obj, list):
        return [round_nested(x, digits) for x in obj]
    if isinstance(obj, dict):
        return {k: round_nested(v, digits) for k, v in obj.items()}
    return obj


def make_ep_id(ep_dir: Path) -> str:
    resolved = str(ep_dir.resolve())
    return hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:16]


def natural_key(text: str) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def safe_mean(vals: list[float]) -> float | None:
    return sum(vals) / len(vals) if vals else None


def safe_median(vals: list[float]) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 == 1 else (s[mid - 1] + s[mid]) / 2.0


def resolve_initial_roots(cli_roots: list[str] | None, env_value: str | None = None) -> list[str]:
    """Resolve scan roots from CLI --roots or ROBODOJO_INSPECTOR_ROOTS without personal defaults."""
    if cli_roots is not None:
        return [r.strip() for r in cli_roots if r and r.strip()]
    raw_env = os.environ.get(ENV_ROOTS_VAR, "") if env_value is None else env_value
    if raw_env.strip():
        return [part.strip() for part in raw_env.split(os.pathsep) if part.strip()]
    return []
