#!/usr/bin/env python3
"""AlphaApollo-Robotics / RoboDojo Harness Trajectory Inspector Server.

Pure Python 3.10+ stdlib HTTP server (zero third-party dependencies).
Reads recorded trajectory directories strictly in READ-ONLY mode.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import mimetypes
import os
import re
import threading
import time
import urllib.parse
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

try:
    from PIL import Image as _PILImage
except ImportError:  # pragma: no cover - optional speedup when Pillow is installed
    _PILImage = None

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


def quat_xyzw_rotate(
    q: list[float] | tuple[float, ...], v: tuple[float, float, float]
) -> list[float]:
    """Rotate 3D vector v by quaternion [x, y, z, w]."""
    if not q or len(q) != 4:
        return [round(v[0], 4), round(v[1], 4), round(v[2], 4)]
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm > 1e-9:
        x, y, z, w = x / norm, y / norm, z / norm, w / norm
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    rx = vx + w * tx + (y * tz - z * ty)
    ry = vy + w * ty + (z * tx - x * tz)
    rz = vz + w * tz + (x * ty - y * tx)
    return [rx, ry, rz]


def compute_site_pos(
    eef_pos: list[float] | None, eef_quat_xyzw: list[float] | None
) -> list[float] | None:
    if not eef_pos or len(eef_pos) != 3:
        return None
    offset = quat_xyzw_rotate(eef_quat_xyzw or [0.0, 0.0, 0.0, 1.0], GRASP_SITE_LOCAL_M)
    return [round(float(eef_pos[i]) + offset[i], 4) for i in range(3)]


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


def quat_xyzw_to_mat(q: list[float] | tuple[float, ...] | None) -> list[list[float]]:
    if not q or len(q) != 4:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-9:
        x, y, z, w = x / n, y / n, z / n, w / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def mat_T_vec(m: list[list[float]], v: list[float]) -> list[float]:
    return [sum(m[r][c] * v[r] for r in range(3)) for c in range(3)]


def dist3(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


def dist2(a: list[float], b: list[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def safe_mean(vals: list[float]) -> float | None:
    return sum(vals) / len(vals) if vals else None


def safe_median(vals: list[float]) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 == 1 else (s[mid - 1] + s[mid]) / 2.0


def extract_program_code(tool_name: str, args: Any) -> tuple[str, bool]:
    """Return (display_code, is_heredoc) for bash / run_python calls."""
    if not isinstance(args, dict):
        return "", False
    if tool_name == "bash":
        cmd = str(args.get("command") or "")
        m = HEREDOC_RE.search(cmd)
        if m:
            return m.group(2).strip("\r\n"), True
        return cmd, False
    if tool_name == "run_python":
        return str(args.get("code") or args.get("path") or ""), False
    return "", False


def summarize_tool_call(name: str, args: Any) -> str:
    if not isinstance(args, dict):
        return f"{name}()"
    if name == "observe":
        cams = args.get("cameras")
        return f"observe({','.join(cams) if isinstance(cams, list) else 'all'})"
    if name == "locate":
        pts = args.get("points") or []
        parts = [
            f"{p.get('camera')}({p.get('x')},{p.get('y')})" for p in pts if isinstance(p, dict)
        ]
        return f"locate({' + '.join(parts)})"
    if name == "move":
        prof = args.get("profile", "approach")
        tgts = args.get("targets") or []
        parts = []
        for t in tgts:
            if isinstance(t, dict) and isinstance(t.get("pose"), list) and len(t["pose"]) >= 3:
                p = t["pose"]
                parts.append(f"{t.get('arm')}:[{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}]")
        return f"move({prof}; {' '.join(parts)})"
    if name in ("grasp", "release"):
        arms = args.get("arms") or []
        extra = f", open={args['opening_m']}" if "opening_m" in args else ""
        return f"{name}({','.join(map(str, arms))}{extra})"
    if name == "wait":
        return f"wait({args.get('steps')} steps)"
    if name == "finish":
        return f"finish({args.get('status', '')})"
    if name == "bash":
        raw_cmd = str(args.get("command", "")).strip()
        code, is_heredoc = extract_program_code("bash", args)
        if is_heredoc:
            meaningful = [
                ln.strip()
                for ln in code.splitlines()
                if ln.strip() and not ln.strip().startswith(("#", "from robot import", "import "))
            ]
            hint = meaningful[0][:40] if meaningful else "heredoc"
            return f"bash(python <<EOF: {hint})"
        cmd = raw_cmd.splitlines()
        first = cmd[0][:48] if cmd else ""
        return f"bash({first})"
    if name == "run_python":
        code = str(args.get("code") or args.get("path") or "").strip().splitlines()
        first = code[0][:48] if code else ""
        return f"run_python({first})"
    if name in ("read", "edit", "write"):
        fpath = str(args.get("path") or args.get("file_path") or args.get("file") or "")
        return f"{name}({fpath[:52]})"
    return f"{name}({json.dumps(args, ensure_ascii=False)[:56]})"


def resolve_initial_roots(cli_roots: list[str] | None, env_value: str | None = None) -> list[str]:
    """Resolve scan roots from CLI --roots or ROBODOJO_INSPECTOR_ROOTS without personal defaults."""
    if cli_roots is not None:
        return [r.strip() for r in cli_roots if r and r.strip()]
    raw_env = os.environ.get(ENV_ROOTS_VAR, "") if env_value is None else env_value
    if raw_env.strip():
        return [part.strip() for part in raw_env.split(os.pathsep) if part.strip()]
    return []


class TrajectoryCatalog:
    """Thread-safe read-only catalog and mtime-aware LRU episode cache."""

    def __init__(self, roots: list[str] | None = None) -> None:
        self._lock = threading.RLock()
        self._roots: list[Path] = []
        self._episodes: dict[str, Path] = {}
        self._parsed_cache: OrderedDict[str, tuple[tuple[int, int], dict[str, Any]]] = OrderedDict()
        self._max_cache = 6
        for r in roots or []:
            self.add_root(r, must_exist=False)

    def add_root(self, raw_path: str, *, must_exist: bool = True) -> Path:
        p = Path(raw_path).expanduser()
        if must_exist and not p.exists():
            raise FileNotFoundError(f"路径不存在: {raw_path}")
        if p.exists() and p.is_file():
            p = p.parent
        resolved = p.resolve()
        with self._lock:
            if resolved not in self._roots:
                self._roots.append(resolved)
        return resolved

    @staticmethod
    def _is_episode_dir(d: Path) -> bool:
        run_ep = d / "run" / "episodes"
        if not run_ep.is_dir():
            return False
        try:
            for sub in run_ep.iterdir():
                if (sub / "episode.json").is_file():
                    return True
        except OSError:
            return False
        return False

    def _discover_episodes(self, root: Path, max_depth: int = 6) -> list[Path]:
        if not root.exists():
            return []
        found: list[Path] = []
        visited: set[Path] = set()

        def walk(cur: Path, depth: int) -> None:
            try:
                real = cur.resolve()
            except OSError:
                return
            if real in visited:
                return
            visited.add(real)
            if self._is_episode_dir(cur):
                found.append(real)
                return
            if depth >= max_depth:
                return
            try:
                children = sorted(cur.iterdir(), key=lambda x: x.name)
            except OSError:
                return
            for child in children:
                if not child.is_dir():
                    continue
                if child.name in {
                    "artifacts",
                    "cache",
                    "tmp",
                    ".git",
                    "__pycache__",
                    "run",
                    "agy-state",
                    "node_modules",
                }:
                    continue
                walk(child, depth + 1)

        walk(root, 0)
        return found

    def _read_episode_summary(
        self, ep_dir: Path, batch_hint: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        ep_id = make_ep_id(ep_dir)
        name = ep_dir.name
        hint = batch_hint.get(name, {})

        result_data: dict[str, Any] = {}
        try:
            for sub in (ep_dir / "run" / "episodes").iterdir():
                rf = sub / "result.json"
                if rf.is_file():
                    result_data = json.loads(rf.read_text(encoding="utf-8"))
                    break
        except OSError:
            pass

        eval_data: dict[str, Any] = {}
        case_data: dict[str, Any] = {}
        native_root = ep_dir / "run" / "native"
        if native_root.is_dir():
            try:
                for sub in native_root.iterdir():
                    ef = sub / "worker" / "evaluation_outcome.json"
                    if ef.is_file():
                        eval_data = json.loads(ef.read_text(encoding="utf-8"))
                    cf = sub / "case.json"
                    if cf.is_file():
                        case_data = json.loads(cf.read_text(encoding="utf-8"))
                    break
            except OSError:
                pass

        res = result_data.get("result") or result_data
        score = eval_data.get("native_score")
        if score is None:
            score = hint.get("native_score")
        is_success = (
            res.get("correct") is True
            or hint.get("success") is True
            or (isinstance(score, (int, float)) and float(score) == 1.0)
        )
        outcome = (
            res.get("outcome")
            or hint.get("outcome")
            or ("task_success" if is_success else "task_failure")
        )
        terminal_reason = (
            res.get("terminal_reason")
            or res.get("termination_reason")
            or hint.get("terminal_reason")
            or hint.get("terminal")
            or ""
        )
        policy_steps = next(
            (
                int(v)
                for v in (
                    res.get("policy_steps"),
                    hint.get("policy_steps"),
                    hint.get("env_steps"),
                    res.get("solver_tool_calls"),
                )
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ),
            None,
        )
        turns = next(
            (
                int(v)
                for v in (hint.get("model_turns"), hint.get("turns"))
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ),
            None,
        )
        wall_s = next(
            (
                int(round(float(v)))
                for v in (hint.get("wall_s"), res.get("wall_seconds"))
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ),
            None,
        )
        credits = next(
            (
                round(float(v), 2)
                for v in (hint.get("credits"), hint.get("est_credits"))
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ),
            None,
        )
        if credits is None and isinstance(hint.get("usd"), (int, float)):
            credits = round(float(hint["usd"]) * 25.0, 2)
        total_tokens = next(
            (
                int(v)
                for v in (hint.get("total_tokens"), hint.get("tokens_total"))
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ),
            None,
        )
        if (
            total_tokens is None
            and isinstance(res.get("prompt_tokens"), (int, float))
            and isinstance(res.get("completion_tokens"), (int, float))
        ):
            total_tokens = int(res["prompt_tokens"]) + int(res["completion_tokens"])

        case_info = case_data.get("case") or {}
        task = case_info.get("task") or hint.get("task") or name
        layout_id = next(
            (
                v
                for v in (case_info.get("layout_id"), hint.get("layout_id"), hint.get("layout"))
                if v is not None
            ),
            None,
        )

        batch_dir = ep_dir.parent
        return {
            "id": ep_id,
            "name": name,
            "path": str(ep_dir),
            "batch_name": batch_dir.name,
            "batch_path": str(batch_dir),
            "task": task,
            "layout_id": layout_id,
            "case_id": case_info.get("case_id") or "",
            "score": float(score) if isinstance(score, (int, float)) else None,
            "outcome": outcome,
            "terminal_reason": terminal_reason,
            "turns": turns,
            "policy_steps": policy_steps,
            "wall_s": wall_s,
            "credits": credits,
            "total_tokens": total_tokens,
            "model": hint.get("model") or "",
            "has_images": bool((ep_dir / "artifacts").is_dir()),
            "mtime": int(ep_dir.stat().st_mtime) if ep_dir.exists() else 0,
        }

    def list_catalog(self) -> dict[str, Any]:
        """Dynamically rescan registered roots on every call so new runs appear immediately."""
        with self._lock:
            roots = list(self._roots)

        all_ep_dirs: list[Path] = []
        seen: set[Path] = set()
        for r in roots:
            for ep in self._discover_episodes(r):
                if ep not in seen:
                    seen.add(ep)
                    all_ep_dirs.append(ep)

        batch_hints: dict[Path, dict[str, dict[str, Any]]] = {}
        for ep in all_ep_dirs:
            bdir = ep.parent
            if bdir not in batch_hints:
                hints: dict[str, dict[str, Any]] = {}
                ejl = bdir / "episodes.jsonl"
                if ejl.is_file():
                    try:
                        for line in ejl.read_text(encoding="utf-8").splitlines():
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            key = row.get("episode") or row.get("id") or ""
                            if key:
                                hints[str(key)] = row
                    except Exception:
                        pass
                batch_hints[bdir] = hints

        batches_map: OrderedDict[str, dict[str, Any]] = OrderedDict()
        with self._lock:
            for ep in all_ep_dirs:
                ep_id = make_ep_id(ep)
                self._episodes[ep_id] = ep
                bdir = ep.parent
                bkey = str(bdir)
                if bkey not in batches_map:
                    readme_excerpt = ""
                    rm = bdir / "README.md"
                    if rm.is_file():
                        try:
                            readme_excerpt = rm.read_text(encoding="utf-8")[:600]
                        except OSError:
                            pass
                    batches_map[bkey] = {
                        "name": bdir.name,
                        "path": bkey,
                        "readme_excerpt": readme_excerpt,
                        "episodes": [],
                    }
                batches_map[bkey]["episodes"].append(
                    self._read_episode_summary(ep, batch_hints[bdir])
                )

        batches = list(batches_map.values())
        for b in batches:
            b["episodes"].sort(key=lambda e: natural_key(e["name"]))
            scores = [e["score"] for e in b["episodes"] if isinstance(e["score"], (int, float))]
            b["episode_count"] = len(b["episodes"])
            b["success_count"] = sum(
                1 for e in b["episodes"] if e["outcome"] == "task_success" or e["score"] == 1.0
            )
            b["mean_score"] = round(sum(scores) / len(scores), 3) if scores else None
            credit_vals = [
                float(e["credits"]) for e in b["episodes"] if isinstance(e["credits"], (int, float))
            ]
            b["total_credits"] = round(sum(credit_vals), 2) if credit_vals else None

        batches.sort(key=lambda b: -max((e["mtime"] for e in b["episodes"]), default=0))
        return {
            "roots": [str(r) for r in roots],
            "batches": batches,
        }

    def get_episode_dir(self, ep_id: str) -> Path:
        with self._lock:
            ep = self._episodes.get(ep_id)
        if ep is None:
            self.list_catalog()
            with self._lock:
                ep = self._episodes.get(ep_id)
        if ep is None or not ep.is_dir():
            raise KeyError(f"未找到回合 ID: {ep_id}")
        return ep

    @staticmethod
    def _episode_stamp(ep_dir: Path) -> tuple[int, int]:
        ep_json = next((ep_dir / "run" / "episodes").glob("*/episode.json"), None)
        if ep_json is None:
            raise FileNotFoundError(f"未找到 episode.json: {ep_dir}")
        st = ep_json.stat()
        rc_file = next(
            (ep_dir / "run" / "workspace-archive").glob("*/harness/receipts.jsonl"), None
        )
        rc_st = rc_file.stat() if rc_file and rc_file.is_file() else None
        return (
            st.st_mtime_ns ^ (rc_st.st_mtime_ns if rc_st else 0),
            st.st_size + (rc_st.st_size if rc_st else 0),
        )

    def get_episode_payload(self, ep_id: str) -> dict[str, Any]:
        ep_dir = self.get_episode_dir(ep_id)
        stamp = self._episode_stamp(ep_dir)
        with self._lock:
            cached = self._parsed_cache.get(ep_id)
            if cached is not None and cached[0] == stamp:
                self._parsed_cache.move_to_end(ep_id)
                return cached[1]

        payload = self._parse_episode(ep_id, ep_dir)
        with self._lock:
            self._parsed_cache[ep_id] = (stamp, payload)
            self._parsed_cache.move_to_end(ep_id)
            while len(self._parsed_cache) > self._max_cache:
                self._parsed_cache.popitem(last=False)
        return payload

    def get_turn_context(self, ep_id: str, turn_idx: int) -> dict[str, Any]:
        parsed = self.get_episode_payload(ep_id)
        ep_dir = self.get_episode_dir(ep_id)
        ep_json = next((ep_dir / "run" / "episodes").glob("*/episode.json"), None)
        if ep_json is None:
            raise FileNotFoundError("episode.json missing")
        d = json.loads(ep_json.read_text(encoding="utf-8"))
        tr = d["driver_attempts"][-1]["decision"]["evidence"]["agent"]["trajectory"]
        turns = tr.get("turns") or []
        if not 0 <= turn_idx < len(turns):
            raise ValueError(f"turn index {turn_idx} out of range (0..{len(turns) - 1})")
        turn = turns[turn_idx]
        req = turn.get("generation_request") or {}
        raw_msgs = req.get("messages") or []
        parsed_turns = parsed["turns"]
        parsed_steps = parsed["steps"]

        formatted_msgs = []
        total_img_blocks = 0
        tool_msg_seq = 0
        turn_by_tc_id: dict[str, tuple[dict[str, Any], bool]] = {}
        for pt_entry in parsed_turns:
            prog_obj = pt_entry.get("program")
            prog_acted = bool(
                isinstance(prog_obj, dict)
                and (
                    (prog_obj.get("relay") or {}).get("program_actions_recorded")
                    or prog_obj.get("sub_actions")
                )
            )
            cam_owner_id = (
                prog_obj.get("call_id")
                if prog_acted and isinstance(prog_obj, dict) and prog_obj.get("call_id")
                else (
                    pt_entry["tool_calls"][0]["id"]
                    if pt_entry.get("tool_calls") and pt_entry["tool_calls"][0].get("id")
                    else None
                )
            )
            for tc_entry in pt_entry.get("tool_calls") or []:
                cid_entry = tc_entry.get("id")
                if isinstance(cid_entry, str) and cid_entry:
                    turn_by_tc_id[cid_entry] = (pt_entry, cid_entry == cam_owner_id)

        def pretty_text(txt: str) -> str:
            s = txt.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    outer = json.loads(s)
                    if (
                        isinstance(outer, dict)
                        and set(outer.keys()) == {"content"}
                        and isinstance(outer["content"], str)
                    ):
                        try:
                            inner = json.loads(outer["content"])
                            return json.dumps(inner, indent=2, ensure_ascii=False)
                        except ValueError:
                            return outer["content"]
                    return json.dumps(outer, indent=2, ensure_ascii=False)
                except ValueError:
                    pass
            return txt

        for idx, m in enumerate(raw_msgs):
            role = m.get("role", "unknown")
            content = m.get("content")
            blocks_out = []

            if isinstance(content, str) and content:
                blocks_out.append({"type": "text", "text": pretty_text(content)})
            elif isinstance(content, list):
                for b in content:
                    if not isinstance(b, dict):
                        blocks_out.append({"type": "text", "text": str(b)})
                        continue
                    btype = b.get("type", "unknown")
                    if btype == "text":
                        blocks_out.append({"type": "text", "text": pretty_text(b.get("text", ""))})
                    elif btype in ("image_url", "image", "input_image"):
                        total_img_blocks += 1
                        blocks_out.append(
                            {
                                "type": "image_placeholder",
                                "summary": f"[内联图像 #{total_img_blocks}]",
                            }
                        )
                    else:
                        blocks_out.append(
                            {"type": btype, "text": json.dumps(b, ensure_ascii=False)[:400]}
                        )

            attached_images: list[dict[str, Any]] = []
            if idx == 1 and role == "user" and parsed_steps:
                for cam in ("head", "left_wrist", "right_wrist"):
                    h = parsed_steps[0]["views"].get(cam)
                    if h:
                        attached_images.append(
                            {"camera": cam, "step": 0, "hash": h, "label": f"{cam} @ step 0"}
                        )
                total_img_blocks += len(attached_images)
            elif role == "tool":
                tc_id = m.get("tool_call_id")
                matched = turn_by_tc_id.get(tc_id) if isinstance(tc_id, str) and tc_id else None
                if matched is not None:
                    pt, attach_cams = matched
                    tool_msg_seq = max(tool_msg_seq, int(pt["index"]) + 1)
                elif tool_msg_seq < len(parsed_turns):
                    pt = parsed_turns[tool_msg_seq]
                    attach_cams = True
                    tool_msg_seq += 1
                else:
                    pt = None
                    attach_cams = False
                if pt is not None and attach_cams:
                    st_after = pt["step_after"]
                    step_views = (
                        parsed_steps[st_after]["views"] if 0 <= st_after < len(parsed_steps) else {}
                    )
                    for cam in pt.get("returned_cameras") or []:
                        h = step_views.get(cam)
                        if h:
                            mark_note = (
                                " (带 locate 标记)" if pt["primary_tool"] == "locate" else ""
                            )
                            attached_images.append(
                                {
                                    "camera": cam,
                                    "step": st_after,
                                    "hash": h,
                                    "label": f"{cam} @ step {st_after}{mark_note}",
                                }
                            )
                    total_img_blocks += len(attached_images)

            formatted_msgs.append(
                {
                    "index": idx,
                    "role": role,
                    "name": m.get("name"),
                    "tool_call_id": m.get("tool_call_id"),
                    "tool_calls": m.get("tool_calls"),
                    "blocks": blocks_out,
                    "images": attached_images,
                }
            )
        return {
            "episode_id": ep_id,
            "turn_index": turn_idx,
            "model": req.get("model") or parsed["meta"].get("model"),
            "sampling": req.get("sampling"),
            "message_count": len(formatted_msgs),
            "image_block_count": total_img_blocks,
            "messages": formatted_msgs,
        }

    def _parse_episode(self, ep_id: str, ep_dir: Path) -> dict[str, Any]:
        t_start = time.monotonic()
        ep_json = next((ep_dir / "run" / "episodes").glob("*/episode.json"), None)
        if ep_json is None:
            raise FileNotFoundError(f"未找到 episode.json: {ep_dir}")
        d = json.loads(ep_json.read_text(encoding="utf-8"))

        eval_data: dict[str, Any] = {}
        case_data: dict[str, Any] = {}
        init_skeleton: dict[str, Any] = {}
        init_rigid: dict[str, list[float]] = {}
        step_skeletons: list[dict[str, Any]] = []
        step_rigids: list[dict[str, list[float]]] = []
        step_scores: list[float] = []

        native_sub = (
            next((ep_dir / "run" / "native").glob("*"), None)
            if (ep_dir / "run" / "native").is_dir()
            else None
        )
        if native_sub is not None:
            ef = native_sub / "worker" / "evaluation_outcome.json"
            if ef.is_file():
                eval_data = json.loads(ef.read_text(encoding="utf-8"))
            cf = native_sub / "case.json"
            if cf.is_file():
                case_data = json.loads(cf.read_text(encoding="utf-8"))
            isf = native_sub / "worker" / "initial_state.json"
            if isf.is_file():
                try:
                    raw_init = json.loads(isf.read_text(encoding="utf-8"))
                    bodies0 = (raw_init.get("observed_state") or {}).get("bodies") or {}
                    init_skeleton = self._extract_skeleton(bodies0)
                    init_rigid = self._extract_rigid_positions(bodies0)
                except Exception:
                    pass
            ajl = native_sub / "worker" / "actions.jsonl"
            if ajl.is_file():
                try:
                    with ajl.open("r", encoding="utf-8") as f:
                        for line in f:
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            obs_st = row.get("observed_state") or {}
                            bodies_i = obs_st.get("bodies") or {}
                            step_skeletons.append(self._extract_skeleton(bodies_i))
                            step_rigids.append(self._extract_rigid_positions(bodies_i))
                            sc = row.get("score")
                            step_scores.append(float(sc) if isinstance(sc, (int, float)) else 0.0)
                except Exception:
                    pass
        if not init_rigid and step_rigids:
            init_rigid = step_rigids[0]

        context_md = ""
        ws_harness = next((ep_dir / "run" / "workspace-archive").glob("*/harness/CONTEXT.md"), None)
        if ws_harness and ws_harness.is_file():
            context_md = ws_harness.read_text(encoding="utf-8")

        raw_receipts: list[dict[str, Any]] = []
        ws_receipts_file = next(
            (ep_dir / "run" / "workspace-archive").glob("*/harness/receipts.jsonl"), None
        )
        if ws_receipts_file and ws_receipts_file.is_file():
            try:
                for line in ws_receipts_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        if isinstance(row, dict):
                            raw_receipts.append(row)
            except Exception:
                raw_receipts = []

        recipe_yaml = (
            (ep_dir / "recipe.yaml").read_text(encoding="utf-8")
            if (ep_dir / "recipe.yaml").is_file()
            else ""
        )
        source_txt = (
            (ep_dir / "source.txt").read_text(encoding="utf-8")
            if (ep_dir / "source.txt").is_file()
            else ""
        )

        raw_actions = d.get("actions") or []
        control_steps: list[dict[str, Any]] = []

        reset_obs = (d.get("reset") or {}).get("observation") or {}
        control_steps.append(
            self._build_step_entry(
                step_idx=0,
                obs=reset_obs,
                cmd_action=None,
                skeleton=init_skeleton,
                native_score=0.0,
            )
        )

        for i, act_rec in enumerate(raw_actions):
            step_idx = i + 1
            trans = act_rec.get("transition") or {}
            obs = trans.get("observation") or {}
            info = trans.get("info") or {}
            sc = info.get("native_score")
            if sc is None and i < len(step_scores):
                sc = step_scores[i]
            skel = step_skeletons[i] if i < len(step_skeletons) else {}
            control_steps.append(
                self._build_step_entry(
                    step_idx=step_idx,
                    obs=obs,
                    cmd_action=act_rec.get("action"),
                    skeleton=skel,
                    native_score=float(sc) if isinstance(sc, (int, float)) else 0.0,
                )
            )

        driver_attempt = (d.get("driver_attempts") or [{}])[-1]
        agent_evidence = ((driver_attempt.get("decision") or {}).get("evidence") or {}).get(
            "agent"
        ) or {}
        tr = agent_evidence.get("trajectory") or {}
        rob_exec = (
            agent_evidence.get("robotics_execution")
            if isinstance(agent_evidence.get("robotics_execution"), dict)
            else {}
        )
        exec_turns_raw = rob_exec.get("turns") if isinstance(rob_exec.get("turns"), list) else None
        exec_turn_by_call: dict[str, dict[str, Any]] = {}
        if exec_turns_raw is not None:
            for et in exec_turns_raw:
                if not isinstance(et, dict):
                    continue
                cid = (et.get("request") or {}).get("call_id")
                if isinstance(cid, str) and cid:
                    exec_turn_by_call[cid] = et
        ws_calls_raw = (rob_exec.get("workspace") or {}).get("calls") or []
        shell_by_call: dict[str, dict[str, Any]] = {
            c["call_id"]: c["shell"]
            for c in ws_calls_raw
            if isinstance(c, dict)
            and isinstance(c.get("call_id"), str)
            and isinstance(c.get("shell"), dict)
        }
        relay_calls_raw = (rob_exec.get("robot_relay") or {}).get("calls") or []
        relay_by_call: dict[str, dict[str, Any]] = {
            c["call_id"]: c
            for c in relay_calls_raw
            if isinstance(c, dict) and isinstance(c.get("call_id"), str)
        }

        receipt_spans: list[tuple[int, int, int]] = []
        origin_by_call: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        outer_receipt_by_call: dict[str, dict[str, Any]] = {}
        for r_idx, r_row in enumerate(raw_receipts):
            r_after = max(0, int(r_row.get("sim_step") or 0))
            r_res = r_row.get("result") if isinstance(r_row.get("result"), dict) else {}
            if r_res.get("steps_used") is not None:
                r_used = max(0, int(r_res["steps_used"]))
                r_before = max(0, r_after - r_used)
            else:
                prev_sim = int(raw_receipts[r_idx - 1].get("sim_step") or 0) if r_idx > 0 else 0
                r_before = min(r_after, max(0, prev_sim))
                r_used = max(0, r_after - r_before)
            receipt_spans.append((r_before, r_after, r_used))
            orig = r_row.get("origin") if isinstance(r_row.get("origin"), dict) else None
            if orig is not None and isinstance(orig.get("call_id"), str):
                origin_by_call.setdefault(orig["call_id"], []).append((r_idx, r_row))
            elif isinstance(r_row.get("call_id"), str):
                outer_receipt_by_call[r_row["call_id"]] = r_row

        raw_turns = tr.get("turns") or []
        ext_meta = (tr.get("metadata") or {}).get("external") or {}
        usage_by_msg = ext_meta.get("usage_by_message") or []

        system_prompt = ""
        task_prompt = ""
        declared_tools: list[str] = []
        if raw_turns:
            req0 = raw_turns[0].get("generation_request") or {}
            for tdef in req0.get("tools") or []:
                if not isinstance(tdef, dict):
                    continue
                fn = tdef.get("function") if isinstance(tdef.get("function"), dict) else {}
                tname = fn.get("name") or tdef.get("name")
                if isinstance(tname, str) and tname and tname not in declared_tools:
                    declared_tools.append(tname)
            msgs0 = req0.get("messages") or []
            if len(msgs0) >= 1 and isinstance(msgs0[0].get("content"), str):
                system_prompt = msgs0[0]["content"]
            if len(msgs0) >= 2:
                c1 = msgs0[1].get("content")
                if isinstance(c1, str):
                    task_prompt = c1
                elif isinstance(c1, list):
                    task_prompt = "\n\n".join(
                        b.get("text", "")
                        for b in c1
                        if isinstance(b, dict) and b.get("type") == "text"
                    )

        if not context_md and reset_obs:
            context_md = (
                (reset_obs.get("backend_metadata") or {}).get("detailed_instruction")
            ) or task_prompt

        delivered_step: dict[str, int] = {"head": 0, "left_wrist": 0, "right_wrist": 0}
        last_locate_overlay: dict[str, Any] | None = None
        cumulative_images_in_ctx = 3

        turns_out: list[dict[str, Any]] = []
        locate_points_3d: list[dict[str, Any]] = []
        max_episode_steps = None

        for idx, t in enumerate(raw_turns):
            gen_req = t.get("generation_request") or {}
            gen_resp = t.get("generation_response") or {}
            env_trans = t.get("environment_transition") or {}
            trans_meta = env_trans.get("metadata") or {}
            obs_meta = trans_meta.get("observation") or {}
            rob_turn = ((trans_meta.get("robotics_execution") or {}).get("turn")) or {}

            if max_episode_steps is None and obs_meta.get("max_episode_steps"):
                max_episode_steps = int(obs_meta["max_episode_steps"])

            prev_step_after = turns_out[-1]["step_after"] if turns_out else 0
            step_before = rob_turn.get("episode_steps_before")
            if step_before is None:
                step_before = prev_step_after
            step_after = rob_turn.get("episode_steps_after")
            if step_after is None:
                step_after = obs_meta.get("episode_steps_used")
            if step_after is None:
                step_after = step_before
            step_before = max(0, min(int(step_before), len(control_steps) - 1))
            step_after = max(0, min(int(step_after), len(control_steps) - 1))

            planner_input_views = {}
            for cam in ("head", "left_wrist", "right_wrist"):
                d_step = max(0, min(delivered_step[cam], len(control_steps) - 1))
                planner_input_views[cam] = {
                    "step": d_step,
                    "hash": control_steps[d_step]["views"].get(cam),
                    "is_stale": d_step < step_before,
                }
            planner_locate_seen = last_locate_overlay

            raw_tcs = gen_resp.get("tool_calls") or []
            parsed_tcs = []
            for tc in raw_tcs:
                fn = tc.get("function") or {}
                name = fn.get("name") or tc.get("name") or "unknown"
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except ValueError:
                        args = {"_raw": raw_args}
                elif isinstance(raw_args, dict):
                    args = raw_args
                else:
                    args = {}
                parsed_tcs.append(
                    {
                        "id": tc.get("id", ""),
                        "name": name,
                        "args": args,
                        "summary": summarize_tool_call(name, args),
                    }
                )

            obs_str = env_trans.get("observation")
            receipt: dict[str, Any] = {}
            if isinstance(obs_str, str) and obs_str.strip():
                try:
                    parsed_obs = json.loads(obs_str)
                    if isinstance(parsed_obs, dict):
                        receipt = parsed_obs
                except ValueError:
                    receipt = {"_text": obs_str}

            returned_cameras: list[str] = []
            current_locate_overlay: dict[str, Any] | None = None
            primary_tool = parsed_tcs[0]["name"] if parsed_tcs else None
            primary_args = parsed_tcs[0]["args"] if parsed_tcs else {}
            primary_call_id = parsed_tcs[0]["id"] if parsed_tcs else ""

            # Identify program / bash execution and any relayed robot sub-actions
            def _is_relay_active_tc(tc_item: dict[str, Any]) -> bool:
                cid_i = tc_item.get("id") or ""
                if not cid_i:
                    return False
                rc_i = relay_by_call.get(cid_i) or {}
                return (
                    cid_i in origin_by_call
                    or int(rc_i.get("actions") or 0) > 0
                    or bool(rc_i.get("refused"))
                    or (
                        cid_i in exec_turn_by_call
                        and (exec_turn_by_call[cid_i].get("program_actions") or 0) > 0
                    )
                )

            prog_tc = next((tc for tc in parsed_tcs if _is_relay_active_tc(tc)), None) or next(
                (
                    tc
                    for tc in parsed_tcs
                    if tc["name"] in PROGRAM_TOOLS
                    or (
                        tc["id"] in exec_turn_by_call
                        and exec_turn_by_call[tc["id"]].get("program_actions") is not None
                    )
                ),
                None,
            )
            program_info: dict[str, Any] | None = None
            if prog_tc is not None:
                pcid = prog_tc["id"]
                ptool = prog_tc["name"]
                pargs = prog_tc["args"] if isinstance(prog_tc["args"], dict) else {}
                turn_prog_cids = list(
                    dict.fromkeys(
                        [
                            *(
                                tc["id"]
                                for tc in parsed_tcs
                                if tc["id"]
                                and (tc["name"] in PROGRAM_TOOLS or _is_relay_active_tc(tc))
                            ),
                            *([pcid] if pcid else []),
                        ]
                    )
                )
                et_row = exec_turn_by_call.get(pcid) or {}
                outer_rc_row = outer_receipt_by_call.get(pcid) or {}
                shell_info = shell_by_call.get(pcid) or (
                    outer_rc_row.get("shell")
                    if isinstance(outer_rc_row.get("shell"), dict)
                    else None
                )
                relay_row = relay_by_call.get(pcid) or {}
                t_resp = (
                    et_row.get("tool_response")
                    if isinstance(et_row.get("tool_response"), dict)
                    else {}
                )
                t_err = (
                    et_row.get("tool_error") if isinstance(et_row.get("tool_error"), dict) else None
                )
                rc_res_str = receipt.get("result") if isinstance(receipt.get("result"), str) else ""
                rc_err_str = receipt.get("error") if isinstance(receipt.get("error"), str) else ""
                stdout_txt = str(
                    t_resp.get("stdout")
                    or receipt.get("stdout")
                    or receipt.get("output")
                    or receipt.get("content")
                    or rc_res_str
                    or receipt.get("_text")
                    or ""
                )
                stderr_txt = str(t_resp.get("stderr") or receipt.get("stderr") or rc_err_str or "")
                combined_out = f"{stdout_txt}\n{stderr_txt}".strip()
                if not combined_out and isinstance(obs_str, str) and not receipt:
                    combined_out = obs_str

                if isinstance(shell_info, dict) and "exit_code" in shell_info:
                    ec_val = shell_info["exit_code"]
                    exit_class = (
                        "no_exit_code"
                        if ec_val is None
                        else ("exit0" if ec_val == 0 else "nonzero")
                    )
                elif NO_EXIT_CODE_MARK in combined_out:
                    ec_val = None
                    exit_class = "no_exit_code"
                elif t_resp.get("exit_code") is not None or receipt.get("exit_code") is not None:
                    ec_val = (
                        t_resp.get("exit_code")
                        if t_resp.get("exit_code") is not None
                        else receipt.get("exit_code")
                    )
                    exit_class = "exit0" if ec_val == 0 else "nonzero"
                elif rc_err_str:
                    ec_val = None
                    exit_class = "nonzero"
                elif rc_res_str:
                    ec_val = 0
                    exit_class = "exit0"
                else:
                    ec_val = None
                    exit_class = "unknown"

                code_body, is_heredoc = extract_program_code(ptool, pargs)
                src_text = "\n".join(
                    str(pargs.get(k))
                    for k in ("command", "code", "path")
                    if isinstance(pargs.get(k), str)
                )
                shipped_match = SHIPPED_SCRIPT_RE.search(src_text)

                relayed_rows = sorted(
                    (
                        pair
                        for cid_k in (turn_prog_cids or [pcid])
                        for pair in origin_by_call.get(cid_k, [])
                    ),
                    key=lambda item: item[0],
                )
                sub_actions: list[dict[str, Any]] = []
                for sub_idx, (r_idx, r_row) in enumerate(relayed_rows):
                    sb_raw, sa_raw, su_raw = receipt_spans[r_idx]
                    sb = max(0, min(sb_raw, len(control_steps) - 1))
                    sa = max(0, min(sa_raw, len(control_steps) - 1))
                    s_tool = str(r_row.get("tool") or "unknown")
                    s_args = r_row.get("args") if isinstance(r_row.get("args"), dict) else {}
                    s_res = r_row.get("result") if isinstance(r_row.get("result"), dict) else {}
                    s_warn = self._is_action_warn(s_tool, s_args, s_res)
                    s_loc_overlay = None
                    if s_tool == "locate" and "error" not in s_res:
                        s_loc_overlay = self._build_locate_overlay(
                            turn_index=idx,
                            step=sa,
                            args=s_args,
                            receipt=s_res,
                            locate_points_3d=locate_points_3d,
                            sub_index=sub_idx,
                        )
                        current_locate_overlay = s_loc_overlay
                    for s_step in range(sb + 1, sa + 1):
                        if 0 <= s_step < len(control_steps):
                            control_steps[s_step]["sub_action_index"] = sub_idx
                            control_steps[s_step]["sub_action_tool"] = s_tool
                    sub_actions.append(
                        {
                            "sub_index": sub_idx,
                            "seq": r_row.get("seq"),
                            "call_id": r_row.get("call_id") or f"{pcid}.r{sub_idx + 1}",
                            "tool": s_tool,
                            "args": s_args,
                            "summary": summarize_tool_call(s_tool, s_args),
                            "result": s_res,
                            "step_before": sb,
                            "step_after": sa,
                            "steps_used": su_raw,
                            "warn": s_warn,
                            "locate_overlay": s_loc_overlay,
                        }
                    )

                if exec_turns_raw is not None:
                    rec_prog_actions: int | None = sum(
                        int((exec_turn_by_call.get(cid_k) or {}).get("program_actions") or 0)
                        for cid_k in (turn_prog_cids or [pcid])
                    )
                else:
                    relay_act_vals = [
                        int(relay_by_call[cid_k]["actions"])
                        for cid_k in (turn_prog_cids or [pcid])
                        if cid_k in relay_by_call
                        and isinstance(relay_by_call[cid_k].get("actions"), int)
                    ]
                    rec_prog_actions = sum(relay_act_vals) if relay_act_vals else None
                refused_map: dict[str, int] = {}
                for cid_k in turn_prog_cids or [pcid]:
                    for k, v in ((relay_by_call.get(cid_k) or {}).get("refused") or {}).items():
                        if isinstance(v, (int, float)):
                            refused_map[str(k)] = refused_map.get(str(k), 0) + int(v)
                ended_ep_any = any(
                    bool((relay_by_call.get(cid_k) or {}).get("ended_episode"))
                    for cid_k in (turn_prog_cids or [pcid])
                )
                stopped_any = any(
                    bool((relay_by_call.get(cid_k) or {}).get("program_stopped"))
                    for cid_k in (turn_prog_cids or [pcid])
                )
                program_info = {
                    "call_id": pcid,
                    "tool": ptool,
                    "code": code_body,
                    "raw_command": str(pargs.get("command") or pargs.get("code") or ""),
                    "is_heredoc": is_heredoc,
                    "shipped_script": shipped_match.group(0) if shipped_match else None,
                    "stdout": stdout_txt,
                    "stderr": stderr_txt,
                    "tool_error": t_err,
                    "shell": {
                        "exit_code": ec_val,
                        "exit_class": exit_class,
                        "duration_s": (shell_info or {}).get("duration_s"),
                        "timed_out": bool((shell_info or {}).get("timed_out")),
                        "container_restarted": bool((shell_info or {}).get("container_restarted")),
                        "runner_error": (shell_info or {}).get("runner_error"),
                        "limit_exceeded": (shell_info or {}).get("limit_exceeded"),
                        "traceback": TRACEBACK_MARK in combined_out,
                    },
                    "relay": {
                        "program_actions_recorded": rec_prog_actions,
                        "origin_receipts_count": len(sub_actions),
                        "consistent": (
                            None
                            if rec_prog_actions is None or not raw_receipts
                            else rec_prog_actions == len(sub_actions)
                        ),
                        "refused": refused_map,
                        "ended_episode": ended_ep_any,
                        "program_stopped": stopped_any,
                        "elapsed_s": relay_row.get("elapsed_s"),
                        "primary_outcome": None,
                    },
                    "sub_actions": sub_actions,
                }

            if primary_tool == "observe" and receipt.get("executed") is not False:
                req_cams = primary_args.get("cameras")
                returned_cameras = (
                    [c for c in req_cams if c in CAM_TO_ROLE]
                    if isinstance(req_cams, list) and req_cams
                    else ["head", "left_wrist", "right_wrist"]
                )
            elif primary_tool == "locate" and "error" not in receipt:
                pts = primary_args.get("points") or []
                returned_cameras = list(
                    dict.fromkeys(
                        p["camera"]
                        for p in pts
                        if isinstance(p, dict) and p.get("camera") in CAM_TO_ROLE
                    )
                )
                current_locate_overlay = self._build_locate_overlay(
                    turn_index=idx,
                    step=step_after,
                    args=primary_args,
                    receipt=receipt,
                    locate_points_3d=locate_points_3d,
                )
            elif primary_tool == "move":
                arms = [
                    tgt.get("arm")
                    for tgt in (primary_args.get("targets") or [])
                    if isinstance(tgt, dict) and tgt.get("arm") in ("left", "right")
                ]
                returned_cameras = ["head", *[f"{a}_wrist" for a in ("left", "right") if a in arms]]
            elif primary_tool in ("grasp", "release") and "error" not in receipt:
                arms = [a for a in (primary_args.get("arms") or []) if a in ("left", "right")]
                returned_cameras = ["head", *[f"{a}_wrist" for a in ("left", "right") if a in arms]]
            elif primary_tool == "wait":
                returned_cameras = ["head"]
            elif primary_tool == "pick_and_place":
                arm = primary_args.get("arm")
                returned_cameras = (
                    ["head", f"{arm}_wrist"] if arm in ("left", "right") else ["head"]
                )
            elif primary_tool == "vla_act":
                returned_cameras = ["head", "left_wrist", "right_wrist"]

            if program_info is not None:
                acted_any = (program_info["relay"]["program_actions_recorded"] or 0) > 0 or bool(
                    program_info["sub_actions"]
                )
                if (
                    acted_any
                    and not env_trans.get("done")
                    and not program_info["relay"]["ended_episode"]
                ):
                    returned_cameras = ["head", "left_wrist", "right_wrist"]
            elif (
                primary_call_id and primary_call_id in origin_by_call and not env_trans.get("done")
            ):
                returned_cameras = ["head", "left_wrist", "right_wrist"]

            for cam in returned_cameras:
                delivered_step[cam] = step_after
            last_locate_overlay = current_locate_overlay

            for s in range(step_before + 1, step_after + 1):
                if 0 <= s < len(control_steps):
                    control_steps[s]["turn_index"] = idx

            usage = usage_by_msg[idx] if idx < len(usage_by_msg) else (gen_resp.get("usage") or {})
            msg_count = len(gen_req.get("messages") or [])
            ctx_images_before = cumulative_images_in_ctx
            cumulative_images_in_ctx += len(returned_cameras)

            turns_out.append(
                {
                    "index": idx,
                    "step_before": step_before,
                    "step_after": step_after,
                    "steps_used": max(0, step_after - step_before),
                    "assistant_text": gen_resp.get("content") or "",
                    "reasoning_content": gen_resp.get("reasoning_content") or "",
                    "finish_reason": gen_resp.get("finish_reason"),
                    "tool_calls": parsed_tcs,
                    "primary_tool": primary_tool or "text_only",
                    "observation_raw": obs_str or "",
                    "receipt": receipt,
                    "planner_input_views": planner_input_views,
                    "planner_locate_seen": planner_locate_seen,
                    "returned_cameras": returned_cameras,
                    "locate_overlay": current_locate_overlay,
                    "program": program_info,
                    "context_stats": {
                        "message_count": msg_count,
                        "images_in_context": ctx_images_before,
                    },
                    "usage": {
                        "input": usage.get("input") or usage.get("prompt_tokens") or 0,
                        "cacheRead": usage.get("cacheRead") or 0,
                        "output": usage.get("output") or usage.get("completion_tokens") or 0,
                        "reasoning": usage.get("reasoning") or 0,
                        "totalTokens": usage.get("totalTokens") or usage.get("total_tokens") or 0,
                        "cost_usd": ((usage.get("cost") or {}).get("total"))
                        if isinstance(usage.get("cost"), dict)
                        else 0.0,
                    },
                }
            )

        tot_in = sum(u.get("input", 0) for u in usage_by_msg)
        tot_cache = sum(u.get("cacheRead", 0) for u in usage_by_msg)
        tot_out = sum(u.get("output", 0) for u in usage_by_msg)
        tot_tokens = sum(u.get("totalTokens", 0) for u in usage_by_msg)
        tot_cost = sum(
            ((u.get("cost") or {}).get("total", 0.0))
            for u in usage_by_msg
            if isinstance(u.get("cost"), dict)
        )

        case_info = case_data.get("case") or {}
        task_no = str(case_info.get("task_no") or ep_dir.name.split("-")[0] or "")
        program_metrics = self._compute_program_metrics(
            turns=turns_out,
            control_steps=control_steps,
            raw_receipts=raw_receipts,
            receipt_spans=receipt_spans,
            rob_exec=rob_exec,
            init_rigid=init_rigid,
            step_rigids=step_rigids,
            task_no=task_no,
        )
        diagnostics = self._compute_diagnostics(
            turns_out,
            control_steps,
            declared_tools=declared_tools,
            system_prompt=system_prompt,
            recipe_yaml=recipe_yaml,
            program_metrics=program_metrics,
        )
        res = d.get("result") or {}
        wall_s = None
        if turns_out:
            rem_last = next(
                (
                    t["receipt"].get("seconds_remaining")
                    for t in reversed(turns_out)
                    if t["receipt"].get("seconds_remaining") is not None
                ),
                None,
            )
            if isinstance(rem_last, (int, float)):
                wall_s = max(0, int(6000 - rem_last))

        parse_ms = round((time.monotonic() - t_start) * 1000, 1)

        return {
            "id": ep_id,
            "name": ep_dir.name,
            "path": str(ep_dir),
            "parse_ms": parse_ms,
            "meta": {
                "task": case_info.get("task")
                or (d.get("episode") or {}).get("task_id")
                or ep_dir.name,
                "case_id": case_info.get("case_id") or "",
                "layout_id": case_info.get("layout_id"),
                "variant": case_info.get("variant") or "",
                "agent": ext_meta.get("agent") or "direct",
                "model": ext_meta.get("model")
                or (
                    (raw_turns[0].get("generation_request") or {}).get("model") if raw_turns else ""
                ),
                "provider": ext_meta.get("provider") or "",
                "outcome": res.get("outcome") or "",
                "validity": res.get("validity") or "",
                "terminal_reason": res.get("terminal_reason") or tr.get("termination_reason") or "",
                "native_score": eval_data.get("native_score", res.get("native_score")),
                "score_tiers": eval_data.get("score_tiers") or [],
                "eval_reason": eval_data.get("reason") or "",
                "policy_steps": res.get("policy_steps", len(raw_actions)),
                "max_episode_steps": max_episode_steps or len(raw_actions),
                "turn_count": len(turns_out),
                "wall_s": wall_s,
                "final_text": tr.get("final_text") or "",
                "usage_totals": {
                    "input": tot_in,
                    "cacheRead": tot_cache,
                    "output": tot_out,
                    "totalTokens": tot_tokens,
                    "cache_hit_ratio": round(tot_cache / (tot_in + tot_cache), 4)
                    if (tot_in + tot_cache) > 0
                    else 0.0,
                    "cost_usd": round(tot_cost, 4),
                    "est_credits": round(tot_cost * 25.0, 2),
                },
            },
            "prompts": {
                "system_prompt": system_prompt,
                "task_prompt": task_prompt,
                "context_md": context_md,
                "recipe_yaml": recipe_yaml,
                "source_txt": source_txt,
            },
            "diagnostics": diagnostics,
            "locate_points_3d": locate_points_3d,
            "turns": turns_out,
            "steps": control_steps,
        }

    @staticmethod
    def _extract_rigid_positions(bodies: dict[str, Any]) -> dict[str, list[float]]:
        if not bodies:
            return {}
        out: dict[str, list[float]] = {}
        for key, val in bodies.items():
            if not isinstance(key, str) or not key.startswith("/rigid/"):
                continue
            pos = val.get("pos") if isinstance(val, dict) else None
            if isinstance(pos, list) and len(pos) >= 3:
                out[key] = [float(pos[0]), float(pos[1]), float(pos[2])]
        return out

    @staticmethod
    def _locate_receipt_valid(rc: dict[str, Any]) -> bool:
        if not isinstance(rc, dict) or "error" in rc:
            return False
        if isinstance(rc.get("points"), list):
            pts = rc["points"]
            return len(pts) > 0 and all(isinstance(p, dict) and p.get("valid") is True for p in pts)
        return rc.get("valid") is True

    @classmethod
    def _is_action_warn(cls, tool: str, args: dict[str, Any], res: dict[str, Any]) -> bool:
        if not isinstance(res, dict):
            return False
        if res.get("error"):
            return True
        sr = res.get("stop_reason")
        if sr in ("unreachable", "stalled"):
            return True
        if tool == "locate" and (
            not cls._locate_receipt_valid(res) or bool(res.get("outline_error"))
        ):
            return True
        arms_res = res.get("arms") if isinstance(res.get("arms"), dict) else {}
        if tool == "grasp":
            check_arms = (
                [a for a in (args.get("arms") or []) if isinstance(a, str)]
                if isinstance(args, dict) and args.get("arms")
                else list(arms_res.keys())
            )
            for arm in check_arms:
                ar = arms_res.get(arm) if isinstance(arms_res.get(arm), dict) else {}
                contact = ar.get("contact")
                if contact is None and isinstance(ar.get("opening_m"), (int, float)):
                    contact = float(ar["opening_m"]) > CONTACT_MIN_OPENING_M
                if contact is False:
                    return True
        for ar in arms_res.values():
            if isinstance(ar, dict) and ar.get("slip_suspected") is True:
                return True
        return False

    @staticmethod
    def _build_locate_overlay(
        *,
        turn_index: int,
        step: int,
        args: dict[str, Any],
        receipt: dict[str, Any],
        locate_points_3d: list[dict[str, Any]],
        sub_index: int | None = None,
    ) -> dict[str, Any]:
        raw_pts = args.get("points") if isinstance(args, dict) else None
        pts = [p for p in (raw_pts or []) if isinstance(p, dict)]
        if isinstance(receipt.get("points"), list):
            pair_rcs = [p for p in receipt["points"] if isinstance(p, dict)]
            pairs_out: list[dict[str, Any]] = []
            valid_3d_pts: list[list[float]] = []
            max_reproj: list[float] = []
            first_sug = None
            first_reason = None
            for p_idx, pr in enumerate(pair_rcs):
                marks = pts[p_idx * 2 : p_idx * 2 + 2]
                p_valid = bool(pr.get("valid"))
                p_pt = (
                    pr.get("point")
                    if isinstance(pr.get("point"), list) and len(pr["point"]) == 3
                    else None
                )
                if p_valid and p_pt is not None:
                    valid_3d_pts.append(p_pt)
                    locate_points_3d.append(
                        {
                            "turn_index": turn_index,
                            "sub_index": sub_index,
                            "pair_index": p_idx,
                            "step": step,
                            "point": p_pt,
                        }
                    )
                rep = pr.get("reprojection_error_px")
                if isinstance(rep, list):
                    max_reproj.extend(float(x) for x in rep if isinstance(x, (int, float)))
                elif isinstance(rep, (int, float)):
                    max_reproj.append(float(rep))
                if first_sug is None and isinstance(pr.get("suggestion"), dict):
                    first_sug = pr["suggestion"]
                if first_reason is None and pr.get("reason"):
                    first_reason = pr["reason"]
                pairs_out.append(
                    {
                        "pair_index": p_idx,
                        "marks": marks,
                        "valid": p_valid,
                        "point_3d": p_pt,
                        "reprojection_error_px": rep,
                        "suggestion": pr.get("suggestion"),
                        "reason": pr.get("reason"),
                    }
                )
            all_valid = len(pair_rcs) > 0 and all(p["valid"] for p in pairs_out)
            outline = receipt.get("outline") if isinstance(receipt.get("outline"), dict) else None
            primary_pt = (
                outline.get("center")
                if outline
                and isinstance(outline.get("center"), list)
                and len(outline["center"]) == 3
                else (valid_3d_pts[0] if valid_3d_pts else None)
            )
            return {
                "turn_index": turn_index,
                "sub_index": sub_index,
                "step": step,
                "points": pts,
                "valid": all_valid,
                "point_3d": primary_pt,
                "points_3d": valid_3d_pts,
                "pairs": pairs_out,
                "outline": outline,
                "outline_error": receipt.get("outline_error"),
                "reprojection_error_px": [round(max(max_reproj), 2)] if max_reproj else None,
                "suggestion": first_sug,
                "reason": first_reason,
            }

        p_valid = bool(receipt.get("valid"))
        p_pt = (
            receipt.get("point")
            if isinstance(receipt.get("point"), list) and len(receipt["point"]) == 3
            else None
        )
        if p_valid and p_pt is not None:
            locate_points_3d.append(
                {
                    "turn_index": turn_index,
                    "sub_index": sub_index,
                    "pair_index": 0,
                    "step": step,
                    "point": p_pt,
                }
            )
        return {
            "turn_index": turn_index,
            "sub_index": sub_index,
            "step": step,
            "points": pts,
            "valid": p_valid,
            "point_3d": p_pt,
            "points_3d": [p_pt] if (p_valid and p_pt is not None) else [],
            "pairs": None,
            "outline": None,
            "outline_error": receipt.get("outline_error"),
            "reprojection_error_px": receipt.get("reprojection_error_px"),
            "suggestion": receipt.get("suggestion"),
            "reason": receipt.get("reason"),
        }

    @classmethod
    def _compute_program_metrics(
        cls,
        *,
        turns: list[dict[str, Any]],
        control_steps: list[dict[str, Any]],
        raw_receipts: list[dict[str, Any]],
        receipt_spans: list[tuple[int, int, int]],
        rob_exec: dict[str, Any],
        init_rigid: dict[str, list[float]],
        step_rigids: list[dict[str, list[float]]],
        task_no: str,
    ) -> dict[str, Any]:
        exec_turns = rob_exec.get("turns") if isinstance(rob_exec.get("turns"), list) else None
        ws_calls = (rob_exec.get("workspace") or {}).get("calls") or []
        relay_calls = (rob_exec.get("robot_relay") or {}).get("calls") or []
        shell_by_call = {
            c.get("call_id"): c.get("shell")
            for c in ws_calls
            if isinstance(c, dict) and isinstance(c.get("call_id"), str)
        }
        relay_by_call = {
            c.get("call_id"): c
            for c in relay_calls
            if isinstance(c, dict) and isinstance(c.get("call_id"), str)
        }

        turn_by_call: dict[str, dict[str, Any]] = {}
        for t in turns:
            for tc in t.get("tool_calls") or []:
                cid = tc.get("id")
                if isinstance(cid, str) and cid:
                    turn_by_call[cid] = t

        # 1. Outer program calls
        outer: list[dict[str, Any]] = []
        if exec_turns is not None:
            for et in exec_turns:
                if not isinstance(et, dict):
                    continue
                req = et.get("request") or {}
                tid = req.get("tool_id")
                if tid in PROGRAM_TOOLS or et.get("program_actions") is not None:
                    cid = req.get("call_id")
                    t_match = turn_by_call.get(cid) if isinstance(cid, str) else None
                    outer.append(
                        {
                            "call_id": cid,
                            "turn": t_match["index"] if t_match else None,
                            "tool": tid,
                            "arguments": req.get("arguments"),
                            "program_actions": int(et.get("program_actions") or 0),
                            "response": et.get("tool_response") or {},
                            "tool_error": bool(et.get("tool_error")),
                        }
                    )
        elif raw_receipts:
            for r in raw_receipts:
                if r.get("tool") in PROGRAM_TOOLS:
                    cid = r.get("call_id")
                    t_match = turn_by_call.get(cid) if isinstance(cid, str) else None
                    r_res_dict = r.get("result") if isinstance(r.get("result"), dict) else {}
                    outer.append(
                        {
                            "call_id": cid,
                            "turn": t_match["index"] if t_match else None,
                            "tool": r.get("tool"),
                            "arguments": r.get("args"),
                            "program_actions": None,
                            "response": r_res_dict
                            or ((t_match.get("receipt") or {}) if t_match else {}),
                            "tool_error": bool(r_res_dict.get("error")),
                            "shell": r.get("shell"),
                        }
                    )
        else:
            for t in turns:
                for tc in t.get("tool_calls") or []:
                    if tc.get("name") in PROGRAM_TOOLS:
                        outer.append(
                            {
                                "call_id": tc.get("id"),
                                "turn": t["index"],
                                "tool": tc.get("name"),
                                "arguments": tc.get("args"),
                                "program_actions": None,
                                "response": t.get("receipt") or {},
                                "tool_error": bool((t.get("receipt") or {}).get("error")),
                            }
                        )

        origin_indices: list[int] = []
        origin_by_call: dict[str, list[int]] = {}
        for i, r in enumerate(raw_receipts):
            orig = r.get("origin")
            if isinstance(orig, dict):
                origin_indices.append(i)
                cid = orig.get("call_id")
                if isinstance(cid, str):
                    origin_by_call.setdefault(cid, []).append(i)

        # 2. P_consistency
        recorded = (
            sum(int(o["program_actions"] or 0) for o in outer) if exec_turns is not None else None
        )
        if exec_turns is None or not raw_receipts:
            consistency = "unchecked"
        elif recorded == len(origin_indices):
            consistency = "ok"
        else:
            consistency = "INCONSISTENT"

        inconsistent_calls: list[dict[str, Any]] = []
        if exec_turns is not None and raw_receipts:
            per_call = {o["call_id"]: int(o["program_actions"] or 0) for o in outer if o["call_id"]}
            for cid in sorted({*per_call, *origin_by_call}, key=str):
                if per_call.get(cid, 0) != len(origin_by_call.get(cid, [])):
                    t_match = turn_by_call.get(cid)
                    inconsistent_calls.append(
                        {
                            "call_id": cid,
                            "turn": t_match["index"] if t_match else None,
                            "program_actions": per_call.get(cid, 0),
                            "origin_receipts": len(origin_by_call.get(cid, [])),
                        }
                    )

        # 3. S-1a & S-1b
        def compute_share(target_tools: tuple[str, ...]) -> dict[str, Any]:
            n = prog_n = steps_sum = prog_steps = 0
            if raw_receipts:
                for i, r in enumerate(raw_receipts):
                    if r.get("tool") not in target_tools:
                        continue
                    s_used = receipt_spans[i][2] if i < len(receipt_spans) else 0
                    n += 1
                    steps_sum += s_used
                    if isinstance(r.get("origin"), dict):
                        prog_n += 1
                        prog_steps += s_used
            else:
                for t in turns:
                    if t["primary_tool"] in target_tools and "error" not in (
                        t.get("receipt") or {}
                    ):
                        n += 1
                        steps_sum += int(t.get("steps_used") or 0)
            return {
                "n": n,
                "program_n": prog_n,
                "call_share": round(prog_n / n, 4) if n > 0 else None,
                "steps": steps_sum,
                "program_steps": prog_steps,
                "step_share": round(prog_steps / steps_sum, 4) if steps_sum > 0 else None,
            }

        s1a = compute_share(MOTION_TOOLS)
        s1b = compute_share(MOTION_TOOLS + SENSING_TOOLS)

        # 4. S-3: actions per program call that acted
        if exec_turns is not None:
            acted = [o for o in outer if (o["program_actions"] or 0) >= 1]
        else:
            acted = [
                {"call_id": c, "program_actions": len(ix)} for c, ix in origin_by_call.items() if ix
            ]
        s3_all = [float(o["program_actions"]) for o in acted]
        s3_phys = [
            float(
                sum(
                    1
                    for i in origin_by_call.get(str(o["call_id"]), [])
                    if raw_receipts[i].get("tool") in MOTION_TOOLS
                )
            )
            for o in acted
        ]

        # 5. S-0 funnel
        skill_md_re = re.compile(r"(?:^|/)SKILL\.md$")
        read_via_tool = False
        read_via_shell = False
        if exec_turns is not None:
            for et in exec_turns:
                req = (et.get("request") or {}) if isinstance(et, dict) else {}
                args = req.get("arguments") if isinstance(req.get("arguments"), dict) else {}
                if req.get("tool_id") == "read" and skill_md_re.search(str(args.get("path", ""))):
                    read_via_tool = True
        else:
            for t in turns:
                for tc in t.get("tool_calls") or []:
                    args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                    p_str = str(args.get("path") or args.get("file_path") or args.get("file") or "")
                    if tc.get("name") == "read" and skill_md_re.search(p_str):
                        read_via_tool = True

        attempts: list[dict[str, Any]] = []
        for o in outer:
            cid = o["call_id"]
            shell = (shell_by_call.get(cid) if isinstance(cid, str) else None) or o.get("shell")
            resp = o["response"] if isinstance(o["response"], dict) else {}
            res_str = resp.get("result") if isinstance(resp.get("result"), str) else ""
            err_str = resp.get("error") if isinstance(resp.get("error"), str) else ""
            text = "\n".join(
                part
                for part in (
                    str(resp.get("stdout") or ""),
                    str(resp.get("stderr") or ""),
                    res_str,
                    err_str,
                )
                if part
            )
            if isinstance(shell, dict) and "exit_code" in shell:
                ec = shell["exit_code"]
                cls_name = "no_exit_code" if ec is None else ("exit0" if ec == 0 else "nonzero")
            elif NO_EXIT_CODE_MARK in text:
                cls_name = "no_exit_code"
            elif resp.get("exit_code") is not None:
                cls_name = "exit0" if resp["exit_code"] == 0 else "nonzero"
            elif err_str:
                cls_name = "nonzero"
            elif res_str:
                cls_name = "exit0"
            else:
                cls_name = "unknown"
            a_dict = o["arguments"] if isinstance(o["arguments"], dict) else {}
            src = "\n".join(
                str(a_dict.get(k))
                for k in ("command", "code", "path")
                if isinstance(a_dict.get(k), str)
            )
            if "SKILL.md" in src:
                read_via_shell = True
            acted_cnt = (
                len(origin_by_call.get(str(cid), []))
                if o["program_actions"] is None
                else int(o["program_actions"] or 0)
            )
            attempts.append(
                {
                    "call_id": cid,
                    "turn": o.get("turn"),
                    "tool": o["tool"],
                    "exit_class": cls_name,
                    "traceback": TRACEBACK_MARK in text,
                    "tool_error": bool(o.get("tool_error")),
                    "timed_out": bool(isinstance(shell, dict) and shell.get("timed_out")),
                    "runner_error": shell.get("runner_error") if isinstance(shell, dict) else None,
                    "shipped_script": bool(SHIPPED_SCRIPT_RE.search(src)),
                    "acted": acted_cnt >= 1,
                }
            )
        att_by_call = {a["call_id"]: a for a in attempts if a.get("call_id")}

        # 6. Rigid-body grasp/carry/transport analysis for truth-based slip & M-5t
        rigid_keys = sorted(init_rigid.keys())
        has_rigid_truth = len(rigid_keys) > 0 and task_no != "T8"
        max_sim_step = max(0, len(control_steps) - 1)

        def get_rigid_map(step_num: int) -> dict[str, list[float]]:
            if step_num <= 0 or not step_rigids:
                return init_rigid
            idx_s = min(max(1, int(step_num)), len(step_rigids)) - 1
            return step_rigids[idx_s] or init_rigid

        def receipt_turn_key(r_row: dict[str, Any], idx_r: int) -> tuple[str, Any]:
            orig = r_row.get("origin")
            if isinstance(orig, dict) and orig.get("call_id"):
                return ("call", orig["call_id"])
            if r_row.get("call_id"):
                return ("call", r_row["call_id"])
            return ("idx", idx_r)

        slip_calls: set[str] = set()
        transports: list[dict[str, Any]] = []
        if has_rigid_truth and raw_receipts:
            for i, r in enumerate(raw_receipts):
                res = r.get("result") if isinstance(r.get("result"), dict) else {}
                arms_closing: list[str] = []
                if r.get("tool") == "grasp" and res.get("executed"):
                    r_args = r.get("args") if isinstance(r.get("args"), dict) else {}
                    arms_closing = [a for a in (r_args.get("arms") or []) if a in ("left", "right")]
                elif r.get("tool") == "move" and res.get("executed"):
                    r_args = r.get("args") if isinstance(r.get("args"), dict) else {}
                    for tg in r_args.get("targets") or []:
                        if not isinstance(tg, dict):
                            continue
                        a_name = tg.get("arm")
                        a_res = (res.get("arms") or {}).get(a_name) or {}
                        if (
                            a_name in ("left", "right")
                            and tg.get("gripper") == "close"
                            and a_res.get("pose_reached")
                        ):
                            arms_closing.append(a_name)
                if not arms_closing:
                    continue

                step_g = min(max_sim_step, max(0, int(r.get("sim_step") or 0)))
                step_gb = (
                    min(max_sim_step, max(0, int(raw_receipts[i - 1].get("sim_step") or 0)))
                    if i > 0
                    else 0
                )
                rig_g = get_rigid_map(step_g)
                step_arms_g = control_steps[step_g]["arms"]

                for arm in arms_closing:
                    arm_st_g = step_arms_g.get(arm) or {}
                    gs_g = arm_st_g.get("site_pos") or [0.0, 0.0, 0.0]
                    rm_arm_g = quat_xyzw_to_mat(arm_st_g.get("eef_quat"))
                    arm_res = (res.get("arms") or {}).get(arm) or {}
                    pose_g = (arm_res.get("pose") or gs_g)[:3]

                    avail_keys = [k for k in rigid_keys if k in rig_g]
                    if not avail_keys:
                        continue
                    best_k = min(avail_keys, key=lambda k: dist3(pose_g, rig_g[k]))
                    obj_pos_g = rig_g[best_k]

                    rel_idx = None
                    for j in range(i + 1, len(raw_receipts)):
                        rj = raw_receipts[j]
                        res_j = rj.get("result") if isinstance(rj.get("result"), dict) else {}
                        if not res_j.get("executed"):
                            continue
                        rj_args = rj.get("args") if isinstance(rj.get("args"), dict) else {}
                        if rj.get("tool") == "release" and arm in (rj_args.get("arms") or []):
                            rel_idx = j
                            break
                        if rj.get("tool") == "move":
                            hit_open = False
                            for tg_j in rj_args.get("targets") or []:
                                if (
                                    isinstance(tg_j, dict)
                                    and tg_j.get("arm") == arm
                                    and tg_j.get("gripper") in ("open", 1, 0.088)
                                    and ((res_j.get("arms") or {}).get(arm) or {}).get(
                                        "pose_reached", True
                                    )
                                ):
                                    hit_open = True
                                    break
                            if hit_open:
                                rel_idx = j
                                break

                    carry_end_raw = (
                        (int(raw_receipts[rel_idx - 1].get("sim_step") or 0) if rel_idx > 0 else 0)
                        if rel_idx is not None
                        else max_sim_step
                    )
                    carry_end = max(step_g, min(carry_end_raw, max_sim_step))
                    lift_win_end = min(carry_end, step_g + GRASP_LIFT_WINDOW_STEPS)

                    z0 = obj_pos_g[2]
                    max_dz_win = 0.0
                    for s_step in range(step_g, lift_win_end + 1):
                        pos_s = get_rigid_map(s_step).get(best_k)
                        if pos_s is not None:
                            max_dz_win = max(max_dz_win, pos_s[2] - z0)
                    lifted = max_dz_win > GRASP_LIFT_MIN_DZ_M
                    if not lifted:
                        continue

                    rel_vec_0 = mat_T_vec(rm_arm_g, [obj_pos_g[c] - gs_g[c] for c in range(3)])
                    arm_st_ce = control_steps[carry_end]["arms"].get(arm) or {}
                    gs_ce = arm_st_ce.get("site_pos") or gs_g
                    rm_arm_ce = quat_xyzw_to_mat(arm_st_ce.get("eef_quat"))
                    obj_pos_ce = get_rigid_map(carry_end).get(best_k, obj_pos_g)
                    rel_vec_ce = mat_T_vec(rm_arm_ce, [obj_pos_ce[c] - gs_ce[c] for c in range(3)])
                    local_drift_ce = dist3(rel_vec_0, rel_vec_ce)
                    opening_ce = float(arm_st_ce.get("opening_m") or 0.0)

                    dropped = (opening_ce < CONTACT_MIN_OPENING_M) or (
                        local_drift_ce > CARRY_DROP_LOCAL_DRIFT_M
                        and (obj_pos_ce[2] - z0) < GRASP_LIFT_MIN_DZ_M
                    )
                    if dropped:
                        orig_g = r.get("origin")
                        if isinstance(orig_g, dict) and isinstance(orig_g.get("call_id"), str):
                            slip_calls.add(orig_g["call_id"])
                        continue

                    if rel_idx is not None:
                        step_r = min(
                            max_sim_step, max(0, int(raw_receipts[rel_idx].get("sim_step") or 0))
                        )
                        settle_step = max(
                            step_r, min(max_sim_step, carry_end + RELEASE_SETTLE_WINDOW_STEPS)
                        )
                        pos_rest = get_rigid_map(settle_step).get(best_k, obj_pos_ce)
                        if (
                            dist2(obj_pos_g, pos_rest) > TRANSPORT_MIN_XY_DISP_M
                            and pos_rest[2] > TRANSPORT_MIN_REST_Z_M
                        ):
                            turn_keys = {
                                receipt_turn_key(raw_receipts[k], k) for k in range(i, rel_idx + 1)
                            }
                            used_prog = any(
                                isinstance(raw_receipts[k].get("origin"), dict)
                                for k in range(i, rel_idx + 1)
                            )
                            start_turn = control_steps[min(max_sim_step, step_g)]["turn_index"]
                            end_turn = control_steps[min(max_sim_step, step_r)]["turn_index"]
                            transports.append(
                                {
                                    "arm": arm,
                                    "body": best_k,
                                    "step_start": step_gb,
                                    "step_end": step_r,
                                    "turn_start": start_turn,
                                    "turn_end": end_turn,
                                    "calls": rel_idx - i + 1,
                                    "steps": step_r - step_gb,
                                    "turns": len(turn_keys),
                                    "used_program": used_prog,
                                }
                            )

        # 7. S-2: primary outcome per program call that touched the robot
        def grasp_no_contact_receipt(r_row: dict[str, Any]) -> bool:
            res = r_row.get("result") if isinstance(r_row.get("result"), dict) else {}
            if r_row.get("tool") != "grasp" or not res.get("executed"):
                return False
            r_args = r_row.get("args") if isinstance(r_row.get("args"), dict) else {}
            for arm in r_args.get("arms") or []:
                ar = (res.get("arms") or {}).get(arm) or {}
                c_val = ar.get("contact")
                if c_val is None and ar.get("opening_m") is not None:
                    c_val = float(ar["opening_m"]) > CONTACT_MIN_OPENING_M
                if c_val is False:
                    return True
            return False

        relay_source: OrderedDict[str, dict[str, Any]] = OrderedDict()
        for cid, rc_entry in relay_by_call.items():
            relay_source[cid] = rc_entry
        for cid, ix_list in origin_by_call.items():
            if cid not in relay_source and ix_list:
                relay_source[cid] = {"call_id": cid, "actions": len(ix_list), "refused": {}}

        s2_calls: list[dict[str, Any]] = []
        s2_counts: dict[str, int] = {k: 0 for k in S2_CLASSES}
        refusal_totals: dict[str, int] = {}
        for cid, rc_entry in relay_source.items():
            refused = {
                str(k): int(v)
                for k, v in (rc_entry.get("refused") or {}).items()
                if isinstance(v, (int, float))
            }
            actions_cnt = int(rc_entry.get("actions") or 0)
            if actions_cnt == 0 and not refused:
                continue
            att = att_by_call.get(cid) or {}
            ix_list = origin_by_call.get(cid, [])
            no_contact = any(grasp_no_contact_receipt(raw_receipts[i]) for i in ix_list)
            slip_gripwatch = any(
                isinstance(ar, dict) and ar.get("slip_suspected") is True
                for i in ix_list
                for ar in (
                    ((raw_receipts[i].get("result") or {}).get("arms") or {}).values()
                    if isinstance((raw_receipts[i].get("result") or {}).get("arms"), dict)
                    else ()
                )
            )
            slip = cid in slip_calls
            final_ref = next((c for c in FINAL_REFUSAL_CODES if c in refused), None)
            if final_ref is not None:
                primary = f"refused_{final_ref}"
            elif rc_entry.get("ended_episode"):
                primary = "ended_episode"
            elif (
                att.get("exit_class") in ("nonzero", "no_exit_code")
                or att.get("traceback")
                or att.get("tool_error")
            ):
                primary = "error"
            elif no_contact:
                primary = "grasp_no_contact"
            elif slip:
                primary = "slip"
            else:
                primary = "completed"

            s2_counts[primary] = s2_counts.get(primary, 0) + 1
            for r_code, r_cnt in refused.items():
                refusal_totals[r_code] = refusal_totals.get(r_code, 0) + r_cnt

            t_match = turn_by_call.get(cid)
            t_idx = t_match["index"] if t_match else None
            if t_match and isinstance(t_match.get("program"), dict):
                t_match["program"]["relay"]["primary_outcome"] = primary
                t_match["program"]["relay"]["grasp_no_contact"] = no_contact
                t_match["program"]["relay"]["slip"] = slip
                t_match["program"]["relay"]["slip_suspected"] = slip_gripwatch

            s2_calls.append(
                {
                    "call_id": cid,
                    "turn": t_idx,
                    "actions": actions_cnt,
                    "primary": primary,
                    "grasp_no_contact": no_contact,
                    "slip": slip,
                    "slip_suspected": slip_gripwatch,
                    "program_stopped": bool(rc_entry.get("program_stopped")),
                    "refused": refused,
                }
            )

        m5t_vals = [float(x["turns"]) for x in transports]
        m5c_vals = [float(x["calls"]) for x in transports]
        m5s_vals = [float(x["steps"]) for x in transports]
        exit_counts = {"exit0": 0, "nonzero": 0, "no_exit_code": 0, "unknown": 0}
        for a in attempts:
            ec_k = a["exit_class"] if a["exit_class"] in exit_counts else "unknown"
            exit_counts[ec_k] += 1

        return {
            "has_programs": bool(outer or origin_indices or s2_calls),
            "consistency": consistency,
            "origin_receipts": len(origin_indices),
            "program_actions_recorded": recorded,
            "inconsistent_calls": inconsistent_calls,
            "s0": {
                "attempts": len(attempts),
                "acted_calls": sum(1 for a in attempts if a["acted"]),
                "exit_counts": exit_counts,
                "traceback_calls": sum(1 for a in attempts if a["traceback"]),
                "timed_out_calls": sum(1 for a in attempts if a["timed_out"]),
                "runner_error_calls": sum(1 for a in attempts if a.get("runner_error")),
                "shipped_script_calls": sum(1 for a in attempts if a["shipped_script"]),
                "read_skill_md": bool(read_via_tool or read_via_shell),
                "read_skill_md_via_read_tool": read_via_tool,
                "read_skill_md_via_shell": read_via_shell,
                "calls": attempts,
            },
            "s1a": s1a,
            "s1b": s1b,
            "s2": {
                "total_acting_or_refused": len(s2_calls),
                "counts": {k: v for k, v in s2_counts.items() if v > 0},
                "refusal_codes": refusal_totals,
                "calls": s2_calls,
            },
            "s3": {
                "acted_calls": len(s3_all),
                "mean_actions": round(safe_mean(s3_all), 2) if s3_all else None,
                "median_actions": round(safe_median(s3_all), 2) if s3_all else None,
                "max_actions": int(max(s3_all)) if s3_all else None,
                "mean_physical_actions": round(safe_mean(s3_phys), 2) if s3_phys else None,
            },
            "m5t": {
                "has_rigid_truth": has_rigid_truth,
                "transports_n": len(transports),
                "program_transports_n": sum(1 for x in transports if x["used_program"]),
                "mean_turns": round(safe_mean(m5t_vals), 2) if m5t_vals else None,
                "median_turns": round(safe_median(m5t_vals), 2) if m5t_vals else None,
                "mean_calls": round(safe_mean(m5c_vals), 2) if m5c_vals else None,
                "mean_steps": round(safe_mean(m5s_vals), 1) if m5s_vals else None,
                "transports": transports,
            },
        }

    @staticmethod
    def _extract_skeleton(bodies: dict[str, Any]) -> dict[str, list[list[float]]]:
        if not bodies:
            return {}
        out: dict[str, list[list[float]]] = {}
        for robot_key, arm_name in (("/robot0/", "left"), ("/robot1/", "right")):
            pts: list[list[float]] = []
            for link in SKELETON_LINKS:
                b = bodies.get(robot_key + link)
                pos = b.get("pos") if isinstance(b, dict) else None
                if isinstance(pos, list) and len(pos) == 3:
                    pts.append(
                        [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)]
                    )
            if pts:
                out[arm_name] = pts
        return out

    @staticmethod
    def _build_step_entry(
        *,
        step_idx: int,
        obs: dict[str, Any],
        cmd_action: dict[str, Any] | None,
        skeleton: dict[str, Any],
        native_score: float,
    ) -> dict[str, Any]:
        bmeta = obs.get("backend_metadata") or {}
        roles = bmeta.get("artifact_roles") or {}
        views = {cam: roles.get(role) for cam, role in CAM_TO_ROLE.items()}

        env_cams = ((bmeta.get("environment") or {}).get("cameras")) or {}
        cameras = {}
        for cam, role in CAM_TO_ROLE.items():
            cinfo = env_cams.get(role)
            if isinstance(cinfo, dict) and "intrinsics" in cinfo and "extrinsics" in cinfo:
                cameras[cam] = {
                    "K": round_nested(cinfo["intrinsics"], 4),
                    "T": round_nested(cinfo["extrinsics"], 5),
                }

        state_arms = ((obs.get("state") or {}).get("arms")) or {}
        cmd_targets = ((cmd_action or {}).get("arguments") or {}).get("targets") or {}
        arms_out: dict[str, Any] = {}
        for arm in ("left", "right"):
            ainfo = state_arms.get(arm) or {}
            eef_pos = ainfo.get("end_effector_position_m")
            eef_quat = ainfo.get("end_effector_quaternion_xyzw")
            site_pos = compute_site_pos(eef_pos, eef_quat)
            grip_norm = float(ainfo.get("gripper_opening", 1.0))
            ct = cmd_targets.get(arm) or {}
            cmd_pos = ct.get("position")
            cmd_quat = ct.get("quaternion_xyzw")
            cmd_site = compute_site_pos(cmd_pos, cmd_quat) if cmd_pos else None
            arms_out[arm] = {
                "site_pos": site_pos,
                "eef_pos": round_nested(eef_pos, 4) if eef_pos else None,
                "eef_quat": round_nested(eef_quat, 4) if eef_quat else None,
                "opening_m": round(grip_norm * GRIPPER_MAX_OPENING_M, 4),
                "cmd_site_pos": cmd_site,
                "cmd_closed": ct.get("gripper_closed"),
            }

        return {
            "step": step_idx,
            "turn_index": 0,
            "views": views,
            "cameras": cameras,
            "arms": arms_out,
            "skeleton": skeleton,
            "score": round(native_score, 4),
        }

    @staticmethod
    def _compute_skill_stats(
        turns: list[dict[str, Any]],
        system_prompt: str = "",
        recipe_yaml: str = "",
    ) -> dict[str, Any]:
        mounted_map: OrderedDict[str, dict[str, str]] = OrderedDict()

        # 1. Parse ## Skills section and explicit skills/<name>/SKILL.md mentions in system_prompt
        if system_prompt:
            in_skills_sec = False
            for line in system_prompt.splitlines():
                stripped = line.strip()
                if stripped.startswith("## "):
                    in_skills_sec = stripped.lower().startswith("## skills")
                    continue
                if in_skills_sec:
                    m = SKILL_BULLET_RE.match(line)
                    if m:
                        sname = m.group(1)
                        mounted_map[sname] = {
                            "name": sname,
                            "description": m.group(3).strip(),
                            "path": f"skills/{m.group(2)}/SKILL.md",
                        }
                        continue
                for m in SKILL_MD_PATH_RE.finditer(line):
                    sname = m.group(1)
                    if sname not in mounted_map:
                        mounted_map[sname] = {
                            "name": sname,
                            "description": "",
                            "path": f"skills/{sname}/SKILL.md",
                        }

        # 2. Check recipe.yaml for skills enabled or explicit skill paths
        recipe_enabled = False
        if recipe_yaml:
            if RECIPE_SKILLS_ENABLED_RE.search(recipe_yaml) or RECIPE_SKILLS_DEFAULT_RE.search(
                recipe_yaml
            ):
                recipe_enabled = True
            for m in SKILL_MD_PATH_RE.finditer(recipe_yaml):
                sname = m.group(1)
                if sname not in mounted_map:
                    mounted_map[sname] = {
                        "name": sname,
                        "description": "",
                        "path": f"skills/{sname}/SKILL.md",
                    }

        # 3. Count per-skill doc_reads and script_runs across every tool call
        usage_map: OrderedDict[str, dict[str, Any]] = OrderedDict()

        def ensure_skill(sname: str) -> dict[str, Any]:
            if sname not in usage_map:
                info = mounted_map.get(sname) or {}
                usage_map[sname] = {
                    "name": sname,
                    "description": info.get("description", ""),
                    "mounted": sname in mounted_map,
                    "doc_reads": 0,
                    "script_runs": 0,
                    "read_turns": [],
                    "script_turns": [],
                }
            return usage_map[sname]

        for sname in mounted_map:
            ensure_skill(sname)

        for t in turns:
            tidx = t["index"]
            for tc in t.get("tool_calls") or []:
                tname = tc.get("name") or ""
                args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                if tname == "read":
                    target = str(
                        args.get("path") or args.get("file_path") or args.get("file") or ""
                    )
                    for m in SKILL_REF_RE.finditer(target):
                        entry = ensure_skill(m.group(1))
                        entry["doc_reads"] += 1
                        if tidx not in entry["read_turns"]:
                            entry["read_turns"].append(tidx)
                elif tname == "bash":
                    cmd = str(args.get("command") or "")
                    seen_read: set[str] = set()
                    seen_run: set[str] = set()
                    for m in SKILL_REF_RE.finditer(cmd):
                        sname = m.group(1)
                        rel = (m.group(2) or "").strip()
                        if rel == "SKILL.md" or rel.endswith("/SKILL.md"):
                            if sname not in seen_read:
                                seen_read.add(sname)
                                entry = ensure_skill(sname)
                                entry["doc_reads"] += 1
                                if tidx not in entry["read_turns"]:
                                    entry["read_turns"].append(tidx)
                        elif rel:
                            if sname not in seen_run:
                                seen_run.add(sname)
                                entry = ensure_skill(sname)
                                entry["script_runs"] += 1
                                if tidx not in entry["script_turns"]:
                                    entry["script_turns"].append(tidx)

        mounted_list = list(mounted_map.values())
        calls_list = []
        for entry in usage_map.values():
            calls_list.append(
                {
                    **entry,
                    "total_calls": entry["doc_reads"] + entry["script_runs"],
                }
            )
        enabled = bool(mounted_list or recipe_enabled or calls_list)
        if not enabled:
            return {
                "enabled": False,
                "mounted_count": 0,
                "mounted": [],
                "calls": [],
                "total_doc_reads": 0,
                "total_script_runs": 0,
            }
        return {
            "enabled": True,
            "mounted_count": len(mounted_list),
            "mounted": mounted_list,
            "calls": calls_list,
            "total_doc_reads": sum(c["doc_reads"] for c in calls_list),
            "total_script_runs": sum(c["script_runs"] for c in calls_list),
        }

    @classmethod
    def _compute_diagnostics(
        cls,
        turns: list[dict[str, Any]],
        steps: list[dict[str, Any]],
        *,
        declared_tools: list[str] | None = None,
        system_prompt: str = "",
        recipe_yaml: str = "",
        program_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raw_counts: dict[str, int] = {}
        relayed_counts: dict[str, int] = {}
        move_profiles = {
            "approach": {"calls": 0, "steps": 0},
            "precision": {"calls": 0, "steps": 0},
        }
        long_precision_turns: list[dict[str, Any]] = []
        locate_valid = 0
        locate_invalid = 0
        grasp_contact_true = 0
        grasp_contact_false = 0
        anomalies: list[dict[str, Any]] = []

        def record_robot_action(
            *,
            turn_idx: int,
            act_tool: str,
            act_args: dict[str, Any],
            act_rc: dict[str, Any],
            sb: int,
            sa: int,
            s_used: int,
            act_summary: str,
            sub_idx: int | None = None,
        ) -> None:
            nonlocal locate_valid, locate_invalid, grasp_contact_true, grasp_contact_false
            prefix = (
                f"Turn {turn_idx} · 子动作 #{sub_idx + 1}"
                if sub_idx is not None
                else f"Turn {turn_idx}"
            )
            if act_tool == "move":
                prof = act_args.get("profile", "approach")
                bucket = move_profiles.setdefault(prof, {"calls": 0, "steps": 0})
                bucket["calls"] += 1
                bucket["steps"] += s_used

                s0 = steps[max(0, min(sb, len(steps) - 1))]["arms"]
                s1 = steps[max(0, min(sa, len(steps) - 1))]["arms"]
                max_dist = 0.0
                for arm in ("left", "right"):
                    p0 = (s0.get(arm) or {}).get("site_pos")
                    p1 = (s1.get(arm) or {}).get("site_pos")
                    if p0 and p1:
                        d_m = math.sqrt(sum((p1[i] - p0[i]) ** 2 for i in range(3)))
                        max_dist = max(max_dist, d_m)
                if prof == "precision" and max_dist > 0.08 and s_used >= 10:
                    entry_lp: dict[str, Any] = {
                        "turn": turn_idx,
                        "dist_m": round(max_dist, 3),
                        "steps_used": s_used,
                    }
                    if sub_idx is not None:
                        entry_lp["sub_index"] = sub_idx
                    long_precision_turns.append(entry_lp)

                sr = act_rc.get("stop_reason")
                if sr in ("unreachable", "stalled"):
                    anomalies.append(
                        {
                            "turn": turn_idx,
                            "kind": sr,
                            "severity": "high" if sr == "unreachable" else "medium",
                            "label": f"{prefix}: move {sr} ({act_summary})",
                        }
                    )
                elif sr == "max_steps":
                    anomalies.append(
                        {
                            "turn": turn_idx,
                            "kind": "max_steps",
                            "severity": "low",
                            "label": f"{prefix}: move max_steps 截断 ({prof}, {s_used} 步)",
                        }
                    )
            elif act_tool == "locate":
                if "error" in act_rc:
                    anomalies.append(
                        {
                            "turn": turn_idx,
                            "kind": "stale_image",
                            "severity": "medium",
                            "label": f"{prefix}: locate 错误 — {str(act_rc.get('error'))[:60]}",
                        }
                    )
                else:
                    if cls._locate_receipt_valid(act_rc):
                        locate_valid += 1
                    else:
                        locate_invalid += 1
                    if act_rc.get("outline_error"):
                        anomalies.append(
                            {
                                "turn": turn_idx,
                                "kind": "outline_error",
                                "severity": "medium",
                                "label": (
                                    f"{prefix}: locate 轮廓估算失败 (outline_error) — "
                                    f"{str(act_rc.get('outline_error'))[:60]}"
                                ),
                            }
                        )
            elif act_tool == "grasp":
                arms_rc = act_rc.get("arms") or {}
                for arm in act_args.get("arms") or []:
                    c = (arms_rc.get(arm) or {}).get("contact")
                    op = (arms_rc.get(arm) or {}).get("opening_m")
                    if c is True:
                        grasp_contact_true += 1
                    elif c is False:
                        grasp_contact_false += 1
                        anomalies.append(
                            {
                                "turn": turn_idx,
                                "kind": "grasp_no_contact",
                                "severity": "high",
                                "label": f"{prefix}: grasp({arm}) contact=false (opening_m={op})",
                            }
                        )

            arms_any = act_rc.get("arms") if isinstance(act_rc.get("arms"), dict) else {}
            for arm_name, arm_info in arms_any.items():
                if isinstance(arm_info, dict) and arm_info.get("slip_suspected") is True:
                    anomalies.append(
                        {
                            "turn": turn_idx,
                            "kind": "slip_suspected",
                            "severity": "medium",
                            "label": (
                                f"{prefix}: {act_tool}({arm_name}) 检测到夹爪滑脱风险 "
                                "(slip_suspected=true)"
                            ),
                        }
                    )

        for t in turns:
            idx = t["index"]
            tool = t["primary_tool"]
            rc = t["receipt"]
            tcs = t["tool_calls"]
            args = tcs[0]["args"] if tcs and isinstance(tcs[0].get("args"), dict) else {}

            if tcs:
                for tc in tcs:
                    tc_name = tc.get("name") or "unknown"
                    raw_counts[tc_name] = raw_counts.get(tc_name, 0) + 1
            else:
                raw_counts["text_only"] = raw_counts.get("text_only", 0) + 1

            if tool == "text_only":
                anomalies.append(
                    {
                        "turn": idx,
                        "kind": "text_only_stop",
                        "severity": "high",
                        "label": f"Turn {idx}: 无工具纯文本输出（直接触发会话停止）",
                    }
                )
            elif tool in ("move", "locate", "grasp", "release", "observe", "wait"):
                record_robot_action(
                    turn_idx=idx,
                    act_tool=tool,
                    act_args=args,
                    act_rc=rc if isinstance(rc, dict) else {},
                    sb=t["step_before"],
                    sa=t["step_after"],
                    s_used=t["steps_used"],
                    act_summary=tcs[0]["summary"] if tcs else tool,
                )

            prog = t.get("program")
            if isinstance(prog, dict):
                sh = prog.get("shell") or {}
                rl = prog.get("relay") or {}
                if sh.get("runner_error"):
                    anomalies.append(
                        {
                            "turn": idx,
                            "kind": "runner_error",
                            "severity": "high",
                            "label": (
                                f"Turn {idx}: bash 沙箱执行故障 (runner_error) — "
                                f"{str(sh['runner_error'])[:80]}"
                            ),
                        }
                    )
                elif sh.get("exit_class") == "no_exit_code":
                    anomalies.append(
                        {
                            "turn": idx,
                            "kind": "no_exit_code",
                            "severity": "high",
                            "label": f"Turn {idx}: bash 进程异常丢失无退出码 (no_exit_code)",
                        }
                    )
                elif sh.get("exit_class") == "nonzero" or sh.get("traceback"):
                    anomalies.append(
                        {
                            "turn": idx,
                            "kind": "program_error",
                            "severity": "medium",
                            "label": (
                                f"Turn {idx}: {prog.get('tool') or 'bash'} 脚本报错 "
                                f"(exit={sh.get('exit_code')}, traceback={sh.get('traceback')})"
                            ),
                        }
                    )
                for ref_code, ref_cnt in (rl.get("refused") or {}).items():
                    anomalies.append(
                        {
                            "turn": idx,
                            "kind": f"relay_refused_{ref_code}",
                            "severity": "high" if ref_code in FINAL_REFUSAL_CODES else "medium",
                            "label": (
                                f"Turn {idx}: robot_relay 拒绝子动作 ({ref_code} ×{ref_cnt})"
                            ),
                        }
                    )
                if rl.get("consistent") is False:
                    anomalies.append(
                        {
                            "turn": idx,
                            "kind": "program_inconsistent",
                            "severity": "high",
                            "label": (
                                f"Turn {idx}: 程序动作计数不一致 "
                                f"(recorded={rl.get('program_actions_recorded')} vs "
                                f"receipts={rl.get('origin_receipts_count')})"
                            ),
                        }
                    )
                for sub in prog.get("sub_actions") or []:
                    s_name = sub.get("tool") or "unknown"
                    relayed_counts[s_name] = relayed_counts.get(s_name, 0) + 1
                    record_robot_action(
                        turn_idx=idx,
                        act_tool=s_name,
                        act_args=sub.get("args") if isinstance(sub.get("args"), dict) else {},
                        act_rc=sub.get("result") if isinstance(sub.get("result"), dict) else {},
                        sb=int(sub.get("step_before") or 0),
                        sa=int(sub.get("step_after") or 0),
                        s_used=int(sub.get("steps_used") or 0),
                        act_summary=str(sub.get("summary") or s_name),
                        sub_idx=int(sub.get("sub_index") or 0),
                    )

        declared_set = set(declared_tools or [])
        robot_names = list(ROBOT_TOOLS)
        for opt in OPTIONAL_ROBOT_TOOLS:
            if opt in declared_set or opt in raw_counts or opt in relayed_counts:
                robot_names.append(opt)
        general_names = list(GENERAL_TOOLS)
        known_names = set(robot_names) | set(general_names) | {"text_only"}
        extra_names = sorted(
            (declared_set | set(raw_counts.keys()) | set(relayed_counts.keys())) - known_names
        )
        other_names = ["text_only", *extra_names]

        robot_items = [
            {
                "name": n,
                "category": "robot",
                "count": raw_counts.get(n, 0),
                "relayed_count": relayed_counts.get(n, 0),
            }
            for n in robot_names
        ]
        general_items = [
            {
                "name": n,
                "category": "general",
                "count": raw_counts.get(n, 0),
                "relayed_count": relayed_counts.get(n, 0),
            }
            for n in general_names
        ]
        other_items = [
            {
                "name": n,
                "category": "special" if n == "text_only" else "other",
                "count": raw_counts.get(n, 0),
                "relayed_count": relayed_counts.get(n, 0),
            }
            for n in other_names
        ]
        all_items = [*robot_items, *general_items, *other_items]
        tool_counts = {item["name"]: item["count"] for item in all_items}
        tool_inventory = {
            "total_calls": sum(v for k, v in raw_counts.items() if k != "text_only"),
            "relayed_total": sum(relayed_counts.values()),
            "text_only_turns": raw_counts.get("text_only", 0),
            "move_profiles": move_profiles,
            "items": all_items,
            "groups": [
                {"id": "robot", "label": "机器人工具", "items": robot_items},
                {"id": "general", "label": "通用编程工具", "items": general_items},
                {"id": "other", "label": "其他 / 纯文本", "items": other_items},
            ],
        }
        skill_stats = cls._compute_skill_stats(
            turns, system_prompt=system_prompt, recipe_yaml=recipe_yaml
        )

        return {
            "tool_counts": tool_counts,
            "tool_inventory": tool_inventory,
            "skill_stats": skill_stats,
            "program_metrics": program_metrics,
            "move_profiles": move_profiles,
            "long_precision_count": len(long_precision_turns),
            "long_precision_steps": sum(x["steps_used"] for x in long_precision_turns),
            "long_precision_turns": long_precision_turns,
            "locate_valid": locate_valid,
            "locate_invalid": locate_invalid,
            "grasp_contact_true": grasp_contact_true,
            "grasp_contact_false": grasp_contact_false,
            "anomalies": anomalies,
        }


class InspectorHTTPHandler(BaseHTTPRequestHandler):
    catalog: TrajectoryCatalog
    web_dir: Path
    _jpeg_cache: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
    _jpeg_lock = threading.Lock()
    _jpeg_cache_max = 1500

    protocol_version = "HTTP/1.1"
    server_version = "RoboDojoInspector/1.2"

    def log_message(self, fmt: str, *args: Any) -> None:
        msg = fmt % args
        if "/api/artifact" in msg and " 200 " in msg:
            return
        print(f"[inspector] {self.address_string()} - {msg}", flush=True)

    def _send_json(self, data: Any, status: int = 200, *, head_only: bool = False) -> None:
        raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        accept_enc = self.headers.get("Accept-Encoding", "")
        use_gzip = "gzip" in accept_enc and len(raw) > 1024
        body = gzip.compress(raw, compresslevel=5) if use_gzip else raw
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _send_file(
        self,
        path: Path,
        content_type: str | None = None,
        immutable: bool = False,
        *,
        head_only: bool = False,
    ) -> None:
        if not path.is_file():
            self._send_json(
                {"error": f"file not found: {path.name}"}, status=404, head_only=head_only
            )
            return
        data = path.read_bytes()
        ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header(
            "Cache-Control",
            "public, max-age=86400, immutable"
            if immutable
            else "no-store, no-cache, must-revalidate",
        )
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def _send_bytes(
        self,
        data: bytes,
        content_type: str,
        immutable: bool = False,
        *,
        head_only: bool = False,
    ) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header(
            "Cache-Control",
            "public, max-age=86400, immutable"
            if immutable
            else "no-store, no-cache, must-revalidate",
        )
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def _encode_jpeg_cached(self, path: Path, quality: int) -> bytes | None:
        if _PILImage is None:
            return None
        st = path.stat()
        key = (str(path), st.st_mtime_ns, quality)
        with self._jpeg_lock:
            cached = self._jpeg_cache.get(key)
            if cached is not None:
                self._jpeg_cache.move_to_end(key)
                return cached
        with _PILImage.open(path) as im:
            rgb = im.convert("RGB") if im.mode != "RGB" else im
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality)
            jpeg_bytes = buf.getvalue()
        with self._jpeg_lock:
            self._jpeg_cache[key] = jpeg_bytes
            self._jpeg_cache.move_to_end(key)
            while len(self._jpeg_cache) > self._jpeg_cache_max:
                self._jpeg_cache.popitem(last=False)
        return jpeg_bytes

    def do_HEAD(self) -> None:
        self._handle_get_or_head(head_only=True)

    def do_GET(self) -> None:
        self._handle_get_or_head(head_only=False)

    def _handle_get_or_head(self, *, head_only: bool) -> None:
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if route in ("/", "/index.html"):
                return self._send_file(
                    self.web_dir / "index.html", "text/html; charset=utf-8", head_only=head_only
                )
            if route.startswith("/static/"):
                rel = route[len("/static/") :]
                target = (self.web_dir / rel).resolve()
                if not target.is_relative_to(self.web_dir.resolve()):
                    return self._send_json({"error": "forbidden"}, status=403, head_only=head_only)
                return self._send_file(target, head_only=head_only)
            if route == "/api/health":
                return self._send_json(
                    {"ok": True, "service": "robodojo-inspector"}, head_only=head_only
                )
            if route == "/api/catalog":
                return self._send_json(self.catalog.list_catalog(), head_only=head_only)
            if route == "/api/episode":
                ep_id = (qs.get("id") or [""])[0]
                if not ep_id:
                    return self._send_json({"error": "missing id"}, status=400, head_only=head_only)
                return self._send_json(self.catalog.get_episode_payload(ep_id), head_only=head_only)
            if route == "/api/turn_context":
                ep_id = (qs.get("id") or [""])[0]
                turn_idx = int((qs.get("turn") or ["0"])[0])
                return self._send_json(
                    self.catalog.get_turn_context(ep_id, turn_idx), head_only=head_only
                )
            if route == "/api/artifact":
                ep_id = (qs.get("id") or [""])[0]
                h = (qs.get("hash") or [""])[0]
                if not ep_id or not HEX64_RE.match(h):
                    return self._send_json(
                        {"error": "invalid artifact params"}, status=400, head_only=head_only
                    )
                ep_dir = self.catalog.get_episode_dir(ep_id)
                art_path = (ep_dir / "artifacts" / h[:2] / h).resolve()
                if not art_path.is_relative_to((ep_dir / "artifacts").resolve()):
                    return self._send_json({"error": "forbidden"}, status=403, head_only=head_only)
                fmt = (qs.get("fmt") or ["png"])[0].lower()
                if fmt in ("jpeg", "jpg") and art_path.is_file():
                    raw_q = (qs.get("q") or ["82"])[0]
                    try:
                        quality = max(40, min(95, int(raw_q)))
                    except ValueError:
                        quality = 82
                    jpeg_bytes = self._encode_jpeg_cached(art_path, quality)
                    if jpeg_bytes is not None:
                        return self._send_bytes(
                            jpeg_bytes, "image/jpeg", immutable=True, head_only=head_only
                        )
                return self._send_file(art_path, "image/png", immutable=True, head_only=head_only)

            self._send_json({"error": f"not found: {route}"}, status=404, head_only=head_only)
        except KeyError as exc:
            self._send_json({"error": str(exc)}, status=404, head_only=head_only)
        except (ValueError, FileNotFoundError) as exc:
            self._send_json({"error": str(exc)}, status=400, head_only=head_only)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self._send_json(
                {"error": f"{type(exc).__name__}: {exc}"}, status=500, head_only=head_only
            )

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/roots":
            return self._send_json({"error": "not found"}, status=404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 65536))
            body = json.loads(raw.decode("utf-8") or "{}")
            path_str = str(body.get("path", "")).strip()
            if not path_str:
                return self._send_json({"error": "请输入服务器上的目录路径"}, status=400)
            added = self.catalog.add_root(path_str)
            cat = self.catalog.list_catalog()
            return self._send_json({"added": str(added), "catalog": cat})
        except Exception as exc:
            return self._send_json({"error": str(exc)}, status=400)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    roots: list[str] | None = None,
    web_dir: Path | None = None,
) -> ReusableThreadingHTTPServer:
    resolved_web = web_dir or (Path(__file__).resolve().parent / "web")
    catalog = TrajectoryCatalog(roots or [])
    handler_cls = type(
        "BoundInspectorHTTPHandler",
        (InspectorHTTPHandler,),
        {"web_dir": resolved_web, "catalog": catalog},
    )
    return ReusableThreadingHTTPServer((host, port), handler_cls)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--roots",
        nargs="*",
        default=None,
        help=(
            "Initial trajectory directories to scan (read-only). "
            f"Falls back to ${ENV_ROOTS_VAR} (colon-separated) or empty."
        ),
    )
    args = parser.parse_args()

    roots = resolve_initial_roots(args.roots)
    server = create_server(host=args.host, port=args.port, roots=roots)
    cat = server.RequestHandlerClass.catalog.list_catalog()  # type: ignore[attr-defined]
    total_eps = sum(b["episode_count"] for b in cat["batches"])
    print(
        f"[inspector] Serving RoboDojo Harness Inspector on http://{args.host}:{args.port} "
        f"({len(cat['batches'])} batches, {total_eps} episodes indexed, READ-ONLY)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
