"""Thread-safe read-only trajectory catalog, root discovery, and mtime-aware LRU cache."""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .actions import build_locate_overlay, is_action_warn, locate_receipt_valid
from .constants import make_ep_id, natural_key
from .diagnostics import compute_diagnostics, compute_skill_stats
from .episode_parser import parse_episode
from .kinematics import build_step_entry, extract_rigid_positions, extract_skeleton
from .program_metrics import compute_program_metrics
from .turn_context import build_turn_context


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
            raise FileNotFoundError(f"Path not found: {raw_path}")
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
            raise KeyError(f"Episode ID not found: {ep_id}")
        return ep

    @staticmethod
    def _episode_stamp(ep_dir: Path) -> tuple[int, int]:
        ep_json = next((ep_dir / "run" / "episodes").glob("*/episode.json"), None)
        if ep_json is None:
            raise FileNotFoundError(f"episode.json not found: {ep_dir}")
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
        return build_turn_context(ep_id=ep_id, ep_dir=ep_dir, turn_idx=turn_idx, parsed=parsed)

    @staticmethod
    def _parse_episode(ep_id: str, ep_dir: Path) -> dict[str, Any]:
        return parse_episode(ep_id, ep_dir)

    _extract_rigid_positions = staticmethod(extract_rigid_positions)
    _locate_receipt_valid = staticmethod(locate_receipt_valid)
    _is_action_warn = staticmethod(is_action_warn)
    _build_locate_overlay = staticmethod(build_locate_overlay)
    _compute_program_metrics = staticmethod(compute_program_metrics)
    _extract_skeleton = staticmethod(extract_skeleton)
    _build_step_entry = staticmethod(build_step_entry)
    _compute_skill_stats = staticmethod(compute_skill_stats)
    _compute_diagnostics = staticmethod(compute_diagnostics)
