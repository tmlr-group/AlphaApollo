"""Read-only disk loaders for episode JSON, native worker, and workspace-archive files."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .kinematics import extract_rigid_positions, extract_skeleton


@dataclass(frozen=True)
class NativeArtifacts:
    eval_data: dict[str, Any]
    case_data: dict[str, Any]
    init_skeleton: dict[str, Any]
    init_rigid: dict[str, list[float]]
    step_skeletons: list[dict[str, Any]]
    step_rigids: list[dict[str, list[float]]]
    step_scores: list[float]


@dataclass(frozen=True)
class WorkspaceArtifacts:
    context_md: str
    raw_receipts: list[dict[str, Any]]
    recipe_yaml: str
    source_txt: str


@dataclass(frozen=True)
class RoboticsExecutionIndex:
    rob_exec: dict[str, Any]
    exec_turns_raw: list[Any] | None
    exec_turn_by_call: dict[str, dict[str, Any]]
    shell_by_call: dict[str, dict[str, Any]]
    relay_by_call: dict[str, dict[str, Any]]


def load_episode_json(ep_dir: Path) -> dict[str, Any]:
    ep_json = next((ep_dir / "run" / "episodes").glob("*/episode.json"), None)
    if ep_json is None:
        raise FileNotFoundError(f"episode.json not found: {ep_dir}")
    return json.loads(ep_json.read_text(encoding="utf-8"))


def load_native_artifacts(ep_dir: Path) -> NativeArtifacts:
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
                init_skeleton = extract_skeleton(bodies0)
                init_rigid = extract_rigid_positions(bodies0)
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
                        step_skeletons.append(extract_skeleton(bodies_i))
                        step_rigids.append(extract_rigid_positions(bodies_i))
                        sc = row.get("score")
                        step_scores.append(float(sc) if isinstance(sc, (int, float)) else 0.0)
            except Exception:
                pass
    if not init_rigid and step_rigids:
        init_rigid = step_rigids[0]
    return NativeArtifacts(
        eval_data=eval_data,
        case_data=case_data,
        init_skeleton=init_skeleton,
        init_rigid=init_rigid,
        step_skeletons=step_skeletons,
        step_rigids=step_rigids,
        step_scores=step_scores,
    )


def load_workspace_artifacts(ep_dir: Path) -> WorkspaceArtifacts:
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
    return WorkspaceArtifacts(
        context_md=context_md,
        raw_receipts=raw_receipts,
        recipe_yaml=recipe_yaml,
        source_txt=source_txt,
    )


def index_robotics_execution(agent_evidence: dict[str, Any]) -> RoboticsExecutionIndex:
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
    return RoboticsExecutionIndex(
        rob_exec=rob_exec,
        exec_turns_raw=exec_turns_raw,
        exec_turn_by_call=exec_turn_by_call,
        shell_by_call=shell_by_call,
        relay_by_call=relay_by_call,
    )
