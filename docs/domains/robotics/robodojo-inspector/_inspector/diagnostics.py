"""Episode diagnostics, tool call inventory, anomaly detection, and skill usage stats."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any

from .actions import locate_receipt_valid
from .constants import (
    FINAL_REFUSAL_CODES,
    GENERAL_TOOLS,
    OPTIONAL_ROBOT_TOOLS,
    RECIPE_SKILLS_DEFAULT_RE,
    RECIPE_SKILLS_ENABLED_RE,
    ROBOT_TOOLS,
    SKILL_BULLET_RE,
    SKILL_MD_PATH_RE,
    SKILL_REF_RE,
)


def compute_skill_stats(
    turns: list[dict[str, Any]],
    system_prompt: str = "",
    recipe_yaml: str = "",
) -> dict[str, Any]:
    """Compute mounted skills and per-skill SKILL.md reads / script runs."""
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
                target = str(args.get("path") or args.get("file_path") or args.get("file") or "")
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


def compute_diagnostics(
    turns: list[dict[str, Any]],
    steps: list[dict[str, Any]],
    *,
    declared_tools: list[str] | None = None,
    system_prompt: str = "",
    recipe_yaml: str = "",
    program_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute tool inventory, move profiles, grasp/locate outcomes, and anomaly list."""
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
            f"Turn {turn_idx} · Sub-action #{sub_idx + 1}"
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
                        "label": f"{prefix}: move max_steps truncated ({prof}, {s_used} steps)",
                    }
                )
        elif act_tool == "locate":
            if "error" in act_rc:
                anomalies.append(
                    {
                        "turn": turn_idx,
                        "kind": "stale_image",
                        "severity": "medium",
                        "label": f"{prefix}: locate error — {str(act_rc.get('error'))[:60]}",
                    }
                )
            else:
                if locate_receipt_valid(act_rc):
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
                                f"{prefix}: locate outline estimation failed (outline_error) — "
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
                            f"{prefix}: {act_tool}({arm_name}) gripper slip suspected "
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
                    "label": f"Turn {idx}: text-only output without tool call (stops session)",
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
                            f"Turn {idx}: bash sandbox runner error (runner_error) — "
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
                        "label": f"Turn {idx}: bash exited without exit code (no_exit_code)",
                    }
                )
            elif sh.get("exit_class") == "nonzero" or sh.get("traceback"):
                anomalies.append(
                    {
                        "turn": idx,
                        "kind": "program_error",
                        "severity": "medium",
                        "label": (
                            f"Turn {idx}: {prog.get('tool') or 'bash'} script error "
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
                            f"Turn {idx}: robot_relay refused sub-action ({ref_code} ×{ref_cnt})"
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
                            f"Turn {idx}: program action count mismatch "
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
            {"id": "robot", "label": "Robot Tools", "items": robot_items},
            {"id": "general", "label": "General Coding Tools", "items": general_items},
            {"id": "other", "label": "Other / Text-Only", "items": other_items},
        ],
    }
    skill_stats = compute_skill_stats(turns, system_prompt=system_prompt, recipe_yaml=recipe_yaml)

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
