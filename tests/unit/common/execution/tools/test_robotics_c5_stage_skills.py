"""Unit and mock-robot tests for S2 (C5 stage skills packaged without a new toolset ID)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from alphaapollo.domains.robotics.skills import (
    SKILLS_ROOT,
    discover_skills,
    inline_skills,
    skill_files,
    skills_identity,
)
from alphaapollo.domains.robotics.tools import default_toolset as dt
from alphaapollo.workflows.setup.robotics import methods
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from tests.integration.examples.robotics.test_robodojo_default_toolset_recipes import _compose_v1
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared

SCRIPTS = SKILLS_ROOT / "c5_stage_skills/scripts"
FAKES = Path(__file__).with_name("skill_fakes")


def _run_script(tmp_path: Path, script: str, *argv: str, scenario: dict | None = None):
    log = tmp_path / "calls.jsonl"
    if log.exists():
        log.unlink()
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / script), *argv],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
        env={
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": str(FAKES),
            "PYTHONDONTWRITEBYTECODE": "1",
            "FAKE_ROBOT_SCENARIO": json.dumps(scenario or {}),
            "FAKE_ROBOT_LOG": str(log),
        },
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    lines = done.stdout.splitlines()
    assert len(lines) == 2 and done.stderr == "", (done.stdout, done.stderr)
    return done.returncode, lines[0], json.loads(lines[1]), calls


def test_c5_stage_skills_is_opt_in_and_packaged_cleanly():
    # Opt-in: absent from default discover_skills(), present when named.
    assert [name for name, _ in discover_skills()] == ["pick_and_place"]
    assert [name for name, _ in discover_skills(names=["c5_stage_skills"])] == ["c5_stage_skills"]
    files = skill_files(names=["c5_stage_skills"])
    assert sorted(files) == [
        "skills/c5_stage_skills/SKILL.md",
        "skills/c5_stage_skills/scripts/grasp_and_lift.py",
        "skills/c5_stage_skills/scripts/place_and_retreat.py",
        "skills/c5_stage_skills/scripts/return_home.py",
    ]
    inline = inline_skills(names=["c5_stage_skills"])
    assert len(inline) == 1
    assert "--object-height H --grasp-depth D" in inline[0][2]
    assert skills_identity(names=["c5_stage_skills"], mode="inline")["mode"] == "inline"


def test_grasp_and_lift_and_place_and_retreat_pass_height_and_clamp_thin_objects(tmp_path):
    rc, line, summary, calls = _run_script(
        tmp_path,
        "grasp_and_lift.py",
        "--arm",
        "left",
        "--pick",
        "-0.12",
        "0.05",
        "0.815",
        "--yaw",
        "1.57",
        "--grasp-depth",
        "0.02",
        scenario={"gripper_settles": True},
    )
    assert rc == 0 and line.startswith("held:")
    assert summary["result"] == "held"
    assert summary["object_height_m"] == 0.05
    assert summary["grasp_depth_m"] == 0.02
    assert len(calls) <= 32

    # place_and_retreat requires --object-height so it never silently crashes into the table.
    rc_bad, bad_line, bad_summary, bad_calls = _run_script(
        tmp_path,
        "place_and_retreat.py",
        "--arm",
        "left",
        "--place",
        "-0.20",
        "0.10",
        "0.80",
        "--yaw",
        "1.57",
        scenario={"holding": ["left"]},
    )
    assert rc_bad == 2 and bad_calls == []
    assert "object_height_m" in bad_summary["reason"] and bad_line.startswith("bad_argument:")

    # With explicit H=0.05, D=0.02: set_z = 0.80 + 0.05 - 0.02 = 0.83, descend target = 0.835.
    rc_ok, ok_line, ok_summary, ok_calls = _run_script(
        tmp_path,
        "place_and_retreat.py",
        "--arm",
        "left",
        "--place",
        "-0.20",
        "0.10",
        "0.80",
        "--yaw",
        "1.57",
        "--object-height",
        "0.05",
        "--grasp-depth",
        "0.02",
        scenario={"holding": ["left"], "gripper_settles": True},
    )
    assert rc_ok == 0 and ok_line.startswith("placed:")
    assert ok_summary["result"] == "placed"
    move_zs = [
        round(c["arguments"]["targets"][0]["pose"][2], 3)
        for c in ok_calls
        if c["tool"] == "move"
    ]
    assert move_zs[2] == 0.835

    # Thin object fix: H=0.01 < D=0.02 => clamped set_z = qz (0.80), descend = 0.805 (never < qz!).
    rc_thin, _, thin_summary, thin_calls = _run_script(
        tmp_path,
        "place_and_retreat.py",
        "--arm",
        "left",
        "--place",
        "-0.20",
        "0.10",
        "0.80",
        "--yaw",
        "1.57",
        "--object-height",
        "0.01",
        "--grasp-depth",
        "0.02",
        scenario={"holding": ["left"], "gripper_settles": True},
    )
    assert rc_thin == 0 and thin_summary["result"] == "placed"
    thin_zs = [
        round(c["arguments"]["targets"][0]["pose"][2], 3)
        for c in thin_calls
        if c["tool"] == "move"
    ]
    assert thin_zs[2] == 0.805


def test_return_home_moves_only_non_home_arms(tmp_path):
    rc, line, summary, calls = _run_script(
        tmp_path,
        "return_home.py",
        "--arms",
        "left",
        "right",
        "--open",
        scenario={"start_pose": {"left": [-0.15, -0.10, 0.85, 0.0, 1.57, 0.0]}},
    )
    assert rc == 0 and line.startswith("home:")
    assert summary["result"] == "home"
    stages = [s["stage"] for s in summary["stages"]]
    assert stages == ["open", "rise_left", "home_left"]
    assert len(calls) <= 32


def test_s2_c5_recipe_uses_p1_toolset_with_inline_c5_skills(prepared, monkeypatch, tmp_path):
    monkeypatch.setattr(methods, "PiFileTools", lambda node, package: None)
    raw = _compose_v1(monkeypatch, tmp_path, "robodojo_default_toolset_s2_c5_gpt.yaml")
    cfg = parse_robotics_run_config(raw)
    validate_composition_config(cfg)
    spec = methods._validate_agent_method_options(cfg)
    assert spec.toolset == dt.TOOLSET_V1_2_4_PROGRAMS_ID
    assert spec.workspace["skills"] == {"mode": "inline", "names": ["c5_stage_skills"]}
    assert dt.is_system_prompt(spec.toolset, spec.system_prompt)
    assert "### c5_stage_skills" in spec.system_prompt
    assert "--object-height H --grasp-depth D" in spec.system_prompt
