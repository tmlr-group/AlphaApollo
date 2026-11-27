"""Unit tests, token budget, task-leak checks, and mock-robot execution for S1 residual cards."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.robodojo_requirements import DETAIL_DESCRIPTION_SHA256
from alphaapollo.domains.robotics.skills import (
    SKILLS_ROOT,
    discover_skills,
    inline_skills,
    skill_files,
    skills_identity,
)
from alphaapollo.domains.robotics.skills.centered_grasp.scripts.grasp_geom import (
    TABLE_Z_M,
    grasp_frame,
    is_held,
)
from alphaapollo.domains.robotics.skills.precision_place.scripts.place_geom import place_poses
from alphaapollo.domains.robotics.tools import default_toolset as dt
from alphaapollo.workflows.setup.robotics import methods
from alphaapollo.workflows.setup.robotics.config import parse_robotics_run_config
from alphaapollo.workflows.setup.robotics.resources import validate_composition_config
from tests.integration.examples.robotics.test_robodojo_default_toolset_recipes import _compose_v1
from tests.integration.workflows.test_robodojo_evaluation import prepared as prepared

FAKES = Path(__file__).with_name("skill_fakes")
S1_ACTIVE_NAMES = ("centered_grasp",)
S1_ALL_CANDIDATE_NAMES = ("centered_grasp", "precision_place")


def _extract_snippet(skill_name: str) -> str:
    manual = (SKILLS_ROOT / skill_name / "SKILL.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)\n```", manual, flags=re.DOTALL)
    assert len(blocks) == 1, f"{skill_name} must contain exactly one python snippet"
    return blocks[0]


def _run_snippet(tmp_path: Path, code: str, *, scenario: dict | None = None):
    log = tmp_path / "calls.jsonl"
    if log.exists():
        log.unlink()
    skill_paths = os.pathsep.join(
        [
            str(FAKES),
            str(SKILLS_ROOT / "centered_grasp/scripts"),
            str(SKILLS_ROOT / "precision_place/scripts"),
        ]
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
        env={
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": skill_paths,
            "PYTHONDONTWRITEBYTECODE": "1",
            "FAKE_ROBOT_SCENARIO": json.dumps(scenario or {}),
            "FAKE_ROBOT_LOG": str(log),
        },
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return done, calls


# -- pure geometry helper unit tests -----------------------------------------


def test_grasp_frame_computes_centroid_narrow_yaw_and_table_floor():
    # Elongated rectangle along X (6 cm x 2 cm), height 4 cm above table.
    pts = [
        [-0.13, 0.04, TABLE_Z_M + 0.04],
        [-0.07, 0.04, TABLE_Z_M + 0.04],
        [-0.07, 0.06, TABLE_Z_M + 0.04],
        [-0.13, 0.06, TABLE_Z_M + 0.04],
    ]
    g = grasp_frame(pts)
    assert g["center"] == [-0.1, 0.05, round(TABLE_Z_M + 0.04, 4)]
    # Long axis along X -> yaw ~ 0 so fingers (local +y) close along Y (narrow side).
    assert abs(g["yaw"]) < 1e-3
    assert g["obj_h"] == 0.04
    assert g["depth"] == round(0.45 * 0.04, 4)
    assert g["grasp"][2] == round(TABLE_Z_M + 0.04 - g["depth"], 4)
    assert g["approach"][2] == round(TABLE_Z_M + 0.04 + 0.08, 4)
    assert g["lift"][2] == round(g["grasp"][2] + 0.05, 4)

    # Elongated along Y -> yaw ~ pi/2 so fingers close along X (narrow side).
    pts_y = [[0.10, -0.04, 0.805], [0.10, 0.04, 0.805]]
    gy = grasp_frame(pts_y)
    assert abs(abs(gy["yaw"]) - math.pi / 2) < 1e-3

    # Steep negative diagonal (~-74 deg) canonicalizes into wrist-reachable (-pi/4, 3*pi/4].
    pts_neg = [[0.090, -0.135, 0.788], [0.101, -0.173, 0.788]]
    gn = grasp_frame(pts_neg)
    assert -math.pi / 4 < gn["yaw"] <= 3 * math.pi / 4
    assert gn["yaw"] > 1.5

    # Very thin object (0.6 cm above table) clamps grasp_z to table_z + 0.004.
    thin = grasp_frame([0.0, 0.0, TABLE_Z_M + 0.006], yaw=0.5)
    assert thin["grasp"][2] == round(TABLE_Z_M + 0.004, 4)
    assert thin["yaw"] == 0.5
    assert is_held({"arms": {"left": {"opening_m": 0.02}}}, "left") is True
    assert is_held({"arms": {"left": {"opening_m": 0.002}}}, "left") is False


def test_place_poses_centers_support_compensates_offset_and_clamps_thin_objects():
    support_pts = [[-0.22, 0.08, 0.80], [-0.18, 0.12, 0.80]]
    p = place_poses(
        support_pts,
        obj_h=0.05,
        depth=0.02,
        yaw=1.57,
        xy_offset=(0.01, -0.005),
        cur_pose=[-0.10, 0.05, 0.85, 0.0, 1.5708, 0.0],
        park=[-0.28, -0.25, 0.95, 0.0, 1.5708, 0.0],
    )
    assert p["set"][:2] == [-0.21, 0.105]
    assert p["set"][2] == round(0.80 + 0.03 + 0.004, 4)
    assert p["above"][:2] == p["set"][:2]
    assert p["carry_up"][:2] == [-0.1, 0.05]
    assert p["carry_up"][2] == p["above"][2] == round(max(p["set"][2] + 0.08, 0.85 + 0.03), 4)
    assert p["depart"][:2] == p["set"][:2]
    assert p["depart"][2] == round(p["set"][2] + 0.08, 4)
    assert p["park"][:3] == [-0.28, -0.25, 0.95]

    # Keyword aliases cur= and xy_off= work identically.
    p_alias = place_poses(
        support_pts,
        0.05,
        0.02,
        1.57,
        cur=[-0.10, 0.05, 0.85, 0.0, 1.5708, 0.0],
        xy_off=(0.01, -0.005),
    )
    assert p_alias["set"] == p["set"]
    assert p_alias["carry_up"] == p["carry_up"]

    # Thin object (obj_h=0.01 < depth=0.02): never targets below support_z!
    thin = place_poses([0.0, 0.0, 0.80], obj_h=0.01, depth=0.02, yaw=0.0)
    assert "carry_up" not in thin and "park" not in thin
    assert thin["set"][2] == round(0.80 + 0.004, 4)


@pytest.mark.parametrize(
    "bad_pts",
    [[], "bad", [[1.0, 2.0]], [[float("nan"), 0.0, 0.8]]],
)
def test_helpers_reject_bad_inputs(bad_pts):
    with pytest.raises(ValueError):
        grasp_frame(bad_pts)
    with pytest.raises(ValueError):
        place_poses(bad_pts, obj_h=0.04, depth=0.02, yaw=0.0)


def test_helpers_reject_non_finite_or_invalid_options():
    pt = [0.0, 0.0, 0.80]
    for bad in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            grasp_frame(pt, yaw=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            grasp_frame(pt, clearance=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            place_poses(pt, obj_h=0.04, set_margin=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        place_poses(pt, obj_h=0.04, set_margin=-0.01)
    with pytest.raises(ValueError):
        place_poses(pt, obj_h=0.04, cur_pose="123")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        place_poses(pt, obj_h=0.04, cur_pose=[0.0, 0.0, float("nan")])
    with pytest.raises(ValueError):
        place_poses(pt, obj_h=0.04, park=[0.0, 0.0, True])  # type: ignore[list-item]


# -- card constraints: token budget, zero task leakage, opt-in isolation -----


def test_s1_cards_stay_within_400_tokens_and_contain_no_task_names():
    active = inline_skills(names=S1_ACTIVE_NAMES)
    assert [name for name, _, _ in active] == list(S1_ACTIVE_NAMES)
    combined_active = "\n\n".join(f"### {name}\n{body}" for name, _, body in active)
    # Active S1 inline payload strictly fits <= 400 tokens (~4 chars/token; also check words).
    assert len(combined_active) <= 1600, f"S1 active card too large: {len(combined_active)} chars"
    n_words = len(combined_active.split())
    assert n_words <= 300, f"S1 active card too verbose: {n_words} words"
    # Verify no task names from RoboDojo leak into any candidate card.
    all_entries = inline_skills(names=S1_ALL_CANDIDATE_NAMES)
    lowered = "\n\n".join(f"### {name}\n{body}" for name, _, body in all_entries).lower()
    for task_name in DETAIL_DESCRIPTION_SHA256:
        assert task_name.lower() not in lowered, task_name
        phrase = re.escape(task_name.lower().replace("_", " "))
        assert not re.search(rf"\b{phrase}\b", lowered), task_name
    # Opt-in: default discover_skills() still returns only pick_and_place.
    assert [name for name, _ in discover_skills()] == ["pick_and_place"]
    assert skills_identity(names=S1_ACTIVE_NAMES, mode="inline")["names"] == list(S1_ACTIVE_NAMES)
    assert len(skill_files(names=S1_ACTIVE_NAMES)) == 2
    assert len(skill_files(names=S1_ALL_CANDIDATE_NAMES)) == 4


# -- mock-robot execution of both card snippets (<= 32 actions, stops on fail) -


def test_card_a_snippet_runs_on_fake_robot_and_stops_on_failures(tmp_path):
    snippet = _extract_snippet("centered_grasp")
    assert 10 <= len(snippet.splitlines()) <= 15
    setup = "arm = 'left'\npts = [[-0.13, 0.04, 0.805], [-0.07, 0.06, 0.805]]\n"

    # Normal success: approach uses approach, descend & lift use precision.
    done, calls = _run_snippet(tmp_path, setup + snippet, scenario={"gripper_settles": True})
    assert done.returncode == 0 and done.stderr == ""
    assert done.stdout.strip().startswith("held 0.04")
    assert len(calls) == 5 <= 32
    move_profiles = [c["arguments"].get("profile") for c in calls if c["tool"] == "move"]
    assert move_profiles == ["approach", "precision", "precision"]

    # Failure 1: no_contact -> backs off and exits cleanly (rc=0 preserves bash exit-0 guard).
    done_nc, calls_nc = _run_snippet(
        tmp_path, setup + snippet, scenario={"grasp": {"1": "no_contact"}}
    )
    assert done_nc.returncode == 0 and "grasp_fail" in done_nc.stdout
    assert calls_nc[-2]["tool"] == "release" and calls_nc[-1]["tool"] == "move"
    assert len(calls_nc) <= 32

    # Failure 2: slip during lift -> backs off and stops immediately.
    done_sl, calls_sl = _run_snippet(tmp_path, setup + snippet, scenario={"move": {"3": "drop"}})
    assert done_sl.returncode == 0 and "grasp_fail" in done_sl.stdout
    assert calls_sl[-2]["tool"] == "release" and calls_sl[-1]["tool"] == "move"
    assert len(calls_sl) <= 32

    # Failure 3: descent stalled > 1.5 cm -> backs off to approach and stops without grasping.
    done_st, calls_st = _run_snippet(tmp_path, setup + snippet, scenario={"move": {"2": "stalled"}})
    assert done_st.returncode == 0 and "stop grasp stalled" in done_st.stdout
    assert "grasp" not in [c["tool"] for c in calls_st]
    assert [c["tool"] for c in calls_st] == ["observe", "move", "move", "move"]

    # Failure 4: approach unreachable -> stops immediately WITHOUT repeating failed approach pose.
    done_ap, calls_ap = _run_snippet(
        tmp_path, setup + snippet, scenario={"move": {"1": "unreachable"}}
    )
    assert done_ap.returncode == 0 and "stop approach unreachable" in done_ap.stdout
    assert [c["tool"] for c in calls_ap] == ["observe", "move"]

    # Initially closed gripper (holding): observe triggers release before approach.
    done_cl, calls_cl = _run_snippet(
        tmp_path, setup + snippet, scenario={"holding": ["left"], "gripper_settles": True}
    )
    assert done_cl.returncode == 0 and done_cl.stdout.strip().startswith("held 0.04")
    assert [c["tool"] for c in calls_cl] == ["observe", "release", "move", "move", "grasp", "move"]


def test_card_b_snippet_runs_on_fake_robot_and_stops_on_failures(tmp_path):
    snippet = _extract_snippet("precision_place")
    assert 10 <= len(snippet.splitlines()) <= 15
    setup = (
        "arm = 'left'\n"
        "pts = [[-0.22, 0.08, 0.80], [-0.18, 0.12, 0.80]]\n"
        "obj_h, depth, yaw = 0.05, 0.02, 1.57\n"
    )

    # Normal success (observe + carry_up, above, set[precision], release, depart = 6 calls <= 32).
    done, calls = _run_snippet(
        tmp_path, setup + snippet, scenario={"holding": ["left"], "gripper_settles": True}
    )
    assert done.returncode == 0 and done.stderr == ""
    assert len(calls) == 6 <= 32
    assert [c["tool"] for c in calls] == ["observe", "move", "move", "move", "release", "move"]
    move_profiles = [c["arguments"].get("profile") for c in calls if c["tool"] == "move"]
    assert move_profiles == ["approach", "approach", "precision", "approach"]

    # Failure 1: dropped during carry -> stops immediately without releasing.
    done_dr, calls_dr = _run_snippet(
        tmp_path, setup + snippet, scenario={"holding": ["left"], "move": {"2": "drop"}}
    )
    assert done_dr.returncode == 0 and "dropped above" in done_dr.stdout
    assert "release" not in [c["tool"] for c in calls_dr]

    # Failure 2: unreachable carry -> stops immediately.
    done_un, calls_un = _run_snippet(
        tmp_path, setup + snippet, scenario={"holding": ["left"], "move": {"1": "unreachable"}}
    )
    assert done_un.returncode == 0 and "stop carry_up unreachable" in done_un.stdout
    assert [c["tool"] for c in calls_un] == ["observe", "move"]


@pytest.mark.parametrize(
    "recipe,expected_names",
    [
        ("robodojo_default_toolset_s1_card_a_gpt.yaml", ["centered_grasp"]),
        ("robodojo_default_toolset_s1_gpt.yaml", ["centered_grasp"]),
    ],
)
def test_s1_recipes_use_p1_toolset_with_inline_cards(
    prepared, monkeypatch, tmp_path, recipe, expected_names
):
    monkeypatch.setattr(methods, "PiFileTools", lambda node, package: None)
    raw = _compose_v1(monkeypatch, tmp_path, recipe)
    cfg = parse_robotics_run_config(raw)
    validate_composition_config(cfg)
    spec = methods._validate_agent_method_options(cfg)
    assert spec.toolset == dt.TOOLSET_V1_2_4_PROGRAMS_ID
    assert spec.workspace["skills"] == {"mode": "inline", "names": expected_names}
    assert dt.is_system_prompt(spec.toolset, spec.system_prompt)
    for name in expected_names:
        assert f"### {name}" in spec.system_prompt
