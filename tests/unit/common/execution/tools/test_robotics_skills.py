"""RoboDojo skills: discovery, identity, and the pick_and_place script on a fake robot.

The script runs as it does in the episode container (``python <script> ...``) with
``skill_fakes/robot.py`` standing in for the ``robot`` module. This checks the
sequence, its checks and its stops; it says nothing about a simulator.
"""

import ast
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.skills import (
    SKILLS_ROOT,
    discover_skills,
    skill_files,
    skills_identity,
)
from alphaapollo.tool_execution.tools.readonly import MAX_FILE_BYTES, MAX_FILES, MAX_TOTAL_BYTES

SCRIPT = SKILLS_ROOT / "pick_and_place/scripts/pick_place.py"
FAKES = Path(__file__).with_name("skill_fakes")
STAGES = (
    "open",
    "approach_pick",
    "descend_pick",
    "grasp",
    "lift",
    "carry",
    "descend_place",
    "release",
    "retreat",
)
# The carry is two moves: straight up, then across.
PLACED = [*STAGES[:6], "carry", *STAGES[6:]]
ARGS = tuple("--arm left --pick -0.12 0.05 0.79 --place -0.20 0.10 0.80 --yaw 1.57".split())


def _skill(root, name, description="Does one thing. Use it when needed.", scripts=("run.py",)):
    directory = root / name
    (directory / "scripts").mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n# {name}\n", encoding="utf-8"
    )
    for script in scripts:
        (directory / "scripts" / script).write_text("print('ok')\n", encoding="utf-8")
    return directory


# -- discovery and listing ---------------------------------------------------


def test_shipped_skills_are_listed_with_one_line_descriptions():
    skills = discover_skills()
    assert [name for name, _ in skills] == ["pick_and_place"]
    for name, description in skills:
        assert "\n" not in description and 20 < len(description) <= 300
        assert (SKILLS_ROOT / name / "SKILL.md").is_file()


def test_shipped_skill_files_fit_the_workspace_snapshot():
    files = skill_files()
    assert sorted(files) == [
        "skills/pick_and_place/SKILL.md",
        "skills/pick_and_place/scripts/pick_place.py",
    ]
    # One slot is taken by robokit/README.md.
    assert len(files) < MAX_FILES
    sizes = [len(text.encode("utf-8")) for text in files.values()]
    assert max(sizes) <= MAX_FILE_BYTES and sum(sizes) < MAX_TOTAL_BYTES - 16384


def test_skill_files_ship_as_package_data():
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    pyproject = Path(__file__).parents[5] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text())["tool"]["setuptools"]["package-data"]
    patterns = data["alphaapollo.domains.robotics.skills"]
    for name in skill_files():
        relative = Path(name).relative_to("skills")
        assert any(relative.match(pattern) for pattern in patterns), name


def test_discovery_lists_skill_directories_sorted_and_ships_only_manual_and_scripts(tmp_path):
    _skill(tmp_path, "waypoints", "Move through waypoints.", scripts=("b.py", "a.py"))
    _skill(tmp_path, "hold-check", "Check a grasp.")
    (tmp_path / "waypoints/scripts/__pycache__").mkdir()
    (tmp_path / "waypoints/scripts/__pycache__/a.cpython-311.pyc").write_bytes(b"\x00")
    (tmp_path / "waypoints/notes.txt").write_text("not shipped")
    (tmp_path / "not_a_skill").mkdir()
    (tmp_path / "__init__.py").write_text("")
    assert discover_skills(tmp_path) == [
        ("hold-check", "Check a grasp."),
        ("waypoints", "Move through waypoints."),
    ]
    assert list(skill_files(tmp_path)) == [
        "skills/hold-check/SKILL.md",
        "skills/hold-check/scripts/run.py",
        "skills/waypoints/SKILL.md",
        "skills/waypoints/scripts/a.py",
        "skills/waypoints/scripts/b.py",
    ]
    assert discover_skills(tmp_path / "not_a_skill") == []


@pytest.mark.parametrize(
    "manual,message",
    [
        ("# no frontmatter\n", "frontmatter block"),
        ("---\nname: demo\ndescription: x\n", "frontmatter block"),
        ("---\nname: other\ndescription: x\n---\n", "name must equal the directory name"),
        ("---\nname: demo\n---\n", "description must be one line"),
        ("---\nname: demo\ndescription:\n---\n", "description must be one line"),
        ("---\nname: demo\nname: demo\ndescription: x\n---\n", "one 'key: value' per line"),
        ("---\nname: demo\ndescription: x\n  continued\n---\n", "one 'key: value' per line"),
    ],
)
def test_discovery_rejects_a_malformed_manual(tmp_path, manual, message):
    _skill(tmp_path, "demo")
    (tmp_path / "demo/SKILL.md").write_text(manual, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        discover_skills(tmp_path)


def test_discovery_rejects_a_name_outside_the_allowed_characters(tmp_path):
    _skill(tmp_path, "Pick Place")
    with pytest.raises(ValueError, match="lowercase letters"):
        discover_skills(tmp_path)


# -- identity ----------------------------------------------------------------


def test_identity_changes_with_any_shipped_file_and_only_then(tmp_path):
    skill = _skill(tmp_path, "demo")
    first = skills_identity(tmp_path)
    assert first["names"] == ["demo"] and re.fullmatch(r"[0-9a-f]{64}", first["sha256"])
    assert skills_identity(tmp_path) == first
    (skill / "notes.txt").write_text("not shipped")
    assert skills_identity(tmp_path) == first

    seen = {first["sha256"]}
    (skill / "scripts/run.py").write_text("print('changed')\n")
    seen.add(skills_identity(tmp_path)["sha256"])
    manual = skill / "SKILL.md"
    manual.write_text(manual.read_text() + "\nOne more line.\n")
    seen.add(skills_identity(tmp_path)["sha256"])
    (skill / "scripts/extra.py").write_text("print('new')\n")
    seen.add(skills_identity(tmp_path)["sha256"])
    _skill(tmp_path, "second")
    second = skills_identity(tmp_path)
    seen.add(second["sha256"])
    assert len(seen) == 5 and second["names"] == ["demo", "second"]


def test_shipped_identity_is_the_digest_of_the_shipped_files():
    identity = skills_identity()
    assert identity["names"] == ["pick_and_place"]
    assert identity == skills_identity(SKILLS_ROOT)


# -- the pick_and_place skill: static contract --------------------------------


def test_script_uses_only_the_robot_module_and_the_standard_library():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
            if node.module == "robot":
                assert {alias.name for alias in node.names} <= {
                    "observe",
                    "locate",
                    "move",
                    "grasp",
                    "release",
                    "wait",
                }
    assert imported == {"__future__", "argparse", "json", "math", "sys", "robot"}


def test_manual_documents_every_flag_stage_and_summary_field():
    manual = (SKILLS_ROOT / "pick_and_place/SKILL.md").read_text(encoding="utf-8")
    script = SCRIPT.read_text(encoding="utf-8")
    flags = set(re.findall(r'add_argument\(\s*"(--[a-z-]+)"', script))
    assert len(flags) == 10
    for word in (*flags, *STAGES, "contact_at_grasp", "steps_used", "steps_remaining"):
        assert word in manual, word
    assert "python skills/pick_and_place/scripts/pick_place.py" in manual


def test_script_matches_the_merged_macro_constants():
    from alphaapollo.domains.robotics.tools import default_toolset as toolset

    names = {}
    for node in ast.parse(SCRIPT.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            names[node.targets[0].id] = node.value.value
    assert names == {
        "TABLE_Z_M": toolset.TABLE_HEIGHT_M,
        "CLEARANCE_M": 0.10,
        "GRASP_DEPTH_M": 0.02,
        "MAX_GRASP_DEPTH_M": 0.08,
        "LIFT_M": 0.05,
        "MOVE_CALLS": 3,
        "MIN_HELD_OPENING_M": toolset.CONTACT_MIN_OPENING_M,
        "DESCEND_TOLERANCE_M": 0.015,
    }


# -- the pick_and_place skill on the fake robot -------------------------------


def _run(tmp_path, *argv, scenario=None, command=None):
    log = tmp_path / "calls.jsonl"
    done = subprocess.run(
        [sys.executable, *(command or [str(SCRIPT)]), *argv],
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
    return done, calls


def _result(done):
    """(first line, summary) of a run that printed its two lines and nothing else."""

    lines = done.stdout.splitlines()
    assert len(lines) == 2 and done.stderr == "", (done.stdout, done.stderr)
    summary = json.loads(lines[1])
    assert lines[1] == json.dumps(summary, sort_keys=True, separators=(",", ":"))
    return lines[0], summary


def _stages(summary):
    return [stage["stage"] for stage in summary["stages"]]


def _targets(calls):
    """(tool, z, profile) of every call, z rounded to the millimetre."""

    out = []
    for call in calls:
        if call["tool"] == "move":
            pose = call["arguments"]["targets"][0]["pose"]
            out.append(("move", round(pose[2], 3), call["arguments"]["profile"]))
        else:
            out.append((call["tool"], None, None))
    return out


def _nothing_after_the_end(calls):
    ended = [call["result"]["steps_remaining"] == 0 for call in calls]
    assert ended == [False] * (len(calls) - 1) + [True]


def test_success_runs_every_stage_once_and_reports_placed(tmp_path):
    done, calls = _run(tmp_path, *ARGS)
    line, summary = _result(done)
    assert done.returncode == 0 and line.startswith("placed: ")
    assert summary["result"] == "placed" and "reason" not in summary
    assert _stages(summary) == PLACED
    assert all(stage["stop_reason"] in ("reached", "completed") for stage in summary["stages"])
    assert summary["contact_at_grasp"] is True
    # grasp 0.02 below the pick point; the object (0.025 high) is set on the place surface.
    assert _targets(calls) == [
        ("release", None, None),
        ("move", 0.89, "approach"),
        ("move", 0.77, "precision"),
        ("grasp", None, None),
        ("move", 0.82, "precision"),
        ("move", 0.92, "approach"),
        ("move", 0.92, "approach"),
        ("move", 0.81, "precision"),
        ("release", None, None),
        ("move", 0.905, "approach"),
    ]
    poses = [c["arguments"]["targets"][0]["pose"] for c in calls if c["tool"] == "move"]
    assert all(pose[3:] == [0.0, math.pi / 2, 1.57] for pose in poses)
    assert [pose[:2] for pose in poses] == [[-0.12, 0.05]] * 4 + [[-0.2, 0.1]] * 3
    assert all(c["arguments"].get("arms", ["left"]) == ["left"] for c in calls)
    assert summary["steps_used"] == sum(c["result"]["steps_used"] for c in calls)
    assert summary["steps_used"] == sum(stage["steps"] for stage in summary["stages"])
    assert summary["steps_remaining"] == 800 - summary["steps_used"]
    assert summary["seconds_remaining"] == 5000.0
    assert summary["arm"] == {"pose": [-0.2, 0.1, 0.905, 0.0, 1.571, 1.57], "opening_m": 0.088}


def test_json_arguments_and_optional_flags_reach_the_same_calls(tmp_path):
    flags = (*ARGS, "--place-yaw", "0.3", "--grasp-depth", "0.03", "--object-height", "0.06")
    flags += ("--clearance", "0.15", "--lift", "0.03")
    by_flags, calls = _run(tmp_path, *flags)
    (tmp_path / "calls.jsonl").unlink()
    payload = {
        "arm": "left",
        "pick": [-0.12, 0.05, 0.79],
        "place": [-0.20, 0.10, 0.80],
        "yaw": 1.57,
        "place_yaw": 0.3,
        "grasp_depth_m": 0.03,
        "object_height_m": 0.06,
        "clearance_m": 0.15,
        "lift_m": 0.03,
    }
    by_json, json_calls = _run(tmp_path, "--json", json.dumps(payload))
    assert by_flags.returncode == by_json.returncode == 0
    assert by_flags.stdout == by_json.stdout
    assert [c["arguments"] for c in calls] == [c["arguments"] for c in json_calls]
    # set height 0.80 + 0.06 - 0.03 = 0.83; carry max(0.76 + 0.03, 0.83) + 0.15.
    assert [z for tool, z, _ in _targets(calls) if tool == "move"] == [
        0.94,
        0.76,
        0.79,
        0.98,
        0.98,
        0.835,
        0.98,
    ]
    yaws = [c["arguments"]["targets"][0]["pose"][5] for c in calls if c["tool"] == "move"]
    assert yaws == [1.57] * 4 + [0.3] * 3
    # A flag given together with --json wins.
    (tmp_path / "calls.jsonl").unlink()
    _, mixed = _run(tmp_path, "--json", json.dumps(payload), "--arm", "right")
    assert mixed[0]["arguments"] == {"arms": ["right"]}


def test_no_contact_grasp_opens_rises_and_stops(tmp_path):
    done, calls = _run(tmp_path, *ARGS, scenario={"grasp": {"1": "no_contact"}})
    line, summary = _result(done)
    assert done.returncode == 1
    assert line == "stopped at grasp: no contact: the fingers closed on nothing"
    assert summary["result"] == "grasp" and summary["contact_at_grasp"] is False
    assert _stages(summary) == PLACED[:4] + ["recover_open", "recover_rise"]
    assert _targets(calls)[4:] == [("release", None, None), ("move", 0.89, "approach")]
    assert summary["arm"]["opening_m"] == 0.088 and summary["arm"]["pose"][2] == 0.89


def test_a_gripper_that_settles_before_its_last_step_is_a_finished_call(tmp_path):
    # From v1.2.1 a grasp or release ends "settled" once the fingers stop moving.
    done, calls = _run(tmp_path, *ARGS, scenario={"gripper_settles": True})
    line, summary = _result(done)
    assert done.returncode == 0 and line.startswith("placed: ")
    assert summary["result"] == "placed" and summary["contact_at_grasp"] is True
    assert _stages(summary) == PLACED
    grippers = [
        stage for stage in summary["stages"] if stage["stage"] in ("open", "grasp", "release")
    ]
    assert [stage["stop_reason"] for stage in grippers] == ["settled"] * 3


def test_grasp_that_did_not_finish_closing_is_not_read_as_contact(tmp_path):
    done, calls = _run(tmp_path, *ARGS, scenario={"grasp": {"1": "timeout"}})
    line, summary = _result(done)
    assert done.returncode == 1 and summary["result"] == "grasp"
    assert "did not finish closing (timeout)" in line and "contact_at_grasp" not in summary
    assert _stages(summary)[-2:] == ["recover_open", "recover_rise"]


def test_slip_during_the_lift_opens_rises_and_stops(tmp_path):
    done, calls = _run(tmp_path, *ARGS, scenario={"move": {"3": "drop"}})
    line, summary = _result(done)
    assert done.returncode == 1
    assert line == "stopped at lift: the object slipped out during the lift"
    assert summary["contact_at_grasp"] is True
    assert _stages(summary) == PLACED[:5] + ["recover_open", "recover_rise"]


@pytest.mark.parametrize("leg,moves", [("4", 4), ("5", 5)])
def test_object_dropped_during_the_carry_stops_without_placing(tmp_path, leg, moves):
    done, calls = _run(tmp_path, *ARGS, scenario={"move": {leg: "drop"}})
    line, summary = _result(done)
    assert done.returncode == 1
    assert line == "stopped at carry: the object slipped out during the carry"
    assert summary["result"] == "carry" and summary["contact_at_grasp"] is True
    # Nothing after the carry move that lost the object: no descent, release or retreat.
    assert [c["tool"] for c in calls].count("move") == moves
    assert calls[-1]["tool"] == "move" and _stages(summary)[-1] == "carry"
    assert [c["tool"] for c in calls].count("release") == 1
    assert summary["arm"]["opening_m"] == 0.0


def test_object_lost_on_the_last_descent_is_reported_before_the_release(tmp_path):
    done, calls = _run(tmp_path, *ARGS, scenario={"move": {"6": "drop"}})
    line, summary = _result(done)
    assert line == "stopped at descend_place: the object slipped out before the release"
    assert done.returncode == 1 and calls[-1]["tool"] == "move"


@pytest.mark.parametrize(
    "move,stage,calls_made,held",
    [("1", "approach_pick", 2, None), ("5", "carry", 7, 0.03), ("7", "retreat", 10, None)],
)
def test_unreachable_stops_at_that_stage_and_repeats_nothing(
    tmp_path, move, stage, calls_made, held
):
    done, calls = _run(tmp_path, *ARGS, scenario={"move": {move: "unreachable"}})
    line, summary = _result(done)
    assert done.returncode == 1 and summary["result"] == stage
    assert line.startswith(f"stopped at {stage}: unreachable: no joint solution for the left arm")
    assert len(calls) == calls_made and calls[-1]["result"]["stop_reason"] == "unreachable"
    assert summary["stages"][-1] == {"stage": stage, "stop_reason": "unreachable", "steps": 0}
    if held is not None:
        # Stopped while carrying: the gripper stays closed on the object.
        assert summary["arm"]["opening_m"] == held


def test_unreachable_lift_keeps_the_gripper_closed(tmp_path):
    done, calls = _run(tmp_path, *ARGS, scenario={"move": {"3": "unreachable"}})
    line, summary = _result(done)
    assert summary["result"] == "lift" and line.startswith("stopped at lift: unreachable")
    assert calls[-1]["tool"] == "move" and summary["arm"]["opening_m"] == 0.03


def test_stalled_approach_stops_without_pushing_on(tmp_path):
    done, calls = _run(tmp_path, *ARGS, scenario={"move": {"1": "stalled"}})
    line, summary = _result(done)
    assert done.returncode == 1 and line == "stopped at approach_pick: stalled"
    assert len(calls) == 2 and _stages(summary) == ["open", "approach_pick"]


def test_descent_stalled_far_from_the_grasp_height_backs_off(tmp_path):
    done, calls = _run(tmp_path, *ARGS, scenario={"move": {"2": "stalled"}})
    line, summary = _result(done)
    assert done.returncode == 1 and line == "stopped at descend_pick: stalled"
    assert "grasp" not in [c["tool"] for c in calls] and "contact_at_grasp" not in summary
    assert _stages(summary) == PLACED[:3] + ["recover_open", "recover_rise"]
    # It rises from where it stalled, not back through the pick point.
    assert _targets(calls)[-1] == ("move", 0.89, "approach")


def test_descent_stalled_within_tolerance_still_grasps(tmp_path):
    scenario = {"move": {"2": "stalled"}, "stall_error_m": 0.012}
    done, calls = _run(tmp_path, *ARGS, scenario=scenario)
    line, summary = _result(done)
    assert done.returncode == 0 and summary["result"] == "placed"
    assert summary["stages"][2] == {"stage": "descend_pick", "stop_reason": "stalled", "steps": 17}


def test_stall_on_the_place_surface_still_releases(tmp_path):
    done, calls = _run(tmp_path, *ARGS, scenario={"move": {"6": "stalled"}})
    line, summary = _result(done)
    assert done.returncode == 0 and summary["result"] == "placed"
    assert summary["stages"][7]["stop_reason"] == "stalled"


def test_move_cut_at_max_steps_is_continued_at_most_three_times(tmp_path):
    done, calls = _run(tmp_path, *ARGS, scenario={"move": {"1": "max_steps"}})
    line, summary = _result(done)
    assert done.returncode == 0 and summary["result"] == "placed"
    assert [c["tool"] for c in calls[:4]] == ["release", "move", "move", "move"]
    assert calls[1]["arguments"] == calls[2]["arguments"]
    assert summary["stages"][1]["steps"] == sum(c["result"]["steps_used"] for c in calls[1:3])

    (tmp_path / "calls.jsonl").unlink()
    scenario = {"move": {"1": "max_steps", "2": "max_steps", "3": "max_steps"}}
    done, calls = _run(tmp_path, *ARGS, scenario=scenario)
    line, summary = _result(done)
    assert done.returncode == 1 and line == "stopped at approach_pick: max_steps"
    assert [c["tool"] for c in calls] == ["release", "move", "move", "move"]


@pytest.mark.parametrize(
    "budget,stage",
    [
        (4, "open"),
        (10, "open"),
        (15, "approach_pick"),
        (21, "approach_pick"),
        (30, "descend_pick"),
        (33, "descend_pick"),
        (38, "grasp"),
        (43, "grasp"),
        (45, "lift"),
        (48, "lift"),
        (50, "carry"),
        (51, "carry"),
        (53, "carry"),
        (54, "carry"),
        (60, "descend_place"),
        (65, "descend_place"),
        (70, "release"),
        (75, "release"),
        (77, "retreat"),
    ],
)
def test_episode_end_stops_at_once_and_sends_nothing_more(tmp_path, budget, stage):
    done, calls = _run(tmp_path, *ARGS, scenario={"steps_remaining": budget})
    line, summary = _result(done)
    assert done.returncode == 1 and line == f"stopped at {stage}: episode_ended"
    assert summary["result"] == stage and summary["reason"] == "episode_ended"
    assert _stages(summary)[-1] == stage and "recover_open" not in _stages(summary)
    _nothing_after_the_end(calls)
    assert summary["steps_used"] == budget and summary["steps_remaining"] == 0


@pytest.mark.parametrize("quiet", ["flag", "steps"])
@pytest.mark.parametrize(
    "budget,stage",
    [
        (10, "approach_pick"),
        (21, "descend_pick"),
        (33, "descend_pick"),
        (43, "grasp"),
        (48, "lift"),
        (51, "carry"),
        (54, "descend_place"),
        (65, "descend_place"),
        (75, "retreat"),
    ],
)
def test_episode_end_reported_beside_a_finished_call_is_still_the_end(
    tmp_path, quiet, budget, stage
):
    """The call that used the last step finished normally; only the flag or the
    remaining-step count says that the episode is over (for example the task was
    achieved on that step). The next call must not be sent, and no recovery either."""

    scenario = {"steps_remaining": budget, "quiet_end": quiet}
    done, calls = _run(tmp_path, *ARGS, scenario=scenario)
    line, summary = _result(done)
    assert calls[-1]["result"]["stop_reason"] in ("reached", "completed")
    assert done.returncode == 1 and line == f"stopped at {stage}: episode_ended"
    assert "recover_open" not in _stages(summary)
    _nothing_after_the_end(calls)
    assert summary["steps_used"] == budget and summary["steps_remaining"] == 0


@pytest.mark.parametrize(
    "scenario,stage,calls_made",
    [
        ({"move": {"1": "done"}}, "descend_pick", 2),
        ({"move": {"2": "done"}}, "descend_pick", 3),
        ({"grasp": {"1": "done"}}, "grasp", 4),
        ({"move": {"3": "done"}}, "lift", 5),
        ({"move": {"5": "done"}}, "descend_place", 7),
        ({"move": {"6": "done"}}, "descend_place", 8),
    ],
)
def test_task_achieved_in_the_middle_stops_without_recovery(tmp_path, scenario, stage, calls_made):
    done, calls = _run(tmp_path, *ARGS, scenario=scenario)
    line, summary = _result(done)
    assert done.returncode == 1 and line == f"stopped at {stage}: episode_ended"
    assert len(calls) == calls_made and calls[-1]["result"]["episode_ended"] is True
    assert calls[-1]["result"]["stop_reason"] in ("reached", "completed")
    assert "recover_open" not in _stages(summary) and summary["steps_remaining"] > 0


def test_task_achieved_on_the_retreat_is_placed(tmp_path):
    done, calls = _run(tmp_path, *ARGS, scenario={"move": {"7": "done"}})
    line, summary = _result(done)
    assert done.returncode == 0 and summary["result"] == "placed" and len(calls) == 10


@pytest.mark.parametrize("quiet", ["flag", "steps"])
def test_sequence_that_finishes_on_the_last_step_is_placed(tmp_path, quiet):
    done, calls = _run(tmp_path, *ARGS, scenario={"steps_remaining": 78, "quiet_end": quiet})
    line, summary = _result(done)
    assert done.returncode == 0 and summary["result"] == "placed" and len(calls) == 10


def test_episode_that_ends_on_the_last_step_of_the_retreat_is_not_called_placed(tmp_path):
    # 78 steps is exactly what the whole sequence needs on the fake.
    done, calls = _run(tmp_path, *ARGS, scenario={"steps_remaining": 78})
    line, summary = _result(done)
    assert len(calls) == 10 and summary["steps_used"] == 78
    assert done.returncode == 1 and line == "stopped at retreat: episode_ended"


def test_failure_of_the_robot_entry_is_reported_with_its_stage(tmp_path):
    done, calls = _run(tmp_path, *ARGS, scenario={"move": {"1": "raise"}})
    line, summary = _result(done)
    assert done.returncode == 1
    assert line == "stopped at approach_pick: ConnectionError: robot entry is not reachable"
    assert summary["stages"][-1]["stop_reason"] == "error" and len(calls) == 1

    (tmp_path / "calls.jsonl").unlink()
    done, calls = _run(tmp_path, *ARGS, scenario={"move": {"2": "refused"}})
    line, summary = _result(done)
    assert line == "stopped at descend_pick: bad_argument: scripted"
    assert summary["stages"][2]["stop_reason"] == "refused"
    assert _stages(summary)[-2:] == ["recover_open", "recover_rise"]


@pytest.mark.parametrize(
    "argv,message",
    [
        (ARGS[2:], "missing ['arm']"),
        (ARGS[:-2], "missing ['yaw']"),
        ((*ARGS[:2], "--pick", "nan", "0.05", "0.79", *ARGS[6:]), "pick must be three numbers"),
        ((*ARGS[:-1], "7"), "yaw = 7.0 must be a number from -6.28319 to 6.28319"),
        ((*ARGS, "--place-yaw", "inf"), "place_yaw = inf must be a number"),
        ((*ARGS, "--grasp-depth", "0.2"), "grasp_depth_m = 0.2 must be a number from 0 to 0.08"),
        ((*ARGS, "--object-height", "0"), "object_height_m = 0.0 must be a number"),
        ((*ARGS, "--clearance", "0.5"), "clearance_m = 0.5 must be a number from 0.02 to 0.3"),
        ((*ARGS, "--lift", "0"), "lift_m = 0.0 must be a number from 0.01 to 0.1"),
        (("--json", "[1, 2]"), "--json must be one JSON object"),
        (("--json", "{not json"), "Expecting property name"),
        (("--json", '{"arm": "left", "pick": [0, 0], "place": [0, 0, 1], "yaw": 0}'), "pick must"),
        (("--json", '{"arm": "both", "pick": [0, 0, 1], "place": [0, 0, 1], "yaw": 0}'), "arm"),
        (("--json", '{"arm": true, "pick": [0, 0, 1], "place": [0, 0, 1], "yaw": "1"}'), "arm"),
        ((*ARGS, "--json", '{"object": "cup"}'), "unexpected keyword argument 'object'"),
    ],
)
def test_bad_arguments_are_refused_before_anything_moves(tmp_path, argv, message):
    done, calls = _run(tmp_path, *argv)
    line, summary = _result(done)
    assert done.returncode == 2 and calls == []
    assert line.startswith("bad_argument: ") and line.endswith(" Nothing moved.")
    assert message in summary["reason"]
    assert summary["result"] == "bad_argument" and summary["steps_used"] == 0


def test_manual_example_places_several_objects_and_stops_at_the_first_failure(tmp_path):
    manual = (SKILLS_ROOT / "pick_and_place/SKILL.md").read_text(encoding="utf-8")
    example = manual.split("```python\n")[1].split("```")[0]
    # Supply the measured points required by the example from this test's scene.
    observations = {
        "first_pick_point": [-0.12, 0.05, 0.79],
        "first_place_point": [-0.20, 0.10, 0.80],
        "first_yaw": 1.57,
        "second_pick_point": [-0.05, 0.12, 0.79],
        "second_place_point": [-0.20, 0.18, 0.80],
        "second_yaw": 0.0,
    }
    example = (
        "\n".join(f"{key} = {value!r}" for key, value in observations.items()) + "\n" + example
    )
    example = example.replace("/workspace/skills", str(SKILLS_ROOT))
    assert str(SKILLS_ROOT) in example
    done, calls = _run(tmp_path, command=["-c", example], scenario={"grasp": {"2": "no_contact"}})
    assert done.returncode == 0 and done.stderr == ""
    lines = done.stdout.splitlines()
    assert len(lines) == 2
    assert lines[0].endswith("placed ")
    assert lines[1].endswith("grasp no contact: the fingers closed on nothing")
    assert [c["tool"] for c in calls].count("grasp") == 2
