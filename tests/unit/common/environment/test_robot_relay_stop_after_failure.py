"""robot_cli.stop_after_failure: a program stops after its first failed grasp or move.

Same rig as test_robot_relay.py (real program, real module, real socket, no Podman).
The fake scene holds an object between the left fingers only: a left grasp has
contact, a right grasp has none; a move with reach error is unreachable.
"""

import functools
import json

import pytest

from alphaapollo.domains.robotics.environment import robot_relay
from alphaapollo.domains.robotics.environment.robot_relay import RobotRelay, _failed_action
from tests.unit.common.environment import test_robot_relay as base

STOP = "program stopped after a failed grasp or move; look at the images and measure again"


@pytest.fixture
def rigs(tmp_path, monkeypatch):
    made = []

    def make(name="a", stop_after_failure=True, **options):
        monkeypatch.setattr(
            base, "RobotRelay", functools.partial(RobotRelay, stop_after_failure=stop_after_failure)
        )
        (tmp_path / name).mkdir()
        made.append(base.Rig(tmp_path / name, monkeypatch, **options))
        return made[-1]

    yield make
    for rig in made:
        rig.close()


# Prints each result's tool and outcome; reports how the program ended.
PROGRAM = """
import json
import robot
steps = {steps}
done = []
try:
    for tool, arguments in steps:
        r = robot.call(tool, **arguments)
        right = r.get("arms", {{}}).get("right", {{}})
        done.append([tool, r.get("stop_reason"), right.get("contact")])
except robot.RobotStop as stop:
    print(json.dumps({{"done": done, "stop": [stop.reason, str(stop)]}}))
    raise
print(json.dumps({{"done": done, "stop": None}}))
"""

OPEN = ("release", {"arms": ["right"]})
WAIT = ("wait", {"steps": 1})
MISS = ("grasp", {"arms": ["right"]})
HOLD = ("grasp", {"arms": ["left"]})


# The target does not matter here: the fake reach error decides whether it is reachable.
MOVE = ("move", {"targets": [{"arm": "right", "pose": [0.2, 0.3, 0.2, 0, 0, 0]}]})


def _run(rig, steps):
    rig.bash(PROGRAM.format(steps=json.dumps(steps)))
    output = rig.outputs[-1]
    return json.loads(output.stdout.splitlines()[-1]), output


def test_a_grasp_without_contact_allows_two_recovery_actions_then_stops(rigs):
    rig = rigs()
    lift = ("move", {"targets": [{"arm": "right", "pose": [0.2, 0.3, 0.25, 0, 0, 0]}]})
    report, output = _run(rig, [MISS, OPEN, lift, OPEN, WAIT])
    assert [row[0] for row in report["done"]] == ["grasp", "release", "move"]
    assert report["done"][0][2] is False
    assert report["stop"] == ["stopped_after_failure", STOP]
    assert output.returncode == 1 and STOP in output.stderr
    row = rig.env.execution_evidence["robot_relay"]["calls"][0]
    assert row["actions"] == 3 and row["refused"] == {"stopped_after_failure": 1}
    assert rig.env.execution_evidence["robot_relay"]["stop_after_failure"] is True


def test_after_a_failure_only_release_and_move_are_admitted(rigs):
    rig = rigs()
    report, _ = _run(rig, [MISS, WAIT])
    assert [row[0] for row in report["done"]] == ["grasp"]
    assert report["stop"][0] == "stopped_after_failure"
    report, _ = _run(rig, [MISS, ("observe", {})])
    assert report["stop"][0] == "stopped_after_failure"
    report, _ = _run(rig, [MISS, MISS])
    assert [row[0] for row in report["done"]] == ["grasp"]


def test_an_unreachable_move_stops_the_program(rigs):
    rig = rigs()
    rig.rpc.reach_error = 0.2
    report, output = _run(rig, [MOVE, OPEN, OPEN, OPEN])
    assert report["done"][0] == ["move", "unreachable", None]
    assert [row[0] for row in report["done"]] == ["move", "release", "release"]
    assert report["stop"][0] == "stopped_after_failure" and output.returncode == 1


def test_the_next_bash_call_starts_without_the_failure(rigs):
    rig = rigs()
    _run(rig, [MISS, WAIT])
    report, output = _run(rig, [WAIT, HOLD, WAIT])
    assert [row[0] for row in report["done"]] == ["wait", "grasp", "wait"]
    assert report["stop"] is None and output.returncode == 0


def test_a_program_without_failures_runs_to_its_end(rigs):
    rig = rigs()
    report, output = _run(rig, [OPEN, HOLD, WAIT, WAIT])
    assert len(report["done"]) == 4 and report["stop"] is None and output.returncode == 0


def test_off_by_default_a_program_continues_after_a_failure(rigs):
    rig = rigs(stop_after_failure=False)
    report, output = _run(rig, [MISS, WAIT, MISS, WAIT, WAIT])
    assert len(report["done"]) == 5 and report["stop"] is None and output.returncode == 0
    assert "stop_after_failure" not in rig.env.execution_evidence["robot_relay"]
    assert RobotRelay.__init__.__kwdefaults__["stop_after_failure"] is False


def test_a_lingering_program_is_stopped_after_the_refusal(rigs):
    rig = rigs(stoppable=True)
    transition = rig.bash(
        "import time\nfrom robot import RobotStop, grasp, wait\n"
        "try:\n    grasp(arms=['right'])\n    wait(steps=1)\n"
        "except RobotStop:\n    print('stopped', flush=True)\ntime.sleep(30)\n"
    )
    assert rig.outputs[0].stdout.split() == ["stopped"] and rig.outputs[0].returncode == -9
    assert len(rig.stops) == 1
    base.assert_stopped_program_result(rig, transition)
    assert rig.env.state is base.EnvironmentState.ACTIVE
    base.assert_workspace_still_serves(rig)


@pytest.mark.parametrize(
    ("tool", "result", "failed"),
    [
        ("grasp", {"arms": {"left": {"contact": False}}}, True),
        ("grasp", {"arms": {"left": {"contact": True}, "right": {"contact": False}}}, True),
        ("grasp", {"arms": {"left": {"contact": True}}}, False),
        ("grasp", {"stop_reason": "episode_ended"}, False),
        ("move", {"stop_reason": "stalled"}, True),  # no error reported: counted
        (
            "move",
            {
                "stop_reason": "stalled",
                "arms": {"left": {"pose_reached": False, "position_error_m": 0.015}},
            },
            False,
        ),
        (
            "move",
            {
                "stop_reason": "stalled",
                "arms": {
                    "left": {"pose_reached": False, "position_error_m": 0.004},
                    "right": {"pose": [0] * 6},
                },
            },
            False,
        ),
        (
            "move",
            {
                "stop_reason": "stalled",
                "arms": {"left": {"pose_reached": False, "position_error_m": 0.016}},
            },
            True,
        ),
        (
            "move",
            {
                "stop_reason": "stalled",
                "arms": {
                    "left": {"pose_reached": False, "position_error_m": 0.01},
                    "right": {"pose_reached": False, "position_error_m": 0.03},
                },
            },
            True,
        ),
        (
            "move",
            {
                "stop_reason": "stalled",
                "arms": {"left": {"pose_reached": False, "position_error_m": None}},
            },
            True,
        ),
        ("move", {"stop_reason": "unreachable"}, True),
        ("move", {"stop_reason": "reached"}, False),
        ("move", {"stop_reason": "max_steps"}, False),
        ("release", {"stop_reason": "stalled"}, False),
        ("locate", {"arms": {"left": {"contact": False}}}, False),
    ],
)
def test_what_counts_as_a_failure(tool, result, failed):
    assert _failed_action(tool, result) is failed


def test_the_stall_tolerance_is_the_pick_and_place_skills():
    import ast
    from pathlib import Path

    robotics = Path(robot_relay.__file__).parents[1]
    script = robotics / "skills/pick_and_place/scripts/pick_place.py"
    values = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(script.read_text()).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "DESCEND_TOLERANCE_M"
    }
    assert values == {"DESCEND_TOLERANCE_M": robot_relay.STALL_TOLERANCE_M}
    # The prompt, README and help text state the same distance.
    from alphaapollo.domains.robotics.tools import default_toolset as dt
    from alphaapollo.tool_execution.tools.episode_workspace import ROBOT_STOP_GUIDE

    distance = f"{robot_relay.STALL_TOLERANCE_M * 100:g} cm"
    assert distance == "1.5 cm"
    assert f"stalled more than {distance} from" in " ".join(ROBOT_STOP_GUIDE.split())
    assert (
        f"stalled more than {distance} from"
        in " ".join(dt.system_prompt(dt.DEFAULT_TOOLSET_ID).split())
    )


def test_help_and_readme_state_the_rule_only_when_it_is_on(rigs):
    from alphaapollo.tool_execution.tools import episode_workspace as ew

    on, off = rigs("on"), rigs("off", stop_after_failure=False)
    help_text = {}
    for name, rig in (("on", on), ("off", off)):
        rig.bash("import robot\nprint(robot.__doc__)")
        help_text[name] = rig.outputs[-1].stdout
    rule = " ".join(ew.ROBOT_STOP_GUIDE.split())
    assert rule in " ".join(help_text["on"].split())
    assert "stalled more than" not in help_text["off"]
    assert help_text["on"].replace(ew.ROBOT_STOP_GUIDE.strip() + "\n\n", "") == help_text["off"]
    assert not (off.relay.mounts[base.CONTAINER_MODULE_DIR] / "rules.txt").exists()
    plain = ew.workspace_readme(robot_cli=True)
    assert ew.workspace_readme(robot_cli=True, robot_stop=True) == plain + ew.ROBOT_STOP_GUIDE
    assert ew.workspace_readme(robot_stop=True) == ew.workspace_readme()


def test_the_option_is_a_boolean():
    with pytest.raises(ValueError, match="stop_after_failure must be a boolean"):
        RobotRelay(stop_after_failure=1)
    assert "stopped_after_failure" in robot_relay._FINAL_REFUSALS
