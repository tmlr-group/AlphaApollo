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
    rig.bash(
        "import time\nfrom robot import RobotStop, grasp, wait\n"
        "try:\n    grasp(arms=['right'])\n    wait(steps=1)\n"
        "except RobotStop:\n    print('stopped', flush=True)\ntime.sleep(30)\n"
    )
    assert rig.outputs[0].stdout.split() == ["stopped"] and rig.outputs[0].returncode == -9
    assert len(rig.stops) == 1


@pytest.mark.parametrize(
    ("tool", "result", "failed"),
    [
        ("grasp", {"arms": {"left": {"contact": False}}}, True),
        ("grasp", {"arms": {"left": {"contact": True}, "right": {"contact": False}}}, True),
        ("grasp", {"arms": {"left": {"contact": True}}}, False),
        ("grasp", {"stop_reason": "episode_ended"}, False),
        ("move", {"stop_reason": "stalled"}, True),
        ("move", {"stop_reason": "unreachable"}, True),
        ("move", {"stop_reason": "reached"}, False),
        ("move", {"stop_reason": "max_steps"}, False),
        ("release", {"stop_reason": "stalled"}, False),
        ("locate", {"arms": {"left": {"contact": False}}}, False),
    ],
)
def test_what_counts_as_a_failure(tool, result, failed):
    assert _failed_action(tool, result) is failed


def test_the_option_is_a_boolean():
    with pytest.raises(ValueError, match="stop_after_failure must be a boolean"):
        RobotRelay(stop_after_failure=1)
    assert "stopped_after_failure" in robot_relay._FINAL_REFUSALS
