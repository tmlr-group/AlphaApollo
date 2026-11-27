"""robodojo_default_v1_2_1: v1.1 with execution changes M1, M2, G1, L1 and v1.2's text B."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.domains.robotics.runtime import BackendRobotEpisode, EpisodeResetContext
from alphaapollo.domains.robotics.runtime.backends.robodojo import RoboDojoBackend
from alphaapollo.domains.robotics.runtime.locate_geometry import _ray, project_point
from alphaapollo.domains.robotics.tools import default_toolset as dt
from alphaapollo.tool_execution.workspace import ArtifactStore
from tests.unit.common.execution.robotics.test_robodojo_backend import task
from tests.unit.common.execution.tools.test_default_toolset import (
    SKILLS,
    GripperRPC,
    _calibration,
    _png,
    call,
)

V1_2_1 = dt.TOOLSET_V1_2_1_ID


@pytest.fixture(params=[False, True], ids=["v1_1", "v1_2_1"])
def rig(request, tmp_path):
    rpc = GripperRPC()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "artifacts"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    behavior = dt.toolset_behavior(V1_2_1 if request.param else dt.TOOLSET_V1_1_ID)
    tools = dt.DefaultToolset(episode, behavior=behavior)
    yield rpc, episode, tools, request.param
    episode.close()


def test_v1_2_1_ids_grants_and_behaviour():
    assert dt.V1_2_1_TOOLSET_IDS == (
        "robodojo_default_v1_2_1",
        "robodojo_default_v1_2_2",
        "robodojo_default_v1_2_3",
        "robodojo_default_v1_2_4",
        "robodojo_default_v1_2_4_gripwatch",
        "robodojo_default_v1_2_4_time_pace",
        "robodojo_default_v1_2_4_programs",
        "robodojo_default_v1_2_4_programs_forced",
        "robodojo_default_v1_2_4_programs_vla",
        "robodojo_default_v1_2_4_programs_single_view",
        "robodojo_default_v1_2_4_programs_single_view_vla",
        "robodojo_general_v1_2_4",
    )
    assert V1_2_1 in dt.TOOLSET_IDS
    assert V1_2_1 in dt.V1_FAMILY_TOOLSET_IDS
    assert V1_2_1 in dt.PROGRAM_STOP_TOOLSET_IDS
    assert V1_2_1 not in dt.V1_1_PROMPT_TOOLSET_IDS
    assert V1_2_1 not in dt.SINGLE_VIEW_TOOLSET_IDS
    assert dt.TOOL_IDS_BY_TOOLSET[V1_2_1] == dt.TOOL_IDS
    assert dt.REQUIRED_TOOL_IDS_BY_TOOLSET[V1_2_1] == ()
    # The default is P1 on v1.2.4; every toolset outside v1.2.1's family keeps v1.1's execution.
    assert dt.DEFAULT_TOOLSET_ID == dt.TOOLSET_V1_2_4_PROGRAMS_ID
    assert dt.toolset_behavior(V1_2_1) == dt.ToolBehavior(True, True, True, True)
    for toolset in dt.TOOLSET_IDS:
        if toolset not in dt.V1_2_1_TOOLSET_IDS:
            assert dt.toolset_behavior(toolset) == dt.ToolBehavior()
    assert dt.toolset_identity(V1_2_1)["version"] == "v1.2.1"


def test_v1_2_1_changes_four_descriptions_and_no_schema():
    v1, new = dt.SPECS_BY_TOOLSET[dt.TOOLSET_V1_1_ID], dt.SPECS_BY_TOOLSET[V1_2_1]
    assert list(new) == list(v1)
    changed = {tool for tool in v1 if v1[tool] != new[tool]}
    assert changed == {"locate", "move", "grasp", "release"}
    for tool in changed:
        assert new[tool].parameters == v1[tool].parameters
        assert new[tool].source == v1[tool].source
    move = new["move"].description
    assert "slowing" not in v1["move"].description
    assert f"1 to {dt.MOVE_DISTANCE_MAX_STEPS}" in move and "plus 6" in move
    assert "0.03 m and 0.15 rad" in move and "arrives within 0.005 m" in move
    assert dt._CONTACT_V1_2 in new["grasp"].description
    assert '"settled"' in new["grasp"].description and '"settled"' in new["release"].description
    assert "corrected is true" in new["locate"].description
    assert "0.01 m at the point" in new["locate"].description


@pytest.mark.parametrize("general_tools", [True, False])
@pytest.mark.parametrize("skills", [None, SKILLS])
def test_v1_2_1_prompt_is_v1_1_with_the_new_pick_steps(skills, general_tools):
    if skills and not general_tools:
        pytest.skip("skills need the general tools")
    v1_1 = dt.system_prompt(dt.TOOLSET_V1_1_ID, general_tools=general_tools, skills=skills)
    new = dt.system_prompt(V1_2_1, general_tools=general_tools, skills=skills)
    assert new == v1_1.replace(dt._V1_PICK, dt._V1_2_1_PICK) != v1_1
    assert dt.is_system_prompt(V1_2_1, new)
    pick = new[new.index("## Pick") : new.index("## Recover")]
    assert "profile" not in pick  # no profile advice (v1.2's A is not kept)
    assert "the images show the object between the fingers" in pick  # v1.2's B


def test_move_budget_follows_distance_and_turn():
    approach, precision = dt.PROFILES["approach"], dt.PROFILES["precision"]
    # 0.30 m: 7 approach steps to the 0.03 m zone, then 3 precision steps.
    assert dt.move_budget([(0.30, 0.0)], approach, slowdown=True) == 3 * 10 + 6
    assert dt.move_budget([(0.30, 0.0)], approach, slowdown=False) == 3 * 8 + 6
    # A turn in place of 1.2 rad: 6 steps of 0.2 rad to the 0.15 rad zone, then 3.
    assert dt.move_budget([(0.0, 1.2)], approach, slowdown=True) == 3 * 9 + 6
    # The larger arm decides; the cap holds.
    assert dt.move_budget([(0.1, 0), (0.3, 0)], approach, slowdown=True) == 36
    assert dt.move_budget([(2.0, 0)], precision, slowdown=False) == dt.MOVE_DISTANCE_MAX_STEPS
    assert dt.move_budget([(0.0, 0.0)], approach, slowdown=True) == dt.STALL_WINDOW


def _commanded_steps(rpc, arm="left"):
    positions = [
        np.asarray(kw["targets"][arm]["position"])
        for op, kw in rpc.calls
        if op.startswith("eef_joint_target")
    ]
    return [float(np.linalg.norm(b - a)) for a, b in zip(positions, positions[1:], strict=False)]


def test_approach_slows_down_for_the_last_centimetres(rig):
    rpc, _, tools, new = rig
    _, start = call(tools, "observe")
    pose = start["arms"]["left"]["pose"]
    goal = [*pose[:2], pose[2] - 0.25, *pose[3:]]
    rpc.calls.clear()
    _, receipt = call(tools, "move", targets=[{"arm": "left", "pose": goal}])
    assert receipt["stop_reason"] == "reached"
    steps = [s for s in _commanded_steps(rpc) if s > 1e-9]
    if new:
        # 0.04 m steps up to the edge of the slow zone (0.03 m left), then 0.01 m steps.
        # (Differences between consecutive commands: one fewer than the steps.)
        assert receipt["steps_used"] == 9
        assert steps == pytest.approx([0.04] * 4 + [0.02] + [0.01] * 3, abs=1e-3)
    else:
        assert receipt["steps_used"] == 6
        assert steps == pytest.approx([0.04] * 5, abs=1e-3)
    tolerance = dt.PROFILES["precision" if new else "approach"]["tol_m"]
    assert receipt["arms"]["left"]["position_error_m"] <= tolerance


def test_slowdown_moves_precision_profile_unchanged(rig):
    rpc, _, tools, _ = rig
    _, start = call(tools, "observe")
    pose = start["arms"]["left"]["pose"]
    goal = [*pose[:2], pose[2] - 0.05, *pose[3:]]
    _, receipt = call(tools, "move", targets=[{"arm": "left", "pose": goal}], profile="precision")
    assert (receipt["stop_reason"], receipt["steps_used"]) == ("reached", 5)


def test_distance_budget_lets_a_long_move_finish_in_one_call(rig):
    _, _, tools, new = rig
    _, start = call(tools, "observe")
    pose = start["arms"]["left"]["pose"]
    goal = [*pose[:2], pose[2] - 0.30, *pose[3:]]
    _, receipt = call(tools, "move", targets=[{"arm": "left", "pose": goal}], profile="precision")
    if new:
        assert (receipt["stop_reason"], receipt["steps_used"]) == ("reached", 30)
    else:
        assert (receipt["stop_reason"], receipt["steps_used"]) == ("max_steps", dt.MOVE_MAX_STEPS)
    # max_steps still caps the call.
    _, receipt = call(tools, "move", targets=[{"arm": "left", "pose": pose}], max_steps=2)
    assert (receipt["stop_reason"], receipt["steps_used"]) == ("max_steps", 2)


def test_max_steps_range(rig):
    _, episode, tools, new = rig
    pose = [0, 0, 0.5, 0, 0, 0]
    _, receipt = call(tools, "move", targets=[{"arm": "left", "pose": pose}], max_steps=30)
    if new:
        assert "error" not in receipt
    else:
        assert "from 1 to 24" in receipt["error"]
    used = episode.status().episode_steps_used
    _, receipt = call(tools, "move", targets=[{"arm": "left", "pose": pose}], max_steps=97)
    limit = dt.MOVE_DISTANCE_MAX_STEPS if new else dt.MOVE_MAX_STEPS
    assert receipt["error"].startswith("bad_argument") and f"from 1 to {limit}" in receipt["error"]
    assert episode.status().episode_steps_used == used


def test_gripper_stops_once_settled(rig):
    rpc, _, tools, new = rig
    rpc.object_width_m["left"] = 0.03
    _, receipt = call(tools, "grasp", arms=["left"])
    assert receipt["arms"]["left"]["contact"] is True
    if new:
        # The fake fingers reach their opening at once: settled after the minimum.
        assert (receipt["stop_reason"], receipt["steps_used"]) == ("settled", dt.GRIPPER_MIN_STEPS)
    else:
        assert (receipt["stop_reason"], receipt["steps_used"]) == ("completed", 10)
    _, receipt = call(tools, "release", arms=["left"])
    assert receipt["arms"]["left"]["opening_m"] == pytest.approx(dt.GRIPPER_MAX_OPENING_M)
    expected = ("settled", dt.GRIPPER_MIN_STEPS) if new else ("completed", 10)
    assert (receipt["stop_reason"], receipt["steps_used"]) == expected
    # steps below the minimum still caps the call.
    _, receipt = call(tools, "grasp", arms=["left"], steps=2)
    assert (receipt["stop_reason"], receipt["steps_used"]) == ("completed", 2)


def test_the_pick_and_place_skill_reads_a_settled_gripper_as_finished(rig):
    import ast

    from alphaapollo.domains.robotics.skills import SKILLS_ROOT

    script = SKILLS_ROOT / "pick_and_place/scripts/pick_place.py"
    done = next(
        ast.literal_eval(node.value)
        for node in ast.parse(script.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign) and node.targets[0].id == "GRIPPER_DONE"
    )
    rpc, _, tools, _ = rig
    rpc.object_width_m["left"] = 0.03
    # Whatever the toolset, a grasp and a release that ran normally count as finished.
    for tool in ("grasp", "release"):
        _, receipt = call(tools, tool, arms=["left"])
        assert receipt["stop_reason"] in done


def test_gripper_settle_waits_for_moving_fingers(tmp_path):
    class SlowGripper(GripperRPC):
        """Fingers close 14 mm per step down to the object (as in r001/r002)."""

        def request(self, op, **kwargs):
            before = list(self.gripper)
            reply = super().request(op, **kwargs)
            if op == "chunk_step":
                for index in (0, 1):
                    step = 0.014 / dt.GRIPPER_MAX_OPENING_M
                    target = self.gripper[index]
                    if target < before[index]:
                        self.gripper[index] = max(target, before[index] - step)
            return reply

    rpc = SlowGripper()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "a"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    try:
        tools = dt.DefaultToolset(episode, behavior=dt.toolset_behavior(V1_2_1))
        rpc.object_width_m["left"] = 0.03
        _, receipt = call(tools, "grasp", arms=["left"])
        # 0.088 -> 0.030 at 14 mm per step takes 5 steps; one more shows it settled.
        assert (receipt["stop_reason"], receipt["steps_used"]) == ("settled", 6)
        assert receipt["arms"]["left"]["contact"] is True
    finally:
        episode.close()


def _pair():
    first = _calibration("fixed_camera", [0, -0.4, 1.3], [0, 0.1, 0.75])
    second = _calibration("left_wrist_camera", [-0.3, -0.1, 1.0], [0.05, 0.1, 0.76])
    point = np.asarray([0.05, 0.1, 0.76])
    p1 = tuple(int(round(v)) for v in project_point(first, point))
    p2 = np.asarray(project_point(second, point))
    # Unit normal of the first mark's epipolar line in the second image.
    a, u = _ray(first, p1)
    near, far = (np.asarray(project_point(second, a + d * u)) for d in (0.5, 0.9))
    along = (far - near) / np.linalg.norm(far - near)
    normal = np.asarray([-along[1], along[0]])
    return first, second, point, p1, p2, normal


@pytest.mark.parametrize("offset_px,corrected", [(8, True), (25, False)])
def test_auto_correct_marks_takes_only_small_corrections(offset_px, corrected):
    first, second, point, p1, p2, normal = _pair()
    mark = tuple(int(round(v)) for v in p2 + offset_px * normal)
    raw = dt.triangulate_marks([first, second], [p1, mark], _ray, project_point)
    assert not raw["valid"] and raw["suggestion"] is not None
    result = dt.auto_correct_marks([first, second], [p1, mark], raw["suggestion"])
    if not corrected:
        assert result is None
        return
    assert result["valid"] and 0 < result["correction_m"] <= dt.LOCATE_AUTO_CORRECT_M
    assert np.allclose(result["point"], point, atol=0.01)
    assert max(result["reprojection_error_px"]) <= dt.LOCATE_MAX_REPROJECTION_PX


def test_locate_reports_a_corrected_mark(rig, monkeypatch):
    _, episode, tools, new = rig
    tools._start()
    first, second, _, p1, p2, normal = _pair()
    meta = {
        c.camera: {
            "width": 640,
            "height": 480,
            "intrinsics": [[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]],
            "extrinsics": np.asarray(c.camera_to_world).tolist(),
        }
        for c in (first, second)
    }
    views = [SimpleNamespace(name=name, orientation="upright", artifact_ref=None) for name in meta]
    monkeypatch.setattr(type(episode), "camera_metadata", lambda self: meta)
    monkeypatch.setattr(type(episode), "observe", lambda self: SimpleNamespace(rgb_views=views))
    monkeypatch.setattr(tools, "_load_view", lambda view: _png())
    step = tools._steps_used()
    tools._delivered = {"head": step, "left_wrist": step}
    mark = [int(round(v)) for v in p2 + 8 * normal]
    marks = [
        {"camera": "head", "x": p1[0], "y": p1[1]},
        {"camera": "left_wrist", "x": mark[0], "y": mark[1]},
    ]
    response, receipt = call(tools, "locate", points=marks)
    if not new:
        assert receipt["valid"] is False and "corrected" not in receipt
        return
    assert receipt["valid"] is True and receipt["corrected"] is True
    assert 0 < receipt["correction_m"] <= dt.LOCATE_AUTO_CORRECT_M
    assert receipt["original"]["valid"] is False
    assert receipt["original"]["reason"] == "the two marks are not on the same physical point"
    assert set(receipt["suggestion"]) == {"camera", "x", "y"}
    assert len(response.annotated) == 2


# ---------------------------------------------------------------------------
# v1.2.2: reach limit, release fall wait, two steady grasp steps
# ---------------------------------------------------------------------------

V1_2_2 = dt.TOOLSET_V1_2_2_ID


def test_v1_2_2_changes_three_contracts():
    assert dt.toolset_behavior(V1_2_2) == dt.replace(
        dt.toolset_behavior(V1_2_1),
        move_reach_limit=True,
        release_fall_wait=True,
        grasp_two_steady=True,
    )
    v121, v122 = dt.SPECS_BY_TOOLSET[V1_2_1], dt.SPECS_BY_TOOLSET[V1_2_2]
    assert {tool for tool in v121 if v121[tool] != v122[tool]} == {"move", "grasp", "release"}
    assert "at_reach_limit" in v122["move"].description
    assert dt.RELEASE_MIN_STEPS == 7  # 3 + ceil(sqrt(2 * 0.10 / 9.81) * 25)
    assert dt.system_prompt(V1_2_2) == dt.system_prompt(V1_2_1)
    assert dt.toolset_identity(V1_2_2)["version"] == "v1.2.2"


class BlockedRPC(GripperRPC):
    """The left grasp site cannot go below a floor height (something under it)."""

    floor_z = None

    def request(self, op, **kwargs):
        before = deepcopy(self.positions)
        reply = super().request(op, **kwargs)
        if op == "chunk_step" and self.floor_z is not None and self.positions[0][2] < self.floor_z:
            self.positions[0] = [*before[0][:2], self.floor_z]
        return reply


@pytest.mark.parametrize(
    ("reach_error", "expected"),
    [(0.012, ("reached", True)), (0.0, ("stalled", False))],
    ids=["predicted", "not-predicted"],
)
def test_reach_limit_turns_a_predicted_stop_into_reached(tmp_path, reach_error, expected):
    rpc = BlockedRPC()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "a"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    try:
        tools = dt.DefaultToolset(episode, behavior=dt.toolset_behavior(V1_2_2))
        _, start = call(tools, "observe")
        pose = start["arms"]["left"]["pose"]
        goal = [*pose[:2], pose[2] - 0.10, *pose[3:]]
        # The site stops 12 mm above the goal; the reach prediction says 12 mm or 0.
        rpc.floor_z = rpc.positions[0][2] - 0.10 + 0.012
        rpc.reach_error = reach_error
        _, receipt = call(tools, "move", targets=[{"arm": "left", "pose": goal}])
        left = receipt["arms"]["left"]
        assert (receipt["stop_reason"], left["pose_reached"]) == expected
        assert left["position_error_m"] == pytest.approx(0.012, abs=1e-3)
        assert left.get("at_reach_limit", False) is expected[1]
    finally:
        episode.close()


def test_release_waits_and_grasp_needs_two_steady_steps(tmp_path):
    class SlowGripper(GripperRPC):
        def request(self, op, **kwargs):
            before = list(self.gripper)
            reply = super().request(op, **kwargs)
            if op == "chunk_step":
                for index in (0, 1):
                    step = 0.014 / dt.GRIPPER_MAX_OPENING_M
                    if self.gripper[index] < before[index]:
                        self.gripper[index] = max(self.gripper[index], before[index] - step)
            return reply

    rpc = SlowGripper()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "a"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    try:
        tools = dt.DefaultToolset(episode, behavior=dt.toolset_behavior(V1_2_2))
        rpc.object_width_m["left"] = 0.03
        _, receipt = call(tools, "grasp", arms=["left"])
        # 5 moving steps, then two steady ones (v1.2.1 stops after one: 6).
        assert (receipt["stop_reason"], receipt["steps_used"]) == ("settled", 7)
        _, receipt = call(tools, "release", arms=["left"])
        assert (receipt["stop_reason"], receipt["steps_used"]) == ("settled", dt.RELEASE_MIN_STEPS)
    finally:
        episode.close()


# ---------------------------------------------------------------------------
# v1.2.3: straight departure after a release
# ---------------------------------------------------------------------------

V1_2_3 = dt.TOOLSET_V1_2_3_ID


def test_v1_2_3_changes_only_the_move_contract():
    assert dt.toolset_behavior(V1_2_3) == dt.replace(
        dt.toolset_behavior(V1_2_2), move_depart_after_release=True
    )
    v122, v123 = dt.SPECS_BY_TOOLSET[V1_2_2], dt.SPECS_BY_TOOLSET[V1_2_3]
    assert {tool for tool in v122 if v122[tool] != v123[tool]} == {"move"}
    assert "departed_m" in v123["move"].description
    assert "at_reach_limit" in v123["move"].description
    assert dt.system_prompt(V1_2_3) == dt.system_prompt(V1_2_2)
    assert dt.toolset_identity(V1_2_3)["version"] == "v1.2.3"


class TrackRPC(GripperRPC):
    """Records the left link position after every control step."""

    def __init__(self):
        super().__init__()
        self.track = []

    def request(self, op, **kwargs):
        reply = super().request(op, **kwargs)
        if op == "chunk_step":
            self.track.append(list(self.positions[0]))
        return reply


def _depart_case(tmp_path, toolset, *, release, side_m):
    rpc = TrackRPC()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "a"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    try:
        tools = dt.DefaultToolset(episode, behavior=dt.toolset_behavior(toolset))
        if release:
            call(tools, "release", arms=["left"])
        _, start = call(tools, "observe")
        pose = start["arms"]["left"]["pose"]
        axis = dt.site_rotation(pose).apply([1.0, 0.0, 0.0])
        side = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        goal_xyz = np.asarray(pose[:3]) - 0.10 * axis + side_m * side
        rpc.track.clear()
        origin = np.asarray(rpc.positions[0])
        _, receipt = call(
            tools, "move", targets=[{"arm": "left", "pose": [*goal_xyz.tolist(), *pose[3:]]}]
        )
        return receipt, [np.asarray(p) - origin for p in rpc.track], axis, side
    finally:
        episode.close()


def test_move_after_release_backs_out_before_going_sideways(tmp_path):
    receipt, track, axis, side = _depart_case(tmp_path, V1_2_3, release=True, side_m=0.10)
    left = receipt["arms"]["left"]
    assert receipt["stop_reason"] == "reached" and left["pose_reached"]
    # The back-out point only needs clearing: it ends within the approach tolerance.
    tol = dt.PROFILES["approach"]["tol_m"]
    assert dt.DEPART_M - tol <= left["departed_m"] <= dt.DEPART_M + 1e-3
    # The back-out stays on the gripper axis; only then does the arm go sideways.
    on_axis = [abs(float(d @ side)) < 2e-3 for d in track]
    n = on_axis.index(False)
    assert n >= 1 and not any(on_axis[n:])
    assert float(-track[n - 1] @ axis) >= dt.DEPART_M - tol


def test_a_blocked_back_out_still_goes_on_to_the_target(tmp_path):
    class CeilingRPC(TrackRPC):
        """Something just above the hand: the left link cannot rise more than 1 cm."""

        ceiling_z = None
        far_error = None

        def request(self, op, **kwargs):
            if op == "ik_plan" and self.far_error is not None:
                x0, error = self.far_error
                far = abs(kwargs["waypoints"][0]["position"][0] - x0) > 0.05
                self.reach_error = error if far else 0.0
            reply = super().request(op, **kwargs)
            if op == "chunk_step" and self.ceiling_z is not None:
                self.positions[0][2] = min(self.positions[0][2], self.ceiling_z)
            return reply

    rpc = CeilingRPC()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "a"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    try:
        tools = dt.DefaultToolset(episode, behavior=dt.toolset_behavior(V1_2_3))
        _, first = call(tools, "observe")
        here = first["arms"]["left"]["pose"]
        # Fingers straight down, then let go.
        call(tools, "move", targets=[{"arm": "left", "pose": [*here[:3], 0.0, 1.5708, 0.0]}])
        call(tools, "release", arms=["left"])
        _, start = call(tools, "observe")
        pose = start["arms"]["left"]["pose"]
        assert dt.site_rotation(pose).apply([1.0, 0.0, 0.0])[2] < -0.99
        rpc.ceiling_z = rpc.positions[0][2] + 0.01
        # A predicted residual for the target that, leaked into the back-out, would call its
        # stop reached; the back-out point itself is predicted reachable.
        rpc.far_error = (rpc.positions[0][0], 0.019)
        goal = [pose[0] + 0.10, pose[1], pose[2] + 0.10, *pose[3:]]
        origin = np.asarray(rpc.positions[0])
        _, receipt = call(tools, "move", targets=[{"arm": "left", "pose": goal}])
        moved = np.asarray(rpc.positions[0]) - origin
        # The back-out stopped at the ceiling, and the move still went to the side.
        assert receipt["arms"]["left"]["departed_m"] < dt.DEPART_M - 0.02
        assert moved[0] > 0.05
    finally:
        episode.close()


class EdgeRPC(TrackRPC):
    """The reach prediction puts back-out points further than ``edge_m`` off by 1.2 cm."""

    edge_m = None

    def request(self, op, **kwargs):
        if op == "ik_plan" and self.edge_m is not None:
            here = np.asarray(self.positions[0])
            there = np.asarray(kwargs["waypoints"][0]["position"])
            far = float(np.linalg.norm(there - here))
            # The target (10 cm away and more) stays reachable; only back-outs are checked.
            self.reach_error = 0.012 if self.edge_m < far < 0.08 else 0.0
        return super().request(op, **kwargs)


@pytest.mark.parametrize(("edge_m", "departed"), [(0.03, 0.025), (0.0, None)], ids=["half", "none"])
def test_a_back_out_beyond_the_reach_edge_is_shortened_or_dropped(tmp_path, edge_m, departed):
    rpc = EdgeRPC()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "a"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    try:
        tools = dt.DefaultToolset(episode, behavior=dt.toolset_behavior(V1_2_3))
        call(tools, "release", arms=["left"])
        _, start = call(tools, "observe")
        pose = start["arms"]["left"]["pose"]
        axis = dt.site_rotation(pose).apply([1.0, 0.0, 0.0])
        side = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        goal = np.asarray(pose[:3]) - 0.10 * axis + 0.10 * side
        rpc.edge_m = edge_m
        _, receipt = call(tools, "move", targets=[{"arm": "left", "pose": [*goal, *pose[3:]]}])
        left = receipt["arms"]["left"]
        if departed is None:
            assert "departed_m" not in left
        else:
            tol = dt.PROFILES["approach"]["tol_m"]
            assert departed - tol <= left["departed_m"] <= departed + 1e-3
        assert receipt["stop_reason"] == "reached"
    finally:
        episode.close()


@pytest.mark.parametrize(
    ("toolset", "release", "side_m"),
    [(V1_2_2, True, 0.10), (V1_2_3, False, 0.10), (V1_2_3, True, 0.0)],
    ids=["v1.2.2", "no-release", "straight-back"],
)
def test_no_departure_otherwise(tmp_path, toolset, release, side_m):
    receipt, track, axis, side = _depart_case(tmp_path, toolset, release=release, side_m=side_m)
    assert "departed_m" not in receipt["arms"]["left"]
    if side_m:
        # A straight line: the sideways share grows from the first step.
        first = track[0]
        assert abs(float(first @ side)) > 1e-3


def test_within_reach_handles_missing_and_erroring_reach_check():
    pose = [-0.3, -0.1, 0.9, 0.0, 1.5708, 0.0]

    # Without a reach_check method the back-out is allowed optimistically.
    assert dt.DefaultToolset(SimpleNamespace(), behavior=dt.toolset_behavior(V1_2_3))._within_reach(
        "left", pose
    )

    def raise_runtime(**kwargs):
        raise RuntimeError("no reach check on backend")

    assert dt.DefaultToolset(
        SimpleNamespace(reach_check=raise_runtime), behavior=dt.toolset_behavior(V1_2_3)
    )._within_reach("left", pose)

    def raise_value(**kwargs):
        raise ValueError("ik_plan error")

    assert not dt.DefaultToolset(
        SimpleNamespace(reach_check=raise_value), behavior=dt.toolset_behavior(V1_2_3)
    )._within_reach("left", pose)


# ---------------------------------------------------------------------------
# v1.2.4: several pairs per locate call and an outline on request
# ---------------------------------------------------------------------------

V1_2_4 = dt.TOOLSET_V1_2_4_ID


def test_v1_2_4_changes_only_the_locate_contract():
    assert dt.toolset_behavior(V1_2_4) == dt.replace(
        dt.toolset_behavior(V1_2_3), locate_several=True
    )
    v123, v124 = dt.SPECS_BY_TOOLSET[V1_2_3], dt.SPECS_BY_TOOLSET[V1_2_4]
    assert {tool for tool in v123 if v123[tool] != v124[tool]} == {"locate"}
    properties = v124["locate"].parameters["properties"]
    assert properties["points"]["maxItems"] == 2 * dt.LOCATE_MAX_PAIRS
    assert properties["outline"] == {"type": "boolean"}
    assert "outline" not in v123["locate"].parameters["properties"]
    assert "outline_error" in v124["locate"].description
    assert (
        "grasp" not in v124["locate"].description.split("Several points")[1].split("It is not")[0]
    )
    assert dt.system_prompt(V1_2_4) == dt.system_prompt(V1_2_3)
    assert dt.toolset_identity(V1_2_4)["version"] == "v1.2.4"


def _corners(yaw, center=(0.1, 0.2), half=(0.05, 0.02), z=0.80):
    import math

    c, s = math.cos(yaw), math.sin(yaw)
    return [
        [
            center[0] + sx * half[0] * c - sy * half[1] * s,
            center[1] + sx * half[0] * s + sy * half[1] * c,
            z,
        ]
        for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))
    ]


@pytest.mark.parametrize("yaw_deg", [0, 30, -60, 89])
@pytest.mark.parametrize("corners", [4, 3])
def test_outline_of_a_rotated_top_face(yaw_deg, corners):
    import math

    yaw = math.radians(yaw_deg)
    pts = _corners(yaw)
    # Any three corners: the fourth is completed at the right angle.
    outline = dt.outline_from_points(pts[:corners] if corners == 4 else [pts[3], pts[0], pts[1]])
    assert outline["center"] == pytest.approx([0.1, 0.2, 0.80], abs=1e-4)
    assert outline["length_m"] == pytest.approx(0.10, abs=1e-4)
    assert outline["width_m"] == pytest.approx(0.04, abs=1e-4)
    # The long axis is undirected: compare modulo pi.
    diff = (outline["long_axis_yaw"] - yaw + math.pi / 2) % math.pi - math.pi / 2
    assert abs(diff) < 2e-3


def test_outline_of_two_ends():
    import math

    outline = dt.outline_from_points([[0.0, 0.0, 0.78], [-0.1, 0.1, 0.80]])
    assert outline["center"] == pytest.approx([-0.05, 0.05, 0.79], abs=1e-4)
    assert outline["length_m"] == pytest.approx(math.hypot(0.1, 0.1), abs=1e-4)
    assert outline["long_axis_yaw"] == pytest.approx(-math.pi / 4, abs=1e-3)
    assert "width_m" not in outline


def _two_view_rig(tmp_path, monkeypatch, toolset):
    rpc = GripperRPC()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "artifacts"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    tools = dt.DefaultToolset(episode, behavior=dt.toolset_behavior(toolset))
    tools._start()
    first, second, point, p1, p2, normal = _pair()
    meta = {
        c.camera: {
            "width": 640,
            "height": 480,
            "intrinsics": [[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]],
            "extrinsics": np.asarray(c.camera_to_world).tolist(),
        }
        for c in (first, second)
    }
    views = [SimpleNamespace(name=name, orientation="upright", artifact_ref=None) for name in meta]
    monkeypatch.setattr(type(episode), "camera_metadata", lambda self: meta)
    monkeypatch.setattr(type(episode), "observe", lambda self: SimpleNamespace(rgb_views=views))
    monkeypatch.setattr(tools, "_load_view", lambda view: _png())
    step = tools._steps_used()
    tools._delivered = {"head": step, "left_wrist": step}

    def marks_of(world):
        a = [int(round(v)) for v in project_point(first, world)]
        b = [int(round(v)) for v in project_point(second, world)]
        return [
            {"camera": "head", "x": a[0], "y": a[1]},
            {"camera": "left_wrist", "x": b[0], "y": b[1]},
        ]

    return episode, tools, point, marks_of


def test_locate_measures_several_pairs_and_an_outline(tmp_path, monkeypatch):
    episode, tools, point, marks_of = _two_view_rig(tmp_path, monkeypatch, V1_2_4)
    try:
        ends = [point, point + np.asarray([0.06, 0.0, 0.0])]
        marks = [m for end in ends for m in marks_of(end)]
        response, receipt = call(tools, "locate", points=marks)
        assert [p["valid"] for p in receipt["points"]] == [True, True]
        assert "outline" not in receipt and "outline_error" not in receipt
        assert len(response.annotated) == 2
        _, receipt = call(tools, "locate", points=marks, outline=True)
        assert receipt["outline"]["length_m"] == pytest.approx(0.06, abs=0.01)
        assert abs(receipt["outline"]["long_axis_yaw"]) < 0.2
        # Not one top face: the second point is 5 cm higher.
        tall = [m for end in (point, point + np.asarray([0.06, 0.0, 0.05])) for m in marks_of(end)]
        _, receipt = call(tools, "locate", points=tall, outline=True)
        assert "outline" not in receipt and "in height" in receipt["outline_error"]
        # One pair: the v1.2.3 result, unchanged.
        _, single = call(tools, "locate", points=marks[:2])
        assert single["valid"] is True and "points" not in single
        _, receipt = call(tools, "locate", points=marks[:2], outline=True)
        assert receipt["error"].startswith("bad_argument: outline needs two or more pairs")
        _, receipt = call(tools, "locate", points=marks[:3])
        assert receipt["error"].startswith("bad_argument: points must list one to 4 pairs")
        _, receipt = call(tools, "locate", points=marks + marks + marks[:2])
        assert receipt["error"].startswith("bad_argument: points must list one to 4 pairs")
    finally:
        episode.close()


def test_an_invalid_pair_gives_no_outline(tmp_path, monkeypatch):
    episode, tools, point, marks_of = _two_view_rig(tmp_path, monkeypatch, V1_2_4)
    try:
        good = marks_of(point)
        bad = marks_of(point + np.asarray([0.06, 0.0, 0.0]))
        bad[1] = {"camera": "left_wrist", "x": bad[1]["x"] + 60, "y": bad[1]["y"] + 60}
        _, receipt = call(tools, "locate", points=good + bad, outline=True)
        assert receipt["points"][0]["valid"] is True
        assert receipt["points"][1]["valid"] is False and "reason" in receipt["points"][1]
        assert receipt["outline_error"].startswith("every pair must be valid")
    finally:
        episode.close()


def test_v1_2_3_keeps_two_marks(tmp_path, monkeypatch):
    episode, tools, point, marks_of = _two_view_rig(tmp_path, monkeypatch, V1_2_3)
    try:
        marks = marks_of(point) + marks_of(point + np.asarray([0.06, 0.0, 0.0]))
        _, receipt = call(tools, "locate", points=marks)
        assert receipt["error"].startswith("bad_argument: points must list exactly two marks")
    finally:
        episode.close()


def test_outline_from_points_handles_degenerate_and_vertical_inputs():
    import math

    # Coincident points must not crash.
    for count in (2, 3, 4):
        outline = dt.outline_from_points([[0.1, 0.2, 0.8]] * count)
        assert outline["center"] == [0.1, 0.2, 0.8]
        assert outline["length_m"] == 0.0
        assert outline["long_axis_yaw"] == 0.0
        if count == 2:
            assert "width_m" not in outline
        else:
            assert outline["width_m"] == 0.0

    # Three collinear points keep their true span instead of extrapolating a fourth point.
    collinear3 = dt.outline_from_points([[0.0, 0.0, 0.8], [0.05, 0.0, 0.8], [0.10, 0.0, 0.8]])
    assert collinear3["center"] == pytest.approx([0.05, 0.0, 0.8], abs=1e-4)
    assert collinear3["length_m"] == pytest.approx(0.10, abs=1e-4)
    assert collinear3["width_m"] == pytest.approx(0.0, abs=1e-4)

    # Yaw along -y normalizes to +pi/2, staying inside (-pi/2, pi/2].
    vertical = dt.outline_from_points([[0.0, 0.05, 0.8], [0.0, -0.05, 0.8]])
    assert vertical["long_axis_yaw"] == pytest.approx(math.pi / 2, abs=1e-3)


def test_locate_pairs_rejects_same_camera_in_first_pair_and_accepts_four_pairs(
    tmp_path, monkeypatch
):
    episode, tools, point, marks_of = _two_view_rig(tmp_path, monkeypatch, V1_2_4)
    try:
        pair0 = marks_of(point)
        pair1 = marks_of(point + np.asarray([0.06, 0.0, 0.0]))
        bad_first = [pair0[0], pair0[0], *pair1]
        _, receipt = call(tools, "locate", points=bad_first)
        assert "points[0] and points[1] must be in two different cameras" in receipt["error"]
        bad_second = [*pair0, pair1[0], pair1[0]]
        _, receipt = call(tools, "locate", points=bad_second)
        assert "points[2] and points[3] must be in two different cameras" in receipt["error"]
        # Four pairs (the maximum) with outline: all valid and annotated.
        corners = _corners(0.0, center=(point[0], point[1]), half=(0.03, 0.02), z=point[2])
        marks = [m for corner in corners for m in marks_of(np.asarray(corner))]
        response, receipt = call(tools, "locate", points=marks, outline=True)
        assert len(receipt["points"]) == 4 and all(p["valid"] for p in receipt["points"])
        assert receipt["outline"]["length_m"] == pytest.approx(0.06, abs=0.01)
        assert receipt["outline"]["width_m"] == pytest.approx(0.04, abs=0.01)
        assert len(response.annotated) == 2
    finally:
        episode.close()


# ---------------------------------------------------------------------------
# Ablation on v1.2.4: time_pace
# ---------------------------------------------------------------------------

V1_2_4_PACE = dt.TOOLSET_V1_2_4_TIME_PACE_ID


def test_v1_2_4_time_pace_changes_only_the_pace_flag():
    assert V1_2_4_PACE in dt.V1_2_1_TOOLSET_IDS and V1_2_4_PACE in dt.TOOLSET_IDS
    assert dt.REQUIRED_TOOL_IDS_BY_TOOLSET[V1_2_4_PACE] == ()
    assert dt.TOOL_IDS_BY_TOOLSET[V1_2_4_PACE] == dt.TOOL_IDS
    assert dt.toolset_behavior(V1_2_4_PACE) == replace(dt.toolset_behavior(V1_2_4), time_pace=True)
    assert not dt.toolset_behavior(V1_2_4).time_pace
    assert dt.SPECS_BY_TOOLSET[V1_2_4_PACE] == dt.SPECS_BY_TOOLSET[V1_2_4]
    assert dt.system_prompt(V1_2_4_PACE) == dt.system_prompt(V1_2_4)
    identity = dt.toolset_identity(V1_2_4_PACE)
    assert identity["version"] == "v1.2.4" and identity["toolset"] == V1_2_4_PACE


def _pace_tools(toolset):
    from alphaapollo.tool_execution.tools import ToolResponse as Plain

    tools = dt.DefaultToolset(object(), behavior=dt.toolset_behavior(toolset))

    def state(steps, seconds):
        return tools.project(
            {
                "tool": {"call_id": "c", "tool_id": "bash", "result": {"text": "ok"}},
                "remaining_steps": steps,
                "remaining_time_s": seconds,
            },
            Plain(call_id="c", tool_id="bash", stdout="ok", exit_code=0),
        )

    return state


def test_time_pace_says_when_the_time_left_ends_before_the_steps_left():
    state = _pace_tools(V1_2_4_PACE)
    # The first state is the base; planning without a step says nothing.
    assert "time_pace" not in state(1000, 6000)
    assert "time_pace" not in state(1000, 5400)
    # 100 steps in 20 minutes: the 80 minutes left hold about 400 of the 900 steps.
    note = state(900, 4800)["time_pace"]
    assert note.startswith("time runs out before steps: 100 steps took 20 minutes")
    assert "about 400 of the 900 steps left fit in the 80 minutes left" in note
    assert "then" not in note.split()
    # A pace that leaves time for every step left is not mentioned.
    assert "time_pace" not in state(300, 4000)
    # Missing budgets give no note.
    assert "time_pace" not in state(None, 3000)


def test_v1_2_4_has_no_time_pace():
    state = _pace_tools(V1_2_4)
    for steps, seconds in ((1000, 6000), (900, 4800), (850, 1000)):
        assert "time_pace" not in state(steps, seconds)


# ---------------------------------------------------------------------------
# Experiments on v1.2.4: programs (P1) and programs_forced (P3)
# ---------------------------------------------------------------------------

V1_2_4_PROGRAMS = dt.TOOLSET_V1_2_4_PROGRAMS_ID
V1_2_4_FORCED = dt.TOOLSET_V1_2_4_PROGRAMS_FORCED_ID
# sha256 of v1.2.4's prompts on main before the experiments were added.
V1_2_4_PROMPT_SHA256 = {
    "general_tools": "662693b01652119105f63cf622418b44a300d319e189cc862ffb3ca67f413c01",
    "robot_tools_only": "0d6a40e08ad4a2c991def1dc707de2be179f56348fcf1dccf8c6b651daa55be9",
    "skills": "7ed9a2d2b53b8b5e3605b3e37a0adfdefd308b57ac2a362df678d83f43ae6ca7",
}
V1_2_4_IDENTITY_SHA256 = "1080e573e2b8e1c151f999a455430958a00dd05f7cd569c9e21bddb5c167bf1c"
PROGRAMS_WORKSPACE = """## Workspace and programs
- The working directory is /workspace. You can write only under notes/ and
  scripts/. There is no network.
- Use read to examine files instead of cat or sed. Use write only for new files or
  complete rewrites. Use edit for targeted changes.
- Use bash for file operations like ls, grep and find, and to run programs. Run a
  short program in the same call, without a file:
    python - <<'EOF'
    from robot import move, grasp
    ...
    EOF
  Save a program under scripts/ only when you will run it again.
- In a program, `from robot import observe, locate, move, grasp, release, wait`
  gives functions with the same keyword arguments as the tools of the same names.
  Each returns the tool's result as a dict, for example r["stop_reason"],
  r["arms"]["left"]["pose"], r["arms"]["left"]["opening_m"] and, after grasp,
  r["arms"]["left"]["contact"]. The module also has above(point, height),
  distance(a, b) and top_down_pose(point, yaw). numpy and scipy are installed.
  Every call uses control steps and time exactly as the tool does.
- A program sees numbers, not images. When it returns you get what it printed and
  the newest camera images, so the end of a program is a point where you look.
- One of your turns takes far longer than one robot operation. When the next three
  or more operations are fixed by points you have already measured, run them as
  one program instead of calling them one by one, also for a single object. End
  the program where you need to look: for a pick and place, one program for open,
  approach, descend, grasp and the short lift; after you have seen the object
  follow, one program for carry, descend, release and lift clear.
- In a program, check each result the next operation depends on and stop with a
  printed reason as soon as one is not what you planned. Never put coordinates
  estimated from an image into a program. A program is stopped after the first
  grasp without contact or the first move that ends unreachable or stalled more
  than 1.5 cm from its target; then look at the images and measure again.
- Call the tools directly when the next step depends on what you will see."""
FORCED_WORKSPACE = """## Workspace and programs
- The working directory is /workspace. You can write only under notes/ and
  scripts/. There is no network.
- Use read to examine files instead of cat or sed. Use write only for new files or
  complete rewrites. Use edit for targeted changes.
- Use bash for file operations like ls, grep and find, and to run programs. Run a
  short program in the same call, without a file:
    python - <<'EOF'
    from robot import move, grasp
    ...
    EOF
  Save a program under scripts/ only when you will run it again.
- In a program, `from robot import observe, locate, move, grasp, release, wait`
  gives functions with the same keyword arguments as the tools of the same names.
  Each returns the tool's result as a dict, for example r["stop_reason"],
  r["arms"]["left"]["pose"], r["arms"]["left"]["opening_m"] and, after grasp,
  r["arms"]["left"]["contact"]. The module also has above(point, height),
  distance(a, b) and top_down_pose(point, yaw). numpy and scipy are installed.
  Every call uses control steps and time exactly as the tool does.
- A program sees numbers, not images. When it returns you get what it printed and
  the newest camera images, so the end of a program is a point where you look.
- Run every move, grasp, release and wait in a program, never as a direct tool
  call; call observe and locate directly when you need to look or measure. End
  each program where you need to look: for a pick and place, one program for open,
  approach, descend, grasp and the short lift; after you have seen the object
  follow, one program for carry, descend, release and lift clear.
- In a program, check each result the next operation depends on and stop with a
  printed reason as soon as one is not what you planned. Never put coordinates
  estimated from an image into a program. A program is stopped after the first
  grasp without contact or the first move that ends unreachable or stalled more
  than 1.5 cm from its target; then look at the images and measure again.
- Look at the images a program returns before you decide the next program."""
PICK_LINE = "Steps 1 to 4 fit one program and steps 5 and 6 another (see Workspace and programs)."
V1_2_4_WORKSPACE = """## Workspace and programs
- The working directory is /workspace. You can write only under notes/ and
  scripts/. There is no network.
- Use read to examine files instead of cat or sed.
- Use write only for new files or complete rewrites.
- Use edit for targeted changes. Batch changes to one file in a single call.
- Use bash for file operations like ls, grep and find, and to run a program:
  python scripts/<name>.py. Files cannot be executed directly.
- In a program, `from robot import observe, locate, move, grasp, release, wait`
  gives functions with the same arguments and the same results as the tools of
  the same names. Every call uses control steps and time exactly as the tool does.
  Run `python -c "import robot; help(robot)"` once to see the interface and its
  geometry helpers.
- A program sees numbers, not images. When it ends you receive what it printed
  and the newest camera images.
- Write a program only for three or more robot operations whose targets all come
  from locate results you already have, for example the same pick and place for
  several measured objects. For one or two operations, call the tools directly; a
  program costs a turn like a tool call. Never put coordinates estimated from an
  image, or a search over guessed positions, into a program. Results are the same
  dicts as the tool results, for example r["stop_reason"] and
  r["arms"]["left"]["contact"]. A program is stopped after the first grasp without
  contact or the first move that ends unreachable or stalled more than 1.5 cm from
  its target; then look at the images and measure again before you continue.
- Call the tools directly when you must look at the images before you can decide
  the next step."""


def _sha256(text):
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def _replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def _programs_from_v1_2_4(prompt, workspace):
    """v1.2.4's prompt with the section replaced and the pick line inserted."""

    prompt = _replace_once(prompt, V1_2_4_WORKSPACE, workspace)
    build = "\nBuild the grasp pose from a located point yourself:"
    return _replace_once(prompt, build, f"\n{PICK_LINE}{build}")


def test_v1_2_4_prompt_and_identity_are_unchanged_by_the_experiments():
    assert _sha256(dt.system_prompt(V1_2_4)) == V1_2_4_PROMPT_SHA256["general_tools"]
    assert (
        _sha256(dt.system_prompt(V1_2_4, general_tools=False))
        == V1_2_4_PROMPT_SHA256["robot_tools_only"]
    )
    assert _sha256(dt.system_prompt(V1_2_4, skills=SKILLS)) == V1_2_4_PROMPT_SHA256["skills"]
    assert dt.toolset_identity(V1_2_4)["sha256"] == V1_2_4_IDENTITY_SHA256
    assert V1_2_4_WORKSPACE in dt.system_prompt(V1_2_4)


@pytest.mark.parametrize("toolset", [V1_2_4_PROGRAMS, V1_2_4_FORCED])
def test_programs_experiments_change_only_the_prompt(toolset):
    assert toolset in dt.V1_2_1_TOOLSET_IDS and toolset in dt.TOOLSET_IDS
    assert toolset in dt.V1_2_4_PROGRAMS_TOOLSET_IDS
    assert toolset in dt.V1_FAMILY_TOOLSET_IDS and toolset in dt.PROGRAM_STOP_TOOLSET_IDS
    assert toolset not in dt.SINGLE_VIEW_TOOLSET_IDS
    assert dt.DEFAULT_TOOLSET_ID == V1_2_4_PROGRAMS
    assert dt.TOOL_IDS_BY_TOOLSET[toolset] == dt.TOOL_IDS_BY_TOOLSET[V1_2_4]
    assert dt.REQUIRED_TOOL_IDS_BY_TOOLSET[toolset] == ()
    assert dt.SPECS_BY_TOOLSET[toolset] == dt.SPECS_BY_TOOLSET[V1_2_4]
    assert dt.toolset_behavior(toolset) == dt.toolset_behavior(V1_2_4)
    identity = dt.toolset_identity(toolset)
    assert identity["toolset"] == toolset and identity["version"] == "v1.2.4"
    assert identity["sha256"] != dt.toolset_identity(V1_2_4)["sha256"]


def test_programs_prompt_is_v1_2_4_with_the_p1_section_and_pick_line():
    prompt = dt.system_prompt(V1_2_4_PROGRAMS)
    assert prompt == _programs_from_v1_2_4(dt.system_prompt(V1_2_4), PROGRAMS_WORKSPACE)
    assert prompt == dt.build_system_prompt_v1_2_4_programs()
    assert f"\n\n{PROGRAMS_WORKSPACE}\n\n## Pick, carry, place\n" in prompt
    assert (
        "   object stayed in place.\n"
        f"{PICK_LINE}\n"
        "Build the grasp pose from a located point yourself: the height to hold the object\n"
    ) in prompt
    # With skills the same two changes apply; the skills section stays where it was.
    assert dt.system_prompt(V1_2_4_PROGRAMS, skills=SKILLS) == _programs_from_v1_2_4(
        dt.system_prompt(V1_2_4, skills=SKILLS), PROGRAMS_WORKSPACE
    )


def test_programs_forced_prompt_is_p1_with_two_bullets_replaced():
    prompt = dt.system_prompt(V1_2_4_FORCED)
    assert prompt == _programs_from_v1_2_4(dt.system_prompt(V1_2_4), FORCED_WORKSPACE)
    assert prompt == dt.build_system_prompt_v1_2_4_programs(forced=True)
    p1 = dt.system_prompt(V1_2_4_PROGRAMS)
    one_of_your_turns = PROGRAMS_WORKSPACE[
        PROGRAMS_WORKSPACE.index("- One of your turns") : PROGRAMS_WORKSPACE.index(
            "\n- In a program, check"
        )
    ]
    run_every = FORCED_WORKSPACE[
        FORCED_WORKSPACE.index("- Run every move") : FORCED_WORKSPACE.index(
            "\n- In a program, check"
        )
    ]
    p3 = _replace_once(p1, one_of_your_turns, run_every)
    p3 = _replace_once(
        p3,
        "- Call the tools directly when the next step depends on what you will see.",
        "- Look at the images a program returns before you decide the next program.",
    )
    assert prompt == p3
    assert f"\n\n{FORCED_WORKSPACE}\n\n## Pick, carry, place\n" in prompt


@pytest.mark.parametrize("toolset", [V1_2_4_PROGRAMS, V1_2_4_FORCED])
def test_programs_prompts_are_checked_against_their_toolset(toolset):
    other = V1_2_4_FORCED if toolset == V1_2_4_PROGRAMS else V1_2_4_PROGRAMS
    assert dt.is_system_prompt(toolset, dt.system_prompt(toolset))
    assert dt.is_system_prompt(toolset, dt.system_prompt(toolset, skills=SKILLS))
    assert not dt.is_system_prompt(toolset, dt.system_prompt(V1_2_4))
    assert not dt.is_system_prompt(toolset, dt.system_prompt(other))
    assert not dt.is_system_prompt(V1_2_4, dt.system_prompt(toolset))
    # Without the general tools there are no programs: the prompt is v1.2.4's.
    robot_only = dt.system_prompt(toolset, general_tools=False)
    assert robot_only == dt.system_prompt(V1_2_4, general_tools=False)
    assert dt.is_system_prompt(toolset, robot_only)


# ---------------------------------------------------------------------------
# General baselines on P1 (robodojo_general_v1_2_4)
# ---------------------------------------------------------------------------

GENERAL = dt.TOOLSET_GENERAL_V1_2_4_ID
# P1's "Workspace and programs" with only what says how the workspace works.
GENERAL_WORKSPACE = """## Workspace and programs
- The working directory is /workspace. You can write only under notes/ and
  scripts/. There is no network.
- Use read to examine files instead of cat or sed. Use write only for new files or
  complete rewrites. Use edit for targeted changes.
- Use bash for file operations like ls, grep and find, and to run programs. Run a
  short program in the same call, without a file:
    python - <<'EOF'
    from robot import move, grasp
    ...
    EOF
  Save a program under scripts/ only when you will run it again.
- In a program, `from robot import observe, locate, move, grasp, release, wait`
  gives functions with the same keyword arguments as the tools of the same names.
  Each returns the tool's result as a dict, for example r["stop_reason"],
  r["arms"]["left"]["pose"], r["arms"]["left"]["opening_m"] and, after grasp,
  r["arms"]["left"]["contact"]. The module also has above(point, height),
  distance(a, b) and top_down_pose(point, yaw). numpy and scipy are installed.
  Every call uses control steps and time exactly as the tool does.
- A program sees numbers, not images. When it returns you get what it printed and
  the newest camera images.
- A program is stopped after the first grasp without contact or the first move that
  ends unreachable or stalled more than 1.5 cm from its target."""


def _sections(prompt):
    return [part.split("\n", 1)[0] for part in prompt.split("\n\n## ")]


def test_general_toolset_is_p1_apart_from_the_prompt():
    assert GENERAL in dt.V1_2_1_TOOLSET_IDS and GENERAL in dt.TOOLSET_IDS
    assert GENERAL in dt.V1_FAMILY_TOOLSET_IDS and GENERAL in dt.PROGRAM_STOP_TOOLSET_IDS
    assert GENERAL not in dt.V1_2_4_PROGRAMS_TOOLSET_IDS
    assert GENERAL not in dt.SINGLE_VIEW_TOOLSET_IDS and GENERAL not in dt.VLA_TOOLSET_IDS
    assert dt.DEFAULT_TOOLSET_ID == V1_2_4_PROGRAMS
    assert dt.TOOL_IDS_BY_TOOLSET[GENERAL] == dt.TOOL_IDS_BY_TOOLSET[V1_2_4_PROGRAMS]
    assert dt.REQUIRED_TOOL_IDS_BY_TOOLSET[GENERAL] == ()
    assert dt.SPECS_BY_TOOLSET[GENERAL] == dt.SPECS_BY_TOOLSET[V1_2_4_PROGRAMS]
    assert dt.toolset_behavior(GENERAL) == dt.toolset_behavior(V1_2_4_PROGRAMS)
    identity = dt.toolset_identity(GENERAL)
    assert identity["toolset"] == GENERAL and identity["version"] == "v1.2.4"
    assert identity["sha256"] != dt.toolset_identity(V1_2_4_PROGRAMS)["sha256"]


def test_general_prompt_is_p1_without_the_workflow():
    p1 = dt.system_prompt(V1_2_4_PROGRAMS)
    prompt = dt.system_prompt(GENERAL)
    assert prompt == dt.build_system_prompt_general()
    pick = p1[p1.index("\n\n## Pick, carry, place\n") : p1.index("\n\n## Recover\n")]
    assert PICK_LINE in pick
    assert prompt == _replace_once(
        _replace_once(p1, PROGRAMS_WORKSPACE, GENERAL_WORKSPACE), pick, ""
    )
    assert _sections(prompt) == [
        _sections(p1)[0],
        "Robot and scene",
        "Work from evidence",
        "Locate",
        "Workspace and programs",
        "Recover",
        "Finish",
    ]
    assert "Pick, carry, place" not in prompt and "Steps 1 to 4" not in prompt
    assert "One of your turns" not in prompt


def test_general_prompt_without_the_general_tools_is_v1_2_4_without_the_pick_steps():
    v1_2_4 = dt.system_prompt(V1_2_4, general_tools=False)
    prompt = dt.system_prompt(GENERAL, general_tools=False)
    pick = v1_2_4[v1_2_4.index("\n\n## Pick, carry, place\n") : v1_2_4.index("\n\n## Recover\n")]
    assert prompt == _replace_once(v1_2_4, pick, "")
    assert _sections(prompt)[1:] == [
        "Robot and scene",
        "Work from evidence",
        "Locate",
        "Recover",
        "Finish",
    ]
    assert "program" not in prompt and "workspace" not in prompt.lower()


def test_general_prompts_are_checked_against_their_toolset():
    for general_tools in (True, False):
        prompt = dt.system_prompt(GENERAL, general_tools=general_tools)
        assert dt.is_system_prompt(GENERAL, prompt)
        assert not dt.is_system_prompt(V1_2_4_PROGRAMS, prompt) and not dt.is_system_prompt(
            V1_2_4, prompt
        )
        assert not dt.is_system_prompt(
            GENERAL, dt.system_prompt(V1_2_4_PROGRAMS, general_tools=general_tools)
        )
    # Skills belong to the method: the general toolset lists none.
    with pytest.raises(ValueError, match="has no skills"):
        dt.system_prompt(GENERAL, skills=SKILLS)
    prompt_with_skills = dt.system_prompt(GENERAL).replace(
        "\n\n## Recover",
        f"\n\n{dt._V1_SKILLS}\n{dt.skills_text(SKILLS)}\n\n## Recover",
    )
    assert not dt.is_system_prompt(GENERAL, prompt_with_skills)
