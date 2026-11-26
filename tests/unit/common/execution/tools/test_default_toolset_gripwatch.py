"""robodojo_default_v1_2_4_gripwatch: v1.2.4 plus slip and residual numbers (C6)."""

from dataclasses import replace

import pytest

from alphaapollo.domains.robotics.runtime import BackendRobotEpisode, EpisodeResetContext
from alphaapollo.domains.robotics.runtime.backends.robodojo import RoboDojoBackend
from alphaapollo.domains.robotics.tools import default_toolset as dt
from alphaapollo.tool_execution.workspace import ArtifactStore
from tests.unit.common.execution.robotics.test_robodojo_backend import task
from tests.unit.common.execution.tools.test_default_toolset import SKILLS, GripperRPC, call, walk
from tests.unit.common.execution.tools.test_default_toolset_v1_2_1 import BlockedRPC

V1_2_4 = dt.TOOLSET_V1_2_4_ID
GRIPWATCH = dt.TOOLSET_V1_2_4_GRIPWATCH_ID
GRIP_KEYS = {"opening_change_since_grasp_m", "slip_suspected"}
NEW_KEYS = {*GRIP_KEYS, "position_residual_m"}


def _rig(tmp_path, toolset, rpc=None):
    rpc = rpc or GripperRPC()
    backend = RoboDojoBackend(client=rpc, artifact_store=ArtifactStore(tmp_path / "artifacts"))
    episode = BackendRobotEpisode(
        backend=backend, task=task(), reset_context=EpisodeResetContext("apollo", 3, 7)
    )
    episode.reset()
    return rpc, episode, dt.DefaultToolset(episode, behavior=dt.toolset_behavior(toolset))


@pytest.fixture
def rig(tmp_path):
    rpc, episode, tools = _rig(tmp_path, GRIPWATCH)
    yield rpc, tools
    episode.close()


def _nudge(tools, arm="left", dz=0.01):
    """A short move of one arm: the held object's fingers follow the fake gripper."""

    _, state = call(tools, "observe")
    pose = state["arms"][arm]["pose"]
    return call(
        tools, "move", targets=[{"arm": arm, "pose": [*pose[:2], pose[2] + dz, *pose[3:]]}]
    )[1]


def _watch(arm_block):
    return {key: arm_block[key] for key in GRIP_KEYS & set(arm_block)}


# ---------------------------------------------------------------------------
# Identity, prompt and the toolsets that stay unchanged
# ---------------------------------------------------------------------------


def test_gripwatch_is_v1_2_4_with_one_flag():
    assert GRIPWATCH in dt.V1_2_1_TOOLSET_IDS and GRIPWATCH in dt.TOOLSET_IDS
    assert GRIPWATCH in dt.V1_FAMILY_TOOLSET_IDS and GRIPWATCH in dt.PROGRAM_STOP_TOOLSET_IDS
    assert dt.TOOL_IDS_BY_TOOLSET[GRIPWATCH] == dt.TOOL_IDS
    assert dt.REQUIRED_TOOL_IDS_BY_TOOLSET[GRIPWATCH] == ()
    assert dt.toolset_behavior(GRIPWATCH) == replace(dt.toolset_behavior(V1_2_4), grip_watch=True)
    assert dt.SPECS_BY_TOOLSET[GRIPWATCH] == dt.SPECS_BY_TOOLSET[V1_2_4]
    identity = dt.toolset_identity(GRIPWATCH)
    assert identity["version"] == "v1.2.4" and identity["toolset"] == GRIPWATCH
    assert dt.SLIP_SUSPECT_CLOSING_M == pytest.approx(0.002)


def test_no_other_toolset_watches_the_grip():
    for toolset in dt.TOOLSET_IDS:
        if toolset != GRIPWATCH:
            assert not dt.toolset_behavior(toolset).grip_watch, toolset
            for spec in dt.SPECS_BY_TOOLSET[toolset].values():
                assert "slip_suspected" not in spec.description
                assert "position_residual_m" not in spec.description


@pytest.mark.parametrize("general_tools", [True, False])
@pytest.mark.parametrize("skills", [None, SKILLS])
def test_gripwatch_prompt_adds_one_sentence_to_work_from_evidence(skills, general_tools):
    if skills and not general_tools:
        pytest.skip("skills need the general tools")
    base = dt.system_prompt(V1_2_4, general_tools=general_tools, skills=skills)
    new = dt.system_prompt(GRIPWATCH, general_tools=general_tools, skills=skills)
    assert new != base
    assert new.replace(f"\n{dt._GRIPWATCH_EVIDENCE}", "", 1) == base
    evidence = new[new.index("## Work from evidence") : new.index("## Locate")]
    assert dt._GRIPWATCH_EVIDENCE in evidence
    assert f"{dt.SLIP_SUSPECT_CLOSING_M * 1000:g} mm or more" in dt._GRIPWATCH_EVIDENCE
    assert dt.is_system_prompt(GRIPWATCH, new)
    assert not dt.is_system_prompt(GRIPWATCH, base)
    assert not dt.is_system_prompt(V1_2_4, new)
    for toolset in dt.V1_FAMILY_TOOLSET_IDS:
        if toolset == GRIPWATCH:
            continue
        toolset_skills = skills
        if toolset == dt.TOOLSET_GENERAL_V1_2_4_ID and skills:
            with pytest.raises(ValueError, match="has no skills"):
                dt.system_prompt(toolset, general_tools=general_tools, skills=skills)
            toolset_skills = None
        text = dt.system_prompt(toolset, general_tools=general_tools, skills=toolset_skills)
        assert "slip_suspected" not in text and "position_residual_m" not in text


def _session(tmp_path, toolset):
    """One scripted hold on ``toolset``: grasp, carry, slip, release, and a blocked move."""

    rpc, episode, tools = _rig(tmp_path / toolset, toolset, BlockedRPC())
    receipts = []
    try:
        rpc.object_width_m["left"] = 0.03
        receipts.append(call(tools, "grasp", arms=["left"])[1])
        receipts.append(_nudge(tools))
        rpc.object_width_m["left"] = 0.027
        receipts.append(_nudge(tools))
        receipts.append(call(tools, "observe")[1])
        receipts.append(call(tools, "release", arms=["left"])[1])
        _, start = call(tools, "observe")
        pose = start["arms"]["left"]["pose"]
        rpc.floor_z = rpc.positions[0][2] - 0.10 + 0.012
        goal = [*pose[:2], pose[2] - 0.10, *pose[3:]]
        receipts.append(call(tools, "move", targets=[{"arm": "left", "pose": goal}])[1])
        receipts.append(call(tools, "wait", steps=2)[1])
    finally:
        episode.close()
    return receipts


def _strip(value):
    if isinstance(value, dict):
        return {key: _strip(item) for key, item in value.items() if key not in NEW_KEYS}
    if isinstance(value, list):
        return [_strip(item) for item in value]
    return value


def test_v1_2_4_results_are_gripwatch_results_without_the_new_fields(tmp_path):
    base = _session(tmp_path, V1_2_4)
    new = _session(tmp_path, GRIPWATCH)
    assert not NEW_KEYS & set(walk(base))
    assert NEW_KEYS <= set(walk(new))
    assert [_strip(receipt) for receipt in new] == base


# ---------------------------------------------------------------------------
# Field computation
# ---------------------------------------------------------------------------


def test_a_held_object_reports_its_closing_and_a_slip(rig):
    rpc, tools = rig
    rpc.object_width_m["left"] = 0.03
    _, grasped = call(tools, "grasp", arms=["left"])
    left = grasped["arms"]["left"]
    assert left["contact"] is True and left["opening_m"] == pytest.approx(0.03)
    # The hold starts after the grasp result; the free arm never reports one.
    assert not _watch(left) and not _watch(grasped["arms"]["right"])
    carried = _nudge(tools)
    assert _watch(carried["arms"]["left"]) == {
        "opening_change_since_grasp_m": 0.0,
        "slip_suspected": False,
    }
    assert not _watch(carried["arms"]["right"])
    # 1.9 mm narrower: reported, not yet suspected.
    rpc.object_width_m["left"] = 0.0281
    assert _watch(_nudge(tools)["arms"]["left"]) == {
        "opening_change_since_grasp_m": -0.0019,
        "slip_suspected": False,
    }
    # 2 mm: suspected, and in every arms block (observe included) while it holds.
    rpc.object_width_m["left"] = 0.028
    assert _watch(_nudge(tools)["arms"]["left"]) == {
        "opening_change_since_grasp_m": -0.002,
        "slip_suspected": True,
    }
    _, state = call(tools, "observe")
    assert state["arms"]["left"]["slip_suspected"] is True
    # Fingers pushed apart (the object turned): positive change, no slip.
    rpc.object_width_m["left"] = 0.035
    assert _watch(_nudge(tools)["arms"]["left"]) == {
        "opening_change_since_grasp_m": 0.005,
        "slip_suspected": False,
    }


def test_release_ends_the_hold(rig):
    rpc, tools = rig
    rpc.object_width_m["left"] = 0.03
    call(tools, "grasp", arms=["left"])
    rpc.object_width_m["left"] = 0.02
    assert _nudge(tools)["arms"]["left"]["slip_suspected"] is True
    _, released = call(tools, "release", arms=["left"])
    assert not _watch(released["arms"]["left"])
    assert not _watch(_nudge(tools)["arms"]["left"])
    _, state = call(tools, "observe")
    assert not _watch(state["arms"]["left"])


def test_a_regrasp_starts_a_new_reference_and_one_without_contact_ends_the_hold(rig):
    rpc, tools = rig
    rpc.object_width_m["left"] = 0.03
    call(tools, "grasp", arms=["left"])
    rpc.object_width_m["left"] = 0.025
    assert _nudge(tools)["arms"]["left"]["slip_suspected"] is True
    # Grasping again (without a release) measures from the new grasp.
    call(tools, "grasp", arms=["left"])
    assert _watch(_nudge(tools)["arms"]["left"]) == {
        "opening_change_since_grasp_m": 0.0,
        "slip_suspected": False,
    }
    # A grasp that closes on nothing holds nothing.
    rpc.object_width_m["left"] = None
    _, empty = call(tools, "grasp", arms=["left"])
    assert empty["arms"]["left"]["contact"] is False
    assert not _watch(_nudge(tools)["arms"]["left"])


def test_both_arms_are_watched_separately(rig):
    rpc, tools = rig
    rpc.object_width_m.update(left=0.03, right=0.05)
    _, grasped = call(tools, "grasp", arms=["left", "right"])
    assert grasped["arms"]["left"]["contact"] and grasped["arms"]["right"]["contact"]
    rpc.object_width_m["right"] = 0.046
    _, state = call(tools, "observe")
    assert _watch(state["arms"]["left"]) == {
        "opening_change_since_grasp_m": 0.0,
        "slip_suspected": False,
    }
    # observe runs no control step: the fingers have not followed yet.
    assert state["arms"]["right"]["opening_change_since_grasp_m"] == 0.0
    moved = _nudge(tools, arm="right")
    assert _watch(moved["arms"]["right"]) == {
        "opening_change_since_grasp_m": -0.004,
        "slip_suspected": True,
    }
    assert moved["arms"]["left"]["slip_suspected"] is False
    # Releasing one arm keeps the other's hold, in the release result too.
    _, released = call(tools, "release", arms=["left"])
    assert not _watch(released["arms"]["left"])
    assert released["arms"]["right"]["slip_suspected"] is True
    # A grasp of one arm leaves the other's reference alone.
    rpc.object_width_m["left"] = 0.03
    _, again = call(tools, "grasp", arms=["left"])
    assert again["arms"]["right"]["opening_change_since_grasp_m"] == -0.004


def test_move_reports_the_signed_residual_to_its_target(tmp_path):
    rpc, episode, tools = _rig(tmp_path, GRIPWATCH, BlockedRPC())
    try:
        _, start = call(tools, "observe")
        pose = start["arms"]["left"]["pose"]
        goal = [*pose[:2], pose[2] - 0.10, *pose[3:]]
        # The site stops 12 mm above the goal (something under it).
        rpc.floor_z = rpc.positions[0][2] - 0.10 + 0.012
        _, receipt = call(tools, "move", targets=[{"arm": "left", "pose": goal}])
        left = receipt["arms"]["left"]
        dx, dy, dz = left["position_residual_m"]
        assert dz == pytest.approx(0.012, abs=1e-3) and abs(dx) < 1e-3 and abs(dy) < 1e-3
        assert (dx * dx + dy * dy + dz * dz) ** 0.5 == pytest.approx(
            left["position_error_m"], abs=2e-4
        )
        # Only the moved arms carry one.
        assert "position_residual_m" not in receipt["arms"]["right"]
    finally:
        episode.close()


def test_unexecuted_gripper_calls_and_policy_resync_do_not_leave_false_references(rig):
    rpc, tools = rig
    # An unexecuted grasp on an open empty hand must not record its 0.088 m gap as a hold.
    _, timed_out = call(tools, "grasp", timeout_s=1e-12, arms=["left"])
    assert timed_out["executed"] is False and timed_out["stop_reason"] == "timeout"
    _, state = call(tools, "observe")
    assert not _watch(state["arms"]["left"])

    # Once holding, an unexecuted release or grasp keeps the existing hold intact.
    rpc.object_width_m["left"] = 0.03
    call(tools, "grasp", arms=["left"])
    rpc.object_width_m["left"] = 0.027
    moved = _nudge(tools)
    assert moved["arms"]["left"]["slip_suspected"] is True
    _, timed_out = call(tools, "release", timeout_s=1e-12, arms=["left"])
    assert timed_out["executed"] is False and timed_out["stop_reason"] == "timeout"
    _, state = call(tools, "observe")
    assert _watch(state["arms"]["left"]) == {
        "opening_change_since_grasp_m": -0.003,
        "slip_suspected": True,
    }
    _, timed_out = call(tools, "grasp", timeout_s=1e-12, arms=["left"])
    assert timed_out["executed"] is False and timed_out["stop_reason"] == "timeout"
    _, state = call(tools, "observe")
    assert state["arms"]["left"]["slip_suspected"] is True

    # Policy resync clears pre-policy grasp references so later results do not read stale holds.
    tools._resync_gripper_intent()
    _, state = call(tools, "observe")
    assert not _watch(state["arms"]["left"])
