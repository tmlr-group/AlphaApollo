"""Composed P1 toolsets: programs x {vla, single_view, single_view_vla} and B1 VLA flags."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.tools import default_toolset as dt
from tests.unit.common.execution.tools.test_default_toolset import SKILLS, call
from tests.unit.common.execution.tools.test_default_toolset import rig as rig


class FakePolicy:
    """Minimal fake VLA policy that holds both arms still."""

    def __init__(self) -> None:
        self.instructions: list[str] = []

    def predict(self, request):
        from alphacore.generation.vla.result import VLAResult

        from alphaapollo.domains.robotics.runtime import RobotAction

        self.instructions.append(request.instruction)
        observation = request.observation
        targets = {
            arm: {
                "position": list(observation.arms[arm].end_effector_position_m),
                "quaternion_xyzw": list(observation.arms[arm].end_effector_quaternion_xyzw),
                "gripper_closed": False,
            }
            for arm in dt.ARMS
        }
        action = RobotAction(
            kind="eef_pose", arguments={"targets": targets}, provenance={"provider": "fake-vla"}
        )
        return VLAResult(actions=(action,) * min(4, request.max_actions), provider="fake-vla")


P1 = dt.TOOLSET_PROGRAMS_ID
P1_VLA = dt.TOOLSET_PROGRAMS_VLA_ID
P1_SV = dt.TOOLSET_PROGRAMS_SINGLE_VIEW_ID
P1_SV_VLA = dt.TOOLSET_PROGRAMS_SINGLE_VIEW_VLA_ID
COMPOSED = (P1_VLA, P1_SV, P1_SV_VLA)

# Recorded P1 fingerprints before the role-name/schema migration remain historical evidence.
P1_MAIN_IDENTITY_SHA256 = "5100d3732eaaa429af84ec5ec629d61b6a4f1e2f839a4b1eb0b76dbcfebf522a"
P1_MAIN_IDENTITY_NO_GEN_SHA256 = "127a5ecda6066d68ea6d15213ce8f4aefc43e11a7b3159202a3ff2fc279c9236"
P1_MAIN_PROMPT_SHA256 = "951d30538822991eda56eb9d2e2347ccb083c5b0c6fa5425a4a39b462baca3e3"


def _historical_identity(name):
    fixture = Path(__file__).with_name("fixtures") / "robotics_identity_before_role_rename.json"
    record = json.loads(fixture.read_text())["records"][name]
    assert _sha256(json.dumps(record["payload"], sort_keys=True)) == record["identity"]["sha256"]
    return record


PICK_END = "Choose the motion the task asks for."
VLA_LINES_GATED = (
    "For continuous non-pick-and-place tasks (such as pushing, pressing or folding soft,\n"
    "deformable material), delegate the task to vla_act from the initial state in\n"
    "consecutive calls (max_actions: 100) and inspect the images after each call; do not\n"
    "mix manual move/grasp on deformable material unless finishing or clearing. For rigid\n"
    "pick-and-place tasks, do not call vla_act — stay on locate, move, grasp and release."
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_p1_default_fingerprint_matches_origin_main_byte_for_byte():
    historical = _historical_identity("p1-historical-general")
    robot_only = _historical_identity("p1-historical-robot")
    move = dt.SPECS_BY_TOOLSET[P1]["move"]
    old_description = historical["payload"]["tools"]["move"]
    assert old_description != move.description
    assert dt.DEFAULT_TOOLSET_ID == P1
    assert _sha256(dt.system_prompt(P1)) == P1_MAIN_PROMPT_SHA256
    assert _sha256(historical["payload"]["system_prompt"]) == P1_MAIN_PROMPT_SHA256
    assert historical["identity"] == {
        "toolset": "robodojo_default_v1_2_4_programs",
        "version": "v1.2.4",
        "sha256": P1_MAIN_IDENTITY_SHA256,
        "general_tools": ["read", "bash", "edit", "write"],
        "skills": [],
    }
    assert robot_only["identity"]["sha256"] == P1_MAIN_IDENTITY_NO_GEN_SHA256
    assert dt.SPECS_BY_TOOLSET[P1] == dt.SPECS_BY_TOOLSET[dt.TOOLSET_BASE_ID]
    assert dt.toolset_behavior(P1) == dt.BASE_BEHAVIOR
    for excluded in (
        "vla_reviewed",
        "vla_review_at_release",
        "vla_release_checks",
        "vla_grasp_check",
    ):
        assert not hasattr(dt.ToolBehavior, excluded)


@pytest.mark.parametrize(
    "general_tools,current_sha256,historical_sha256",
    [
        (
            True,
            "a28cd2b2732b9eb7842d97d88cc905853cb6097b103f3e4be8f98736326ebcfc",
            P1_MAIN_IDENTITY_SHA256,
        ),
        (
            False,
            "2d317a3d13f31977cfe1635ff85ea4054d324bf9a660fe1d7cbc6c1a53021db2",
            P1_MAIN_IDENTITY_NO_GEN_SHA256,
        ),
    ],
)
def test_p1_general_description_has_its_own_identity(
    general_tools, current_sha256, historical_sha256
):
    record = _historical_identity("p1-generic-general" if general_tools else "p1-generic-robot")
    identity = record["identity"]
    assert identity == {
        "toolset": "robodojo_default_v1_2_4_programs",
        "version": "v1.2.4",
        "sha256": current_sha256,
        "general_tools": ["read", "bash", "edit", "write"] if general_tools else [],
        "skills": [],
    }
    assert identity["sha256"] != historical_sha256
    assert record["payload"]["tools"] == {
        name: spec.description for name, spec in dt.SPECS_BY_TOOLSET[P1].items()
    }


@pytest.mark.parametrize(
    "general_tools,expected",
    [
        (True, "3dc4726fe4374606f4225768915b57119d67c97bff0ca5172a831821dd41a84c"),
        (False, "6d948281ea8d0759ce7c6c3e56206b4aed2592f2ce00e4cf6c405d4f6a4c6c78"),
    ],
)
def test_p1_role_identity_uses_new_schema_and_refuses_old_id(general_tools, expected):
    record = _historical_identity("p1-generic-general" if general_tools else "p1-generic-robot")
    payload = dict(record["payload"])
    assert payload.pop("version") == "v1.2.4"
    assert _sha256(json.dumps(payload, sort_keys=True)) == expected
    assert dt.toolset_identity(P1, general_tools=general_tools) == {
        "toolset": "robodojo_programs",
        "sha256": expected,
        "general_tools": ["read", "bash", "edit", "write"] if general_tools else [],
        "skills": [],
    }
    assert expected != record["identity"]["sha256"]
    assert dt.system_prompt(P1, general_tools=general_tools) == payload["system_prompt"]
    with pytest.raises(ValueError, match="was renamed to 'robodojo_programs'"):
        dt.toolset_identity("robodojo_default_v1_2_4_programs", general_tools=general_tools)


def test_public_toolset_classification_aliases_preserve_imports_and_identity():
    from alphaapollo.domains.robotics.tools.default_toolset import (
        PROGRAM_STOP_TOOLSET_IDS,
        V1_2_1_TOOLSET_IDS,
        V1_FAMILY_TOOLSET_IDS,
    )

    for name, value in (
        ("PROGRAM_STOP_TOOLSET_IDS", PROGRAM_STOP_TOOLSET_IDS),
        ("V1_2_1_TOOLSET_IDS", V1_2_1_TOOLSET_IDS),
        ("V1_FAMILY_TOOLSET_IDS", V1_FAMILY_TOOLSET_IDS),
    ):
        assert name in dt.__all__
        assert value is dt.TOOLSET_IDS


def test_composed_ids_appear_in_every_table_without_duplicates():
    assert len(dt.TOOLSET_IDS) == len(set(dt.TOOLSET_IDS))
    assert len(dt.V1_FAMILY_TOOLSET_IDS) == len(set(dt.V1_FAMILY_TOOLSET_IDS))
    assert len(dt.PROGRAM_STOP_TOOLSET_IDS) == len(set(dt.PROGRAM_STOP_TOOLSET_IDS))
    for toolset in COMPOSED:
        assert toolset in dt.TOOLSET_IDS
        assert toolset in dt.V1_FAMILY_TOOLSET_IDS
        assert toolset in dt.V1_2_1_TOOLSET_IDS
        assert toolset in dt.PROGRAMS_TOOLSET_IDS
        assert toolset in dt.PROGRAM_STOP_TOOLSET_IDS
        assert toolset in dt.TOOL_IDS_BY_TOOLSET
        assert toolset in dt.REQUIRED_TOOL_IDS_BY_TOOLSET
        assert toolset in dt.SPECS_BY_TOOLSET
        assert toolset in dt.BEHAVIOR_BY_TOOLSET

    assert P1_VLA in dt.VLA_TOOLSET_IDS and P1_VLA not in dt.SINGLE_VIEW_TOOLSET_IDS
    assert P1_SV in dt.SINGLE_VIEW_TOOLSET_IDS and P1_SV not in dt.VLA_TOOLSET_IDS
    assert P1_SV_VLA in dt.SINGLE_VIEW_TOOLSET_IDS and P1_SV_VLA in dt.VLA_TOOLSET_IDS

    assert dt.TOOL_IDS_BY_TOOLSET[P1_VLA] == (*dt.TOOL_IDS[:-1], "vla_act", "finish")
    assert dt.TOOL_IDS_BY_TOOLSET[P1_SV] == dt.TOOL_IDS
    assert dt.TOOL_IDS_BY_TOOLSET[P1_SV_VLA] == (*dt.TOOL_IDS[:-1], "vla_act", "finish")

    assert dt.REQUIRED_TOOL_IDS_BY_TOOLSET[P1_VLA] == ("vla_act",)
    assert dt.REQUIRED_TOOL_IDS_BY_TOOLSET[P1_SV] == ("locate",)
    assert dt.REQUIRED_TOOL_IDS_BY_TOOLSET[P1_SV_VLA] == ("locate", "vla_act")

    for sv in (P1_SV, P1_SV_VLA):
        locate_spec = dt.SPECS_BY_TOOLSET[sv]["locate"]
        assert locate_spec.parameters["properties"]["points"]["minItems"] == 1
        assert locate_spec.parameters["properties"]["points"]["maxItems"] == 2 * dt.LOCATE_MAX_PAIRS
        assert "outline" in locate_spec.parameters["properties"]

    expected_vla_behavior = replace(
        dt.BASE_BEHAVIOR,
        vla_keep_policy_grip=True,
    )
    for vla in (P1_VLA, P1_SV_VLA):
        assert dt.toolset_behavior(vla) == expected_vla_behavior
        spec = dt.SPECS_BY_TOOLSET[vla]["vla_act"]
        assert spec is dt.VLA_ACT_GATED_SPEC
        assert set(spec.parameters["properties"]) == {"max_actions"}
        assert "- instruction:" not in spec.description
        assert '"holding"' in spec.description
        assert '"no_motion": both hands moved less than 1 cm for 30 steps' in spec.description
        assert "soft, deformable material" in spec.description
        assert "Do NOT use\nvla_act for rigid pick-and-place" in spec.description


@pytest.mark.parametrize("general_tools, skills", [(True, None), (False, None), (True, SKILLS)])
def test_composed_prompts_are_p1_prompt_plus_only_new_lines(general_tools, skills):
    p1_prompt = dt.system_prompt(P1, general_tools=general_tools, skills=skills)

    sv_prompt = dt.system_prompt(P1_SV, general_tools=general_tools, skills=skills)
    assert sv_prompt == p1_prompt
    assert dt.is_system_prompt(P1_SV, sv_prompt)

    expected_vla = p1_prompt.replace(PICK_END, f"{PICK_END}\n{VLA_LINES_GATED}")
    for toolset in (P1_VLA, P1_SV_VLA):
        prompt = dt.system_prompt(toolset, general_tools=general_tools, skills=skills)
        assert prompt == expected_vla
        assert prompt == dt.build_programs_system_prompt(
            skills, general_tools=general_tools, vla_lines=VLA_LINES_GATED
        )
        if general_tools:
            # Must keep P1's heredoc / programs guidance.
            assert "python - <<'EOF'" in prompt
            assert "Steps 1 to 4 fit one program" in prompt
        assert dt.is_system_prompt(toolset, prompt)
        assert not dt.is_system_prompt(toolset, p1_prompt)
        assert not dt.is_system_prompt(P1, prompt)


def test_b2_single_view_locate_spec_keeps_base_features_and_single_view():
    for sv in (P1_SV, P1_SV_VLA):
        spec = dt.SPECS_BY_TOOLSET[sv]["locate"]
        assert f"One camera (1 to {2 * dt.LOCATE_MAX_PAIRS} points" in spec.description
        assert 'method: "single_view"' in spec.description
        assert "green ring in the marked image" in spec.description
        assert f"list up to {dt.LOCATE_MAX_PAIRS} pairs of marks" in spec.description
        assert "Outline (optional" in spec.description
        assert spec.parameters["properties"]["points"]["minItems"] == 1
        assert spec.parameters["properties"]["points"]["maxItems"] == 2 * dt.LOCATE_MAX_PAIRS
        assert spec.parameters["properties"]["outline"] == {"type": "boolean"}


def test_b2_single_view_locate_supports_one_mark_batch_pairs_outline_and_faults(
    tmp_path, monkeypatch
):
    import numpy as np

    from tests.unit.common.execution.tools.test_default_toolset_base import _two_view_rig

    calls = []

    def fake_single_view(**kwargs):
        calls.append(kwargs)
        if kwargs["pixel"] == [10, 10]:
            raise ConnectionError("moge down")
        return {
            "valid": True,
            "point": [0.12 + 0.0001 * kwargs["pixel"][0], -0.05, 0.81],
        }

    episode, tools, point, marks_of = _two_view_rig(tmp_path, monkeypatch, P1_SV)
    try:
        tools._single_view = fake_single_view
        tools._single_view_faults = True
        tools._load_artifact = lambda ref: b"\x89PNG\r\n\x1a\nfake"

        # 1 mark -> single_view single-point receipt
        resp, receipt = call(tools, "locate", points=[{"camera": "head", "x": 320, "y": 240}])
        assert resp.exit_code == 0, receipt
        assert receipt["valid"] is True
        assert receipt["method"] == "single_view"
        assert receipt["point"] == [0.152, -0.05, 0.81]
        assert len(calls) == 1

        # Multiple marks in the same camera -> single_view batch receipt in one call
        resp, receipt = call(
            tools,
            "locate",
            points=[
                {"camera": "head", "x": 100, "y": 200},
                {"camera": "head", "x": 200, "y": 250},
                {"camera": "head", "x": 300, "y": 300},
            ],
        )
        assert resp.exit_code == 0, receipt
        assert receipt["method"] == "single_view"
        assert len(receipt["points"]) == 3
        assert all(p["valid"] for p in receipt["points"])
        assert len(resp.annotated) == 1 and resp.annotated[0][0] == "HEAD (MARKED)"
        assert len(calls) == 4

        # Single-view batch with outline=True -> rejected (outline needs two-view pairs)
        resp, receipt = call(
            tools,
            "locate",
            points=[
                {"camera": "head", "x": 100, "y": 200},
                {"camera": "head", "x": 200, "y": 250},
                {"camera": "head", "x": 300, "y": 300},
                {"camera": "head", "x": 400, "y": 350},
            ],
            outline=True,
        )
        assert resp.exit_code == 1 and "outline needs two or more pairs" in receipt["error"]

        # 1 mark with outline=True -> rejected
        resp, receipt = call(
            tools, "locate", points=[{"camera": "head", "x": 320, "y": 240}], outline=True
        )
        assert resp.exit_code == 1 and "outline needs two or more pairs" in receipt["error"]

        # 3 mixed-camera marks -> rejected with combined message
        resp, receipt = call(
            tools,
            "locate",
            points=[
                {"camera": "head", "x": 320, "y": 240},
                {"camera": "left_wrist", "x": 320, "y": 240},
                {"camera": "head", "x": 300, "y": 200},
            ],
        )
        assert resp.exit_code == 1
        assert f"1 to {2 * dt.LOCATE_MAX_PAIRS} marks in one camera" in receipt["error"]

        # 2 marks in different cameras -> two-view path still works
        resp, receipt = call(tools, "locate", points=marks_of(point))
        assert resp.exit_code == 0 and receipt["valid"] is True and receipt["method"] == "two_view"

        # 4 marks + outline=True -> the base multi-point outline still works (and labels two_view)
        ends = [point, point + np.asarray([0.06, 0.0, 0.0])]
        marks = [m for end in ends for m in marks_of(end)]
        resp, receipt = call(tools, "locate", points=marks, outline=True)
        assert resp.exit_code == 0 and receipt["method"] == "two_view"
        assert receipt["outline"]["length_m"] == pytest.approx(0.06, abs=0.01)

        # 2 marks in the same camera -> single-view batch on P1_SV
        resp, receipt = call(
            tools,
            "locate",
            points=[{"camera": "head", "x": 120, "y": 210}, {"camera": "head", "x": 220, "y": 260}],
        )
        assert resp.exit_code == 0 and receipt["method"] == "single_view"
        assert len(receipt["points"]) == 2 and all(p["valid"] for p in receipt["points"])

        # > 2 * LOCATE_MAX_PAIRS (9) marks in the same camera -> bad_argument
        too_many = [{"camera": "head", "x": 100 + i * 20, "y": 200} for i in range(9)]
        resp, receipt = call(tools, "locate", points=too_many)
        assert resp.exit_code == 1
        assert f"1 to {2 * dt.LOCATE_MAX_PAIRS} marks in one camera" in receipt["error"]

        # Mixed batch: valid + not_measured + service_fault short-circuits remaining marks
        def mixed_single_view(**kwargs):
            calls.append(kwargs)
            px = kwargs["pixel"]
            if px == [20, 20]:
                return {"valid": False, "reason": "no_depth"}
            if px == [10, 10]:
                raise ConnectionError("moge down")
            return {"valid": True, "point": [0.12, -0.05, 0.81]}

        tools._single_view = mixed_single_view
        before_calls = len(calls)
        before_audit = dict(tools.single_view_audit)
        resp, receipt = call(
            tools,
            "locate",
            points=[
                {"camera": "head", "x": 320, "y": 240},
                {"camera": "head", "x": 20, "y": 20},
                {"camera": "head", "x": 10, "y": 10},
                {"camera": "head", "x": 400, "y": 300},
            ],
        )
        assert resp.exit_code == 0 and receipt["method"] == "single_view"
        pts = receipt["points"]
        assert len(pts) == 4
        assert pts[0]["valid"] is True
        assert pts[1]["valid"] is False and pts[1]["reason"] == "no_depth"
        assert pts[2]["valid"] is False and pts[2]["error"] == "service_fault"
        assert pts[3]["valid"] is False and pts[3]["error"] == "service_fault"
        # Short-circuited after mark 3: only 3 HTTP calls and 1 service_fault recorded
        assert len(calls) - before_calls == 3
        assert tools.single_view_audit["calls"] - before_audit["calls"] == 3
        assert tools.single_view_audit["measured"] - before_audit["measured"] == 1
        assert tools.single_view_audit["not_measured"] - before_audit["not_measured"] == 1
        assert tools.single_view_audit["service_faults"] - before_audit["service_faults"] == 1
        # With locate_several=False, 2 marks in the same camera are still rejected.
        tools.behavior = replace(dt.BASE_BEHAVIOR, locate_several=False)
        resp, receipt = call(
            tools,
            "locate",
            points=[{"camera": "head", "x": 120, "y": 210}, {"camera": "head", "x": 220, "y": 260}],
        )
        assert resp.exit_code == 1 and "two different cameras" in receipt["error"]
    finally:
        episode.close()


def test_b2_single_view_plane_scale_handles_wide_depth_span_and_tilt():
    import importlib.util
    import math
    from pathlib import Path

    import numpy as np

    svc_path = (
        Path(__file__).resolve().parents[5] / "examples/robotics/services/single_view_locate.py"
    )
    spec = importlib.util.spec_from_file_location("single_view_locate", svc_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    h, w = 480, 640
    k = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    # Camera looking straight down from z=1.40 m (OpenCV +z points down -> world -z).
    e = np.eye(4)
    e[1, 1] = -1.0
    e[2, 2] = -1.0
    e[2, 3] = 1.40
    true_scale = 0.50
    # 52% table pixels at true depth (1.40 - 0.765)/true_scale with +-1.5% monocular tilt,
    # plus foreground arm / background outliers spanning 3x in scale.
    rng = np.random.default_rng(0)
    depth = np.full((h, w), (1.40 - 0.765) / true_scale, dtype=np.float64)
    tilt = np.linspace(-0.015, 0.015, h)[:, None]
    depth *= 1.0 + tilt + rng.normal(0.0, 0.005, size=(h, w))
    # 48% non-table pixels (arm near camera + far floor)
    depth[:230, :] = rng.uniform(0.3, 3.0, size=(230, w))
    scale = mod.plane_scale(depth, k, e, 0.765)
    assert scale is not None
    assert scale == pytest.approx(true_scale, rel=0.02)

    # Zero-noise flat table near every bin edge must never return None or shift by a bin.
    edges = np.linspace(math.log(0.05), math.log(20.0), 301)
    for edge in edges[1:-1]:
        s_target = math.exp(float(edge) - 1e-6)
        flat = np.full((80, 80), (1.40 - 0.765) / s_target, dtype=np.float64)
        got = mod.plane_scale(flat, k, e, 0.765)
        assert got is not None and got == pytest.approx(s_target, rel=1e-4)

    # < 50 valid samples -> None
    tiny = np.full((32, 32), (1.40 - 0.765) / 0.5, dtype=np.float64)
    assert mod.plane_scale(tiny, k, e, 0.765) is None

    # All-NaN or upward-looking camera -> None
    assert mod.plane_scale(np.full((h, w), np.nan), k, e, 0.765) is None
    e_up = np.eye(4)
    e_up[2, 3] = 1.40
    assert mod.plane_scale(np.full((h, w), 1.0), k, e_up, 0.765) is None

    # Uniformly dispersed depths (< 10% in any 3-bin window) -> None
    spread = np.exp(rng.uniform(math.log(0.06), math.log(15.0), size=(h, w)))
    assert mod.plane_scale(spread, k, e, 0.765) is None


class _LiftPolicy(FakePolicy):
    """Closes the left gripper and raises the left hand 1 cm per action."""

    def predict(self, request):
        from alphacore.generation.vla.result import VLAResult

        from alphaapollo.domains.robotics.runtime import RobotAction

        self.instructions.append(request.instruction)
        observation = request.observation
        targets = {}
        for arm in dt.ARMS:
            position = list(observation.arms[arm].end_effector_position_m)
            if arm == "left":
                position[2] += 0.01
            targets[arm] = {
                "position": position,
                "quaternion_xyzw": list(observation.arms[arm].end_effector_quaternion_xyzw),
                "gripper_closed": arm == "left",
            }
        action = RobotAction(
            kind="eef_pose", arguments={"targets": targets}, provenance={"provider": "fake-vla"}
        )
        return VLAResult(actions=(action,) * min(4, request.max_actions), provider="fake-vla")


class _PartialGripPolicy(FakePolicy):
    """Commands the left gripper to 0.55 of its range (Pi0.5 partial close)."""

    def predict(self, request):
        from alphacore.generation.vla.result import VLAResult

        from alphaapollo.domains.robotics.runtime import RobotAction
        from alphaapollo.domains.robotics.runtime.gripper_commands import (
            NUMERIC_GRIPPER_EEF_KIND,
        )

        self.instructions.append(request.instruction)
        observation = request.observation
        targets = {
            arm: {
                "position": list(observation.arms[arm].end_effector_position_m),
                "quaternion_xyzw": list(observation.arms[arm].end_effector_quaternion_xyzw),
                "gripper_command": 0.55 if arm == "left" else 1.0,
            }
            for arm in dt.ARMS
        }
        action = RobotAction(
            kind=NUMERIC_GRIPPER_EEF_KIND,
            arguments={"targets": targets},
            provenance={"provider": "fake-vla"},
        )
        return VLAResult(actions=(action,) * min(4, request.max_actions), provider="fake-vla")


def _gated_tools(rig, policy, behavior=None):
    from alphaapollo.domains.robotics.tools.vla import VLAActTool

    _, episode, _ = rig
    vla = VLAActTool(
        provider=policy,
        episode=episode,
        default_max_actions=dt.VLA_DEFAULT_ACTIONS,
        max_actions_limit=dt.VLA_MAX_ACTIONS,
        action_receipts=True,
    )
    tools = dt.DefaultToolset(
        episode,
        vla=vla,
        vla_task_instruction="native task instruction",
        provider=dt.PROVENANCE_PROVIDER,
        behavior=behavior or dt.toolset_behavior(P1_VLA),
    )
    tools._start()
    return tools


def test_vla_native_instruction_rejects_model_instruction_and_uses_task_instruction(rig):
    policy = FakePolicy()
    tools = _gated_tools(rig, policy)
    response, receipt = call(tools, "vla_act", instruction="pick up the cup", max_actions=10)
    assert response.exit_code == 1
    assert "takes no instruction" in receipt["error"]
    assert policy.instructions == []

    response, receipt = call(tools, "vla_act", max_actions=10)
    assert response.exit_code == 0, receipt
    assert set(policy.instructions) == {"native task instruction"}


def test_vla_phase_interrupts_stops_on_no_motion_after_still_segments(rig):
    policy = FakePolicy()
    tools = _gated_tools(rig, policy)
    response, receipt = call(tools, "vla_act", max_actions=60)
    assert response.exit_code == 0, receipt
    assert receipt["stop_reason"] == "no_motion"
    assert receipt["steps_used"] == dt.VLA_STALL_SEGMENTS * dt.VLA_HOLD_CHECK_ACTIONS == 30
    assert "holding_arm" not in receipt


def test_vla_phase_interrupts_stops_on_holding_only_when_object_is_lifted(rig):
    rpc, episode, _ = rig
    rpc.object_width_m["left"] = 0.03
    policy = _LiftPolicy()
    tools = _gated_tools(rig, policy)
    before = episode.status().episode_steps_used
    response, receipt = call(tools, "vla_act", max_actions=100)
    assert response.exit_code == 0, receipt
    assert receipt["stop_reason"] == "holding"
    assert receipt["holding_arm"] == "left"
    used = receipt["steps_used"]
    assert used == episode.status().episode_steps_used - before
    assert used % dt.VLA_HOLD_CHECK_ACTIONS == 0 and 0 < used < 100
    assert receipt["arms"]["left"]["opening_m"] > dt.CONTACT_MIN_OPENING_M
    assert tools._closed["left"] is True


def test_vla_phase_interrupts_does_not_report_holding_on_empty_close(rig):
    tools = _gated_tools(rig, _LiftPolicy())
    _, receipt = call(tools, "vla_act", max_actions=30)
    assert receipt["stop_reason"] == "max_actions" and receipt["steps_used"] == 30
    assert "holding_arm" not in receipt


@pytest.mark.parametrize("keep", [True, False])
def test_vla_keep_policy_grip_preserves_partial_close_across_handoff_to_move(rig, keep):
    rpc, _, _ = rig
    behavior = replace(dt.VLA_GATED_BEHAVIOR, vla_keep_policy_grip=keep)
    tools = _gated_tools(rig, _PartialGripPolicy(), behavior=behavior)
    call(tools, "vla_act", max_actions=10)
    if keep:
        assert tools._closed["left"] is True and tools._partial == {"left": 0.55}
    else:
        assert tools._closed["left"] is False and tools._partial == {}
    _, start = call(tools, "observe")
    left = [{"arm": "left", "pose": start["arms"]["left"]["pose"]}]
    call(tools, "move", targets=left, max_steps=1)
    if keep:
        assert rpc.numeric["left"] == 0.55
    else:
        assert rpc.commanded["left"] is False

    # Subsequent release() / grasp() clears _partial so stale 0.55 never leaks into later moves.
    if keep:
        call(tools, "release", arms=["left"])
        assert "left" not in tools._partial and tools._closed["left"] is False
        call(tools, "move", targets=left, max_steps=1)
        assert rpc.commanded["left"] is False
        # Re-establish partial grip then clear via grasp()
        call(tools, "vla_act", max_actions=10)
        assert tools._partial == {"left": 0.55}
        call(tools, "grasp", arms=["left"])
        assert "left" not in tools._partial and tools._closed["left"] is True


def test_vla_native_instruction_requires_non_empty_task_instruction(rig):
    from alphaapollo.domains.robotics.tools.vla import VLAActTool

    _, episode, _ = rig
    vla = VLAActTool(provider=FakePolicy(), episode=episode, action_receipts=True)
    for bad in (None, "", "   "):
        with pytest.raises(ValueError, match="vla_task_instruction"):
            dt.DefaultToolset(
                episode,
                vla=vla,
                vla_task_instruction=bad,
                provider=dt.PROVENANCE_PROVIDER,
                behavior=dt.toolset_behavior(P1_VLA),
            )


@pytest.mark.parametrize("budget", [15, 10])
def test_vla_hold_act_enforces_context_max_steps_without_budget_overrun(rig, budget):
    from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolRequest

    _, episode, _ = rig
    tools = _gated_tools(rig, _LiftPolicy())
    before = episode.status().episode_steps_used
    ctx = ExecutionContext(session_id="s", max_steps=budget)
    resp = tools.execute(
        ToolRequest(call_id="t", tool_id="vla_act", arguments={"max_actions": 50}), ctx
    )
    receipt = json.loads(resp.stdout)
    assert resp.exit_code == 0, receipt
    assert receipt["steps_used"] == budget
    assert episode.status().episode_steps_used - before == budget
    assert receipt["stop_reason"] == "no_steps_left"


def test_vla_hold_act_propagates_timeout_and_returns_clean_timeout_on_segment_2(rig):
    import json
    import time

    from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolRequest, ToolResponse

    _, episode, _ = rig
    tools = _gated_tools(rig, _LiftPolicy())
    seen_timeouts: list[float | None] = []
    real_vla = tools._vla

    class _SlowTimeoutVLA:
        def execute(self, sub_req, sub_ctx):
            seen_timeouts.append(sub_ctx.timeout_s)
            if len(seen_timeouts) == 1:
                time.sleep(0.05)
                return real_vla.execute(sub_req, sub_ctx)
            # Simulate VLAActTool raising TimeoutError before executing actions in segment 2
            return ToolResponse(
                call_id=sub_req.call_id,
                tool_id=sub_req.tool_id,
                stdout=json.dumps(
                    {
                        "error": "vla_act timeout budget exhausted",
                        "actions_executed": 0,
                        "progress_uncertain": False,
                    }
                ),
                stderr="",
                exit_code=1,
            )

    tools._vla = _SlowTimeoutVLA()
    ctx = ExecutionContext(session_id="s", timeout_s=0.3)
    resp = tools.execute(
        ToolRequest(call_id="t", tool_id="vla_act", arguments={"max_actions": 50}), ctx
    )
    receipt = json.loads(resp.stdout)
    assert resp.exit_code == 0, receipt
    assert receipt["stop_reason"] == "timeout"
    assert receipt["steps_used"] == dt.VLA_HOLD_CHECK_ACTIONS
    assert len(seen_timeouts) == 2
    assert seen_timeouts[0] is not None and seen_timeouts[1] is not None
    assert seen_timeouts[1] < seen_timeouts[0]


def test_vla_hold_act_episode_terminal_and_partial_final_segment_not_masked_by_no_motion(rig):
    import json

    from alphaapollo.tool_execution.tools.base import ExecutionContext, ToolRequest, ToolResponse

    # Case A: episode_terminal on segment 3 after 2 still segments -> episode_ended (not no_motion)
    tools = _gated_tools(rig, FakePolicy())
    real_vla = tools._vla
    calls = {"n": 0}

    class _TerminalOnThirdVLA:
        def execute(self, sub_req, sub_ctx):
            calls["n"] += 1
            if calls["n"] < 3:
                return real_vla.execute(sub_req, sub_ctx)
            return ToolResponse(
                call_id=sub_req.call_id,
                tool_id=sub_req.tool_id,
                stdout=json.dumps({"actions_executed": 1, "stop_reason": "episode_terminal"}),
                stderr="",
                exit_code=0,
            )

    tools._vla = _TerminalOnThirdVLA()
    resp, receipt = call(tools, "vla_act", max_actions=50)
    assert resp.exit_code == 0, receipt
    assert receipt["stop_reason"] == "episode_ended"
    assert receipt["steps_used"] == 21

    # Case B: non-multiple-of-10 max_actions (22) after 2 still segments -> max_actions
    tools2 = _gated_tools(rig, FakePolicy())
    resp2, receipt2 = call(tools2, "vla_act", max_actions=22)
    assert resp2.exit_code == 0, receipt2
    assert receipt2["stop_reason"] == "max_actions"
    assert receipt2["steps_used"] == 22

    # Case C: already-holding arm before vla_act stays still -> does not falsely report holding
    rpc, _, _ = rig
    rpc.object_width_m["left"] = 0.03
    tools3 = _gated_tools(rig, FakePolicy())
    call(tools3, "grasp", arms=["left"])
    resp3, receipt3 = call(tools3, "vla_act", max_actions=10)
    assert resp3.exit_code == 0, receipt3
    assert receipt3["stop_reason"] == "max_actions"
    assert "holding_arm" not in receipt3

    # Case D: P1_SV_VLA combines single-view locate + gated VLA behavior
    sv_vla_behavior = dt.toolset_behavior(P1_SV_VLA)
    assert sv_vla_behavior.locate_several is True
    assert sv_vla_behavior.vla_keep_policy_grip is True
    assert ExecutionContext(session_id="s").max_steps is None
    assert ToolRequest(call_id="t", tool_id="vla_act", arguments={}).tool_id == "vla_act"
