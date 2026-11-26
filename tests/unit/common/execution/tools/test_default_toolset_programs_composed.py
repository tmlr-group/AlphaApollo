"""Composed P1 toolsets: programs x {vla, single_view, single_view_vla}."""

import hashlib

import pytest

from alphaapollo.domains.robotics.tools import default_toolset as dt
from tests.unit.common.execution.tools.test_default_toolset import SKILLS, call

P1 = dt.TOOLSET_V1_2_4_PROGRAMS_ID
P1_VLA = dt.TOOLSET_V1_2_4_PROGRAMS_VLA_ID
P1_SV = dt.TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_ID
P1_SV_VLA = dt.TOOLSET_V1_2_4_PROGRAMS_SINGLE_VIEW_VLA_ID
COMPOSED = (P1_VLA, P1_SV, P1_SV_VLA)

# Byte-for-byte fingerprints of P1 (robodojo_default_v1_2_4_programs) on origin/main (52505cbd6).
P1_MAIN_IDENTITY_SHA256 = "5100d3732eaaa429af84ec5ec629d61b6a4f1e2f839a4b1eb0b76dbcfebf522a"
P1_MAIN_IDENTITY_NO_GEN_SHA256 = "127a5ecda6066d68ea6d15213ce8f4aefc43e11a7b3159202a3ff2fc279c9236"
P1_MAIN_PROMPT_SHA256 = "951d30538822991eda56eb9d2e2347ccb083c5b0c6fa5425a4a39b462baca3e3"

PICK_END = "Choose the motion the task asks for."
VLA_LINES = (
    "vla_act lets a learned policy attempt the task or one step of it; it reports no\n"
    "result, so check the images and measure again before you continue by hand."
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_p1_default_fingerprint_matches_origin_main_byte_for_byte():
    assert dt.DEFAULT_TOOLSET_ID == P1
    assert _sha256(dt.system_prompt(P1)) == P1_MAIN_PROMPT_SHA256
    assert dt.toolset_identity(P1) == {
        "toolset": P1,
        "version": "v1.2.4",
        "sha256": P1_MAIN_IDENTITY_SHA256,
        "general_tools": ["read", "bash", "edit", "write"],
        "skills": [],
    }
    assert dt.toolset_identity(P1, general_tools=False)["sha256"] == P1_MAIN_IDENTITY_NO_GEN_SHA256
    assert dt.SPECS_BY_TOOLSET[P1] == dt.SPECS_BY_TOOLSET[dt.TOOLSET_V1_2_4_ID]
    assert dt.toolset_behavior(P1) == dt.V1_2_4_BEHAVIOR


def test_composed_ids_appear_in_every_table_without_duplicates():
    assert len(dt.TOOLSET_IDS) == len(set(dt.TOOLSET_IDS))
    assert len(dt.V1_FAMILY_TOOLSET_IDS) == len(set(dt.V1_FAMILY_TOOLSET_IDS))
    assert len(dt.PROGRAM_STOP_TOOLSET_IDS) == len(set(dt.PROGRAM_STOP_TOOLSET_IDS))
    for toolset in COMPOSED:
        assert toolset in dt.TOOLSET_IDS
        assert toolset in dt.V1_FAMILY_TOOLSET_IDS
        assert toolset in dt.V1_2_1_TOOLSET_IDS
        assert toolset in dt.V1_2_4_PROGRAMS_TOOLSET_IDS
        assert toolset in dt.PROGRAM_STOP_TOOLSET_IDS
        assert toolset not in dt.V1_1_PROMPT_TOOLSET_IDS
        assert toolset in dt.TOOL_IDS_BY_TOOLSET
        assert toolset in dt.REQUIRED_TOOL_IDS_BY_TOOLSET
        assert dt.V1_2_1_VERSION_BY_TOOLSET[toolset] == "v1.2.4"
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
    for vla in (P1_VLA, P1_SV_VLA):
        assert "vla_act" in dt.SPECS_BY_TOOLSET[vla]


@pytest.mark.parametrize("general_tools, skills", [(True, None), (False, None), (True, SKILLS)])
def test_composed_prompts_are_p1_prompt_plus_only_new_lines(general_tools, skills):
    p1_prompt = dt.system_prompt(P1, general_tools=general_tools, skills=skills)
    v1_1_vla_prompt = dt.system_prompt(
        dt.TOOLSET_V1_1_VLA_ID, general_tools=general_tools, skills=skills
    )

    sv_prompt = dt.system_prompt(P1_SV, general_tools=general_tools, skills=skills)
    assert sv_prompt == p1_prompt
    assert dt.is_system_prompt(P1_SV, sv_prompt)

    expected_vla = p1_prompt.replace(PICK_END, f"{PICK_END}\n{VLA_LINES}")
    for toolset in (P1_VLA, P1_SV_VLA):
        prompt = dt.system_prompt(toolset, general_tools=general_tools, skills=skills)
        assert prompt == expected_vla
        assert prompt == dt.build_system_prompt_v1_2_4_programs(
            skills, general_tools=general_tools, vla=True
        )
        assert prompt != v1_1_vla_prompt
        if general_tools:
            # Must keep P1's heredoc / programs guidance, not fall back to v1.1 prompt.
            assert "python - <<'EOF'" in prompt
            assert "Steps 1 to 4 fit one program" in prompt
        assert dt.is_system_prompt(toolset, prompt)
        assert not dt.is_system_prompt(toolset, p1_prompt)
        assert not dt.is_system_prompt(P1, prompt)
        assert not dt.is_system_prompt(dt.TOOLSET_V1_1_VLA_ID, prompt)


def test_b2_single_view_locate_spec_keeps_v1_2_4_features_and_single_view():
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

    from tests.unit.common.execution.tools.test_default_toolset_v1_2_1 import _two_view_rig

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

        # 4 marks + outline=True -> v1.2.4 multi-point outline still works (and labels two_view)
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
        # Legacy v1.1 single-view (locate_several=False) still rejects 2 marks in the same camera
        tools.behavior = dt.toolset_behavior(dt.TOOLSET_V1_1_SINGLE_VIEW_ID)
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
