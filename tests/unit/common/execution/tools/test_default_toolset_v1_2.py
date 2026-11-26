"""robodojo_default_v1_2: v1.1 with the motion-profile and thin-object grasp changes."""

import pytest

from alphaapollo.domains.robotics.tools import default_toolset as dt
from tests.unit.common.execution.tools.test_default_toolset import SKILLS

V1_2 = dt.TOOLSET_V1_2_ID


def test_v1_2_ids_and_grants():
    assert dt.V1_2_TOOLSET_IDS == ("robodojo_default_v1_2",)
    assert V1_2 in dt.TOOLSET_IDS
    assert V1_2 in dt.V1_FAMILY_TOOLSET_IDS
    assert V1_2 in dt.PROGRAM_STOP_TOOLSET_IDS
    assert V1_2 not in dt.V1_1_PROMPT_TOOLSET_IDS
    assert V1_2 not in dt.SINGLE_VIEW_TOOLSET_IDS
    assert dt.TOOL_IDS_BY_TOOLSET[V1_2] == dt.TOOL_IDS
    assert dt.REQUIRED_TOOL_IDS_BY_TOOLSET[V1_2] == ()
    # v1.2 itself never became the default (v1.2.4 did, then P1 on v1.2.4).
    assert dt.DEFAULT_TOOLSET_ID == dt.TOOLSET_V1_2_4_PROGRAMS_ID


def test_v1_2_changes_only_move_and_grasp_and_one_paragraph_each():
    v1, v1_2 = dt.SPECS_BY_TOOLSET[dt.TOOLSET_V1_1_ID], dt.SPECS_BY_TOOLSET[V1_2]
    assert list(v1_2) == list(v1)
    changed = {tool for tool in v1 if v1[tool] != v1_2[tool]}
    assert changed == {"move", "grasp"}
    for tool in changed:
        # Same tool, schema and source; only the description differs.
        assert v1_2[tool].parameters == v1[tool].parameters
        assert v1_2[tool].source == v1[tool].source

    move, grasp = v1_2["move"].description, v1_2["grasp"].description
    assert move == v1["move"].description.replace(dt._PRECISION_V1, dt._PRECISION_V1_2)
    assert "For motion\n  close to contact or with a load." not in move
    assert 'carrying a held object and moving between\n  targets, uses "approach"' in move
    assert "needs 4 times as many control steps" in move
    assert grasp == v1["grasp"].description.replace(dt._CONTACT_V1, dt._CONTACT_V1_2)
    assert "false when they closed fully and nothing was grasped" not in grasp
    assert "closed to 4 mm or less" in grasp and "thinner than that" in grasp


def test_v1_2_numbers_come_from_the_constants(monkeypatch):
    assert dt._CONTACT_MM == f"{dt.CONTACT_MIN_OPENING_M * 1000:g}"
    ratio = dt.PROFILES["approach"]["step_m"] / dt.PROFILES["precision"]["step_m"]
    assert f"needs {ratio:g} times" in dt.MOVE_V1_2_DESCRIPTION


def test_v1_2_replacement_refuses_a_changed_v1_text():
    with pytest.raises(RuntimeError, match="has changed"):
        dt._v1_2_text("other text", dt._PRECISION_V1, dt._PRECISION_V1_2)


@pytest.mark.parametrize("skills", [None, SKILLS])
@pytest.mark.parametrize("general_tools", [True, False])
def test_v1_2_prompt_is_v1_1_with_the_new_pick_steps(skills, general_tools):
    if skills and not general_tools:
        pytest.skip("skills need the general tools")
    v1_1 = dt.system_prompt(dt.TOOLSET_V1_1_ID, general_tools=general_tools, skills=skills)
    v1_2 = dt.system_prompt(V1_2, general_tools=general_tools, skills=skills)
    assert v1_2 == v1_1.replace(dt._V1_PICK, dt._V1_2_PICK)
    assert v1_2 != v1_1
    assert v1_2 == dt.build_system_prompt_v1_2(skills, general_tools=general_tools)
    assert dt.is_system_prompt(V1_2, v1_2)
    assert not dt.is_system_prompt(V1_2, v1_1)
    assert not dt.is_system_prompt(dt.TOOLSET_V1_1_ID, v1_2)


def test_v1_2_pick_steps():
    pick = dt._V1_2_PICK
    assert 'Descend with profile "approach" to about 0.03 m above the grasp height' in pick
    assert "If contact is false and the images show the object between the fingers" in pick
    assert 'Carry with profile "approach"' in pick
    assert pick.endswith(dt._V1_PICK[dt._V1_PICK.index("Build the grasp pose") :])
    # The program rule of v1.1 (stop after the first grasp without contact) is unchanged.
    assert dt._V1_1_PROGRAMS in dt.system_prompt(V1_2)


def test_v1_2_identity_names_its_version_and_differs_from_v1_1():
    v1_1 = dt.toolset_identity(dt.TOOLSET_V1_1_ID)
    v1_2 = dt.toolset_identity(V1_2)
    assert v1_2["version"] == "v1.2"
    assert v1_2["sha256"] != v1_1["sha256"]
    assert v1_2["general_tools"] == list(dt.GENERAL_TOOL_IDS)
    without = dt.toolset_identity(V1_2, general_tools=False)
    assert without["sha256"] != v1_2["sha256"]
