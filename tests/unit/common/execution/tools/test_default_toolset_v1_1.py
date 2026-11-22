"""robodojo_default_v1_1: v1's tools with the v1.1 "Workspace and programs" section."""

import hashlib

import pytest

from alphaapollo.domains.robotics.tools import default_toolset as dt
from tests.unit.common.execution.tools.test_default_toolset import SKILLS

# The rule as decided for v1.1 (E1 analysis), before it is wrapped to the prompt's width.
PROGRAM_RULE = (
    "Write a program only for three or more robot operations whose targets all come from "
    "locate results you already have, for example the same pick and place for several "
    "measured objects. For one or two operations, call the tools directly; a program costs "
    "a turn like a tool call. Never put coordinates estimated from an image, or a search "
    "over guessed positions, into a program. Results are the same dicts as the tool "
    'results, for example r["stop_reason"] and r["arms"]["left"]["contact"]. A program is '
    "stopped after the first grasp without contact or the first move that ends stalled or "
    "unreachable; then look at the images and measure again before you continue."
)
REMOVED = (
    """- One of your turns takes far longer than one robot operation, and the episode has
  a time limit as well as a step limit. When the next several operations are
  already decided by what you have measured, write them as one program instead of
  calling them one by one: the same pick and place for several objects, another
  attempt after a failed grasp, a sequence whose branches you can state as
  conditions on the results.
- In a program, check the result of every operation that the next one depends on,
  and stop and print what you found as soon as a result is not what the plan
  assumed. Do not write the whole task as one program that never checks.
""",
    """
- Keep a short record in notes/ as you go: each object, where it must end up,
  whether that is confirmed, and the last measured positions.""",
)


def test_v1_1_ids_tools_and_descriptions_are_v1s():
    assert dt.V1_1_TOOLSET_IDS == ("robodojo_default_v1_1", "robodojo_default_v1_1_single_view")
    assert dt.TOOLSET_IDS == (*dt.V0_TOOLSET_IDS, *dt.V1_TOOLSET_IDS, *dt.V1_1_TOOLSET_IDS)
    assert dt.V1_FAMILY_TOOLSET_IDS == (*dt.V1_TOOLSET_IDS, *dt.V1_1_TOOLSET_IDS)
    assert dt.TOOLSET_V1_1_SINGLE_VIEW_ID in dt.SINGLE_VIEW_TOOLSET_IDS
    for v1_1, v1 in zip(dt.V1_1_TOOLSET_IDS, dt.V1_TOOLSET_IDS, strict=True):
        assert dt.SPECS_BY_TOOLSET[v1_1] == dt.SPECS_BY_TOOLSET[v1]
        assert dt.TOOL_IDS_BY_TOOLSET[v1_1] == dt.TOOL_IDS_BY_TOOLSET[v1]
        assert dt.REQUIRED_TOOL_IDS_BY_TOOLSET[v1_1] == dt.REQUIRED_TOOL_IDS_BY_TOOLSET[v1]


@pytest.mark.parametrize("skills", [None, SKILLS])
def test_v1_1_prompt_is_v1s_with_the_two_changes(skills):
    v1, v1_1 = dt.build_system_prompt(skills), dt.build_system_prompt_v1_1(skills)
    start = v1.index(REMOVED[0])
    wrapped = v1_1[start : v1_1.index("- Call the tools directly", start)]
    assert wrapped.startswith("- ") and wrapped.endswith("\n")
    assert " ".join(wrapped[2:].split()) == PROGRAM_RULE
    assert v1_1 == v1.replace(REMOVED[0], wrapped).replace(REMOVED[1], "")
    assert max(map(len, v1_1.splitlines())) <= max(map(len, v1.splitlines()))
    assert "notes/" in v1_1  # the directory stays writable; only the record line goes
    for toolset in dt.V1_1_TOOLSET_IDS:
        assert dt.system_prompt(toolset, skills=skills) == v1_1
        assert dt.is_system_prompt(toolset, v1_1)
        assert not dt.is_system_prompt(toolset, v1)
    for toolset in dt.V1_TOOLSET_IDS:
        assert not dt.is_system_prompt(toolset, v1_1)


def test_v1_1_without_general_tools_has_v1s_text_but_its_own_identity():
    for v1_1, v1 in zip(dt.V1_1_TOOLSET_IDS, dt.V1_TOOLSET_IDS, strict=True):
        assert dt.system_prompt(v1_1, general_tools=False) == dt.system_prompt(
            v1, general_tools=False
        )
        assert dt.is_system_prompt(v1_1, dt.build_system_prompt_v1_1(general_tools=False))
        assert (
            dt.toolset_identity(v1_1, general_tools=False)["sha256"]
            != dt.toolset_identity(v1, general_tools=False)["sha256"]
        )


def test_v1_1_identity_is_pinned():
    identity = dt.toolset_identity(dt.TOOLSET_V1_1_ID)
    assert identity == {
        "toolset": "robodojo_default_v1_1",
        "version": "v1.1",
        "sha256": "80ed1f634d2ff567c1a929d893c51551b3ca8512c40eb4421a9dd05f7dba4963",
        "general_tools": ["read", "bash", "edit", "write"],
        "skills": [],
    }
    hashes = {
        (toolset, general_tools, skills): dt.toolset_identity(
            toolset, general_tools=general_tools, skills=skills
        )["sha256"]
        for toolset in dt.V1_1_TOOLSET_IDS
        for general_tools, skills in ((True, None), (False, None), (True, SKILLS))
    }
    assert hashes == {
        (dt.TOOLSET_V1_1_ID, True, None): identity["sha256"],
        (dt.TOOLSET_V1_1_ID, False, None): (
            "8a402cd2991f6b79d628cbddc8dfd263f73d8d16895223fb3b668f869f4b026f"
        ),
        (dt.TOOLSET_V1_1_ID, True, SKILLS): (
            "e249abd7532792401678eafcfe6c59f0580ae49ccb844ff8364340ded5691855"
        ),
        (dt.TOOLSET_V1_1_SINGLE_VIEW_ID, True, None): (
            "c25c771a1a00da97390f890484970ebbc57773cfc69516b43ab36e628f1ec77e"
        ),
        (dt.TOOLSET_V1_1_SINGLE_VIEW_ID, False, None): (
            "3ca5a0ea69c63fa3eb900535fbd87b8de743906651631c2965bd4375bb1806f2"
        ),
        (dt.TOOLSET_V1_1_SINGLE_VIEW_ID, True, SKILLS): (
            "ae163071acecd637a197a8e1c8ef0795fd1af06f6cef81cf0bcdeb232745ddd4"
        ),
    }
    v1 = {
        dt.toolset_identity(toolset, general_tools=general_tools, skills=skills)["sha256"]
        for toolset in (*dt.V0_TOOLSET_IDS, *dt.V1_TOOLSET_IDS)
        for general_tools, skills in ((True, None), (False, None))
    }
    assert not v1 & set(hashes.values())


def test_v1_prompt_and_identity_are_unchanged_by_v1_1():
    assert (
        hashlib.sha256(dt.build_system_prompt().encode()).hexdigest()
        == hashlib.sha256(dt.system_prompt(dt.TOOLSET_V1_ID).encode()).hexdigest()
    )
    assert dt.toolset_identity(dt.TOOLSET_V1_ID)["sha256"] == (
        "69028d771470b637c578d93862bce7c4363fa2eb6e71c876d87b914249c8620e"
    )
    assert dt.toolset_identity(dt.TOOLSET_V1_ID)["version"] == "v1"
    assert REMOVED[0] in dt.build_system_prompt() and REMOVED[1] in dt.build_system_prompt()
