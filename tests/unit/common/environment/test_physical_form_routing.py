"""Offline validation and unit tests for opening physical-form routing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.environment.physical_form_routing import (
    ROUTE_PROGRAMMATIC_GEOMETRY,
    ROUTE_VLA,
    PhysicalFormRoutingConfig,
    classify_opening_physical_form,
    parse_physical_form_routing_config,
    resolve_opening_route,
)

_DETAIL_DESCRIPTIONS_PATH = (
    Path(__file__).resolve().parents[4]
    / "alphaapollo/domains/robotics/robodojo_detail_descriptions.json"
)
_OFFICIAL_DESCRIPTIONS: dict[str, str] = json.loads(
    _DETAIL_DESCRIPTIONS_PATH.read_text(encoding="utf-8")
)

_EXPECTED_VLA_TASKS = frozenset(
    {
        "align_blocks",
        "fold_clothes",
        "pour_balls_into_vase",
        "pour_by_language",
        "pour_liquid_into_cup",
        "push_T",
        "sweep_blocks",
    }
)


def test_fast5_official_tasks_routing() -> None:
    fast5_expected = {
        "arrange_largest_number": (ROUTE_PROGRAMMATIC_GEOMETRY, "rigid_body_geometry"),
        "classify_objects": (ROUTE_PROGRAMMATIC_GEOMETRY, "rigid_body_geometry"),
        "build_tower": (ROUTE_PROGRAMMATIC_GEOMETRY, "rigid_body_geometry"),
        "fold_clothes": (ROUTE_VLA, "deformable_manipulation"),
        "cover_blocks": (ROUTE_PROGRAMMATIC_GEOMETRY, "rigid_body_geometry"),
    }
    for task_id, (expected_route, expected_regime) in fast5_expected.items():
        decision = classify_opening_physical_form(_OFFICIAL_DESCRIPTIONS[task_id])
        assert decision.route == expected_route, task_id
        assert decision.regime == expected_regime, task_id


def test_all_42_official_robodojo_tasks_format_invariant() -> None:
    assert len(_OFFICIAL_DESCRIPTIONS) == 42
    for task_id, full_text in _OFFICIAL_DESCRIPTIONS.items():
        expected = ROUTE_VLA if task_id in _EXPECTED_VLA_TASKS else ROUTE_PROGRAMMATIC_GEOMETRY
        wrapped = f"Task (official description):\n{full_text}"
        body_only = full_text.split("\n\nScoring:", 1)[0]

        d_full = classify_opening_physical_form(full_text)
        d_wrapped = classify_opening_physical_form(wrapped)
        d_body = classify_opening_physical_form(body_only)

        assert d_full.route == expected, f"{task_id}: got {d_full}"
        assert (d_full.route, d_full.regime, d_full.matched_cues) == (
            d_wrapped.route,
            d_wrapped.regime,
            d_wrapped.matched_cues,
        ), task_id
        assert (d_full.route, d_full.regime, d_full.matched_cues) == (
            d_body.route,
            d_body.regime,
            d_body.matched_cues,
        ), task_id


def test_zero_task_name_dependency() -> None:
    # Even if an adversarial snake_case identifier appears in text, it is stripped and ignored.
    rigid_with_misleading_id = (
        "fold_clothes_random push_T_random: Pick up the red cube and place it on the blue pad."
    )
    decision = classify_opening_physical_form(rigid_with_misleading_id)
    assert decision.route == ROUTE_PROGRAMMATIC_GEOMETRY
    assert decision.matched_cues == ()

    vla_without_any_task_id = "Fold the towel in half and smooth the corners flat on the table."
    vla_decision = classify_opening_physical_form(vla_without_any_task_id)
    assert vla_decision.route == ROUTE_VLA
    assert vla_decision.regime == "deformable_manipulation"


@pytest.mark.parametrize(
    ("instruction", "expected_route", "expected_regime"),
    [
        ("fold the towel in half", ROUTE_VLA, "deformable_manipulation"),
        ("wipe the spill off the table", ROUTE_VLA, "continuous_surface_contact"),
        ("pour water from the pitcher into the glass", ROUTE_VLA, "fluid_granular_pouring"),
        (
            "slide the wooden block across the desk without lifting it",
            ROUTE_VLA,
            "continuous_surface_contact",
        ),
        (
            "stack the three red cubes on the blue tray",
            ROUTE_PROGRAMMATIC_GEOMETRY,
            "rigid_body_geometry",
        ),
        (
            "smooth out the wrinkled shirt and fold the sleeves",
            ROUTE_VLA,
            "deformable_manipulation",
        ),
        ("decant the milk from the jug into the mug", ROUTE_VLA, "fluid_granular_pouring"),
        ("empty the sand from the cup into the bowl", ROUTE_VLA, "fluid_granular_pouring"),
        (
            "move the puck to the green circle without lifting it off the surface",
            ROUTE_VLA,
            "continuous_surface_contact",
        ),
        (
            "pick up the water bottle and place it in the recycling bin",
            ROUTE_PROGRAMMATIC_GEOMETRY,
            "rigid_body_geometry",
        ),
        (
            "pick up the red cup without spilling or pouring anything",
            ROUTE_PROGRAMMATIC_GEOMETRY,
            "rigid_body_geometry",
        ),
        (
            "do not push or knock over the glasses while placing the plate on the mat",
            ROUTE_PROGRAMMATIC_GEOMETRY,
            "rigid_body_geometry",
        ),
        (
            "push the red button twice and then close the laptop lid",
            ROUTE_PROGRAMMATIC_GEOMETRY,
            "rigid_body_geometry",
        ),
        (
            "fold the laptop closed and insert it into the dock",
            ROUTE_PROGRAMMATIC_GEOMETRY,
            "rigid_body_geometry",
        ),
        (
            "if a block is pushed off the mat, pick it back up and stack it on the tower",
            ROUTE_PROGRAMMATIC_GEOMETRY,
            "rigid_body_geometry",
        ),
        (
            "do not pick up the red block; pick up the blue block instead",
            ROUTE_PROGRAMMATIC_GEOMETRY,
            "rigid_body_geometry",
        ),
        ("untangle the charging rope and coil it neatly", ROUTE_VLA, "deformable_manipulation"),
        (
            "brush the crumbs off the counter into the dustpan",
            ROUTE_VLA,
            "continuous_surface_contact",
        ),
        (
            "insert the wooden peg into the square hole and rotate it 90 degrees",
            ROUTE_PROGRAMMATIC_GEOMETRY,
            "rigid_body_geometry",
        ),
        ("hang the sweater on the drying rack", ROUTE_VLA, "deformable_manipulation"),
        ("", ROUTE_PROGRAMMATIC_GEOMETRY, "rigid_body_geometry"),
    ],
)
def test_ood_and_adversarial_guard_instructions(
    instruction: str, expected_route: str, expected_regime: str
) -> None:
    decision = classify_opening_physical_form(instruction)
    assert decision.route == expected_route
    assert decision.regime == expected_regime


def test_parse_and_resolve_opening_route() -> None:
    assert parse_physical_form_routing_config(None) is None
    assert parse_physical_form_routing_config(False) is None
    assert parse_physical_form_routing_config({"enabled": False, "mode": "vla_direct"}) is None

    cfg = parse_physical_form_routing_config({"enabled": True, "mode": "vla_tool_hint"})
    assert cfg == PhysicalFormRoutingConfig(
        mode="vla_tool_hint", publish_in_observation=True, allow_vla_fallback=True
    )

    with pytest.raises(ValueError, match="unsupported option"):
        parse_physical_form_routing_config({"enabled": True, "bogus": 1})
    with pytest.raises(ValueError, match="mode"):
        parse_physical_form_routing_config({"enabled": True, "mode": "magic"})

    # Graceful fallback when VLA is unavailable.
    _, ev_fallback = resolve_opening_route(
        _OFFICIAL_DESCRIPTIONS["fold_clothes"], cfg, vla_available=False
    )
    assert ev_fallback["classified_route"] == ROUTE_VLA
    assert ev_fallback["effective_route"] == ROUTE_PROGRAMMATIC_GEOMETRY
    assert ev_fallback["dispatch"] == "agent_default"
    assert ev_fallback["fallback_reason"] == "vla_unavailable"

    # Active VLA tool hint when VLA is available.
    _, ev_vla = resolve_opening_route(
        _OFFICIAL_DESCRIPTIONS["fold_clothes"], cfg, vla_available=True
    )
    assert ev_vla["classified_route"] == ROUTE_VLA
    assert ev_vla["effective_route"] == ROUTE_VLA
    assert ev_vla["dispatch"] == "agent_vla_tool_hint"
    assert ev_vla["fallback_reason"] is None

    # Direct bypass mode.
    cfg_direct = parse_physical_form_routing_config({"enabled": True, "mode": "vla_direct"})
    assert cfg_direct is not None
    _, ev_direct = resolve_opening_route(
        _OFFICIAL_DESCRIPTIONS["push_T"], cfg_direct, vla_available=True
    )
    assert ev_direct["effective_route"] == ROUTE_VLA
    assert ev_direct["dispatch"] == "direct_vla_bypass"


def test_robodojo_v1_1_markdown_description_and_scoring_headings_are_stripped() -> None:
    for task_id, full_text in _OFFICIAL_DESCRIPTIONS.items():
        body, _, scoring = full_text.partition("\n\nScoring:\n")
        markdown_text = f"## Description\n\n{body}\n\n## Scoring\n\n{scoring}"
        d_plain = classify_opening_physical_form(full_text)
        d_md = classify_opening_physical_form(markdown_text)
        assert d_md.stripped_scoring is True, task_id
        assert (d_md.route, d_md.regime, d_md.matched_cues) == (
            d_plain.route,
            d_plain.regime,
            d_plain.matched_cues,
        ), task_id
    # Ensure a scoring bullet with a VLA cue cannot leak into routing under ## Scoring.
    rigid_with_vla_scoring = (
        "## Description\n\nPick up the red cube and place it on the blue tray.\n\n"
        "## Scoring\n\n- 0: Did not push or fold anything.\n- 100: Cube placed."
    )
    decision = classify_opening_physical_form(rigid_with_vla_scoring)
    assert decision.stripped_scoring is True
    assert decision.route == ROUTE_PROGRAMMATIC_GEOMETRY
