"""Contract tests for the native published-asset LIBERO-Pro preparer."""

from pathlib import Path

import pytest

from alphaapollo.data_preprocess.robotics.prepare_liberopro import (
    LIBEROPRO_HF_REVISION,
    LIBEROPRO_SUITES,
    LIBEROPRO_UNAVAILABLE_SUITES,
    _instruction,
    prepare,
)


def test_native_profile_pins_published_asset_revision() -> None:
    assert LIBEROPRO_HF_REVISION == "c86fc3b8293185a6f373677018ff3e37f8391602"
    assert len(LIBEROPRO_SUITES) == 16
    assert all(suite.endswith(("_object", "_swap", "_lan", "_task")) for suite in LIBEROPRO_SUITES)
    assert LIBEROPRO_UNAVAILABLE_SUITES == (
        "libero_goal_env",
        "libero_spatial_env",
        "libero_10_env",
        "libero_object_env",
    )


def test_instruction_is_read_from_frozen_bddl(tmp_path: Path) -> None:
    bddl = tmp_path / "task.bddl"
    bddl.write_text('(define (:language "move the red mug"))\n', encoding="utf-8")
    assert _instruction(bddl) == "move the red mug"


def test_env_cell_fails_closed_until_published_mapping_exists(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="env assets are not published"):
        prepare(asset_root=tmp_path, suite="libero_goal_env")


def test_unknown_suite_fails_before_reading_assets(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported LIBERO-Pro suite"):
        prepare(asset_root=tmp_path, suite="libero_goal_unknown")
