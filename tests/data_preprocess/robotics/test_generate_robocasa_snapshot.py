"""Generator contracts: output location, seed derivation, canonical rows."""

from __future__ import annotations

import json

from alphaapollo.data_preprocess.robotics import generate_robocasa_snapshot as gen
from alphaapollo.data_preprocess.robotics.prepare_robocasa import SNAPSHOT_PATH


def test_default_output_is_the_committed_snapshot_path() -> None:
    """One owner: a regeneration must overwrite the committed file, not a copy.

    The generator used to recompute the path one directory off, leaving a
    stageable stray file while the committed snapshot stayed untouched
    (review finding on #256).
    """

    assert gen.DEFAULT_OUTPUT == SNAPSHOT_PATH
    assert gen.DEFAULT_OUTPUT.name == "robocasa365_tasks.jsonl"
    assert gen.DEFAULT_OUTPUT.parent.name == "snapshots"


def test_task_seed_is_stable_and_task_sensitive() -> None:
    first = gen._task_seed(42, "AddIceCubes")
    assert first == gen._task_seed(42, "AddIceCubes")
    assert first != gen._task_seed(42, "AddMarshmallow")
    assert first != gen._task_seed(43, "AddIceCubes")
    assert 0 <= first < 2**31


def test_canonical_row_is_sorted_and_lossless_round_trip() -> None:
    row = {
        "id": "x-000",
        "task_name": "T",
        "instruction": "do it",
        "layout_id": 2,
        "style_id": 3,
        "scene_seed": 4,
        "horizon": 9,
    }
    rendered = gen._canonical_row(row)
    assert rendered == json.dumps(row, sort_keys=True, ensure_ascii=False)
    assert json.loads(rendered) == row


def test_known_unbuildable_covers_the_base_classes() -> None:
    assert gen.KNOWN_UNBUILDABLE == frozenset(
        {"ManipulateLowerDoor", "OpenDropDownDoor", "CloseDropDownDoor", "Kitchen"}
    )
