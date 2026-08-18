"""Generator contracts: output location, seed derivation, canonical rows."""

from __future__ import annotations

import json
from pathlib import Path

from alphaapollo.data_preprocess.robotics import generate_robocasa_snapshot as gen
from alphaapollo.data_preprocess.robotics.prepare_robocasa import SNAPSHOT_PATH


def _committed_rows() -> list[dict]:
    return [
        json.loads(line)
        for line in SNAPSHOT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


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


def test_snapshot_horizons_are_task_specific() -> None:
    """The env constructor's horizon is a task-agnostic default; a constant
    horizon column means the official registry lookup was lost (#256).
    """

    assert len({row["horizon"] for row in _committed_rows()}) > 1


def test_meta_sidecar_describes_the_committed_manifest() -> None:
    meta = json.loads(SNAPSHOT_PATH.with_suffix(".meta.json").read_text(encoding="utf-8"))
    rows = _committed_rows()

    assert "derived" in meta["artifact"] and "not the official" in meta["artifact"]
    assert meta["upstream_pins"] == {"robocasa": "921c9a5", "robosuite": "5ce6643"}
    assert meta["protocol"]["generator_seed"] == 42
    assert meta["row_count"] == len(rows)
    env_default = meta["horizon_env_default"]
    assert env_default and env_default == sorted(env_default)
    by_task = {row["task_name"]: row for row in rows}
    for task_name in env_default:
        # No official registry entry: the env constructor default applies.
        assert by_task[task_name]["horizon"] == 1000


def test_write_meta_records_env_default_tasks_and_row_count(tmp_path: Path) -> None:
    meta_path = tmp_path / "snap.meta.json"

    gen._write_meta(
        meta_path, [{"task_name": "Beta"}, {"task_name": "Alpha"}], env_default_tasks=["Beta"]
    )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["row_count"] == 2
    assert meta["horizon_env_default"] == ["Beta"]
    for key in ("artifact", "protocol", "upstream_pins", "procedure", "horizon_source"):
        assert meta[key]
