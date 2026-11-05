"""Contract tests for the reproducible GEPA/ComBEE experiment protocol."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from alphaapollo.applications.optimization.config import load_config
from examples.math.circle_packing.gepa_combee_protocol import (
    _read_arms,
    generate,
    reevaluation_schedule,
)


def test_generate_writes_the_frozen_16_arm_design(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALPHAAPOLLO_API_KEY", "test-key")
    manifest = generate(
        tmp_path / "experiment",
        base_url="http://127.0.0.1:18081/v1",
        sandbox_image="circle-packing:test",
    )
    arms = _read_arms(manifest)

    assert [(arm.pair, arm.method) for arm in arms[:8]] == [
        (1, "gepa"),
        (1, "combee"),
        (2, "combee"),
        (2, "gepa"),
        (3, "gepa"),
        (3, "combee"),
        (4, "combee"),
        (4, "gepa"),
    ]
    assert [arm.seed for arm in arms[:8]] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert all(load_config(arm.config).mutable_role == "solver" for arm in arms)

    for arm in arms:
        recipe = yaml.safe_load(arm.config.read_text(encoding="utf-8"))
        prompt_search = recipe["alphahebe"]["prompt_search"]
        optimizer = prompt_search["optimizer_config"]
        assert prompt_search["steps"] == 20
        assert prompt_search["batch_size"] == 4
        assert len(prompt_search["data"]["train"]) == 4
        assert prompt_search["budget"]["task_calls"] == 181
        assert prompt_search["budget"]["verify_calls"] == 181
        assert prompt_search["reflection_endpoint"]["max_retries"] == 0
        assert optimizer["reflection_minibatch_size"] == 4
        assert optimizer["reflection_strategy"] == (
            "combee" if arm.method == "combee" else "standard"
        )
        expected_calls = (
            60 if arm.experiment == "equal-opportunity" and arm.method == "combee" else 20
        )
        assert prompt_search["budget"]["reflection_calls"] == expected_calls
        if arm.method == "combee":
            assert optimizer["combee"]["batch_controller"] == {
                "mode": "fixed",
                "fixed_size": 4,
            }
        else:
            assert "combee" not in optimizer


def test_reevaluation_schedule_is_paired_and_has_240_rows(tmp_path: Path) -> None:
    manifest = generate(
        tmp_path / "experiment",
        base_url="http://127.0.0.1:18081/v1",
        sandbox_image="circle-packing:test",
    )
    rows = reevaluation_schedule(_read_arms(manifest))

    assert len(rows) == 240
    assert [row.sequence_index for row in rows] == list(range(1, 241))
    assert [row.checkpoint for row in rows[:6:2]] == [
        "selected_final_incumbent",
        "last_completed_proposal",
        "best_in_search",
    ]
    pair_two = [row for row in rows if row.experiment == "equal-resource" and row.pair == 2]
    assert [row.checkpoint for row in pair_two[:6:2]] == [
        "last_completed_proposal",
        "best_in_search",
        "selected_final_incumbent",
    ]
    grouped: dict[tuple[str, int, int, str], list[object]] = {}
    for row in rows:
        key = (row.experiment, row.pair, row.repeat, row.checkpoint)
        grouped.setdefault(key, []).append(row)
    assert len(grouped) == 120
    for pair in grouped.values():
        assert {row.method for row in pair} == {"gepa", "combee"}
        assert len({row.seed for row in pair}) == 1


def test_generate_refuses_to_overwrite_an_existing_design(tmp_path: Path) -> None:
    root = tmp_path / "experiment"
    root.mkdir()
    (root / "evidence.txt").write_text("preserve me", encoding="utf-8")

    with pytest.raises(ValueError, match="absent or empty"):
        generate(root, base_url="http://127.0.0.1:18081/v1", sandbox_image="test")

    assert (root / "evidence.txt").read_text(encoding="utf-8") == "preserve me"
