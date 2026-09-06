"""Contract tests for the native published-asset LIBERO-Pro preparer."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.data_preprocess.robotics.prepare_liberopro import (
    LIBEROPRO_HF_REVISION,
    LIBEROPRO_SUITES,
    LIBEROPRO_UNAVAILABLE_SUITES,
    _instruction,
    _normalizer,
    _official_task_names,
    _trusted_asset_manifest,
    _verify_trusted_asset,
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


def test_official_task_order_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    class Benchmark:
        def get_num_tasks(self) -> int:
            return 2

        def get_task(self, index: int):
            return SimpleNamespace(name=("official_first", "official_second")[index])

    class Context:
        def __enter__(self):
            return lambda: {"libero_goal_object": lambda _: Benchmark()}

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(
        "alphaapollo.data_preprocess.robotics.prepare_liberopro.benchmark_api",
        lambda _: Context(),
    )
    assert _official_task_names("libero_goal_object") == ("official_first", "official_second")


def test_trusted_manifest_rejects_modified_asset(tmp_path: Path) -> None:
    asset = tmp_path / "bddl.bddl"
    asset.write_text("original", encoding="utf-8")
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(
        json.dumps({"hf_revision": LIBEROPRO_HF_REVISION, "files": {"bddl.bddl": digest}}),
        encoding="utf-8",
    )
    assert _trusted_asset_manifest(tmp_path)[1]["bddl.bddl"] == digest
    asset.write_text("modified", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the trusted manifest"):
        _verify_trusted_asset(tmp_path, "bddl.bddl", {"bddl.bddl": digest})


def test_env_cell_fails_closed_until_published_mapping_exists(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="env assets are not published"):
        prepare(asset_root=tmp_path, suite="libero_goal_env")


def test_unknown_suite_fails_before_reading_assets(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported LIBERO-Pro suite"):
        prepare(asset_root=tmp_path, suite="libero_goal_unknown")


def test_normalized_task_separates_registry_names_from_manifest_assets() -> None:
    normalize = _normalizer(suite="libero_goal_object", output_version="liberopro_native_v1")
    example = normalize(
        {
            "asset_manifest_id": "manifest-1",
            "suite": "libero_goal_object",
            "perturbation": "object",
            "task_index": 0,
            "task_name": "task_0",
            "problem_folder": "libero_goal_object",
            "bddl_file": "bddl_files/libero_goal_object/task_0.bddl",
            "init_states_file": "init_files/libero_goal_object/task_0.pruned_init",
            "bddl_sha256": "bddl-digest",
            "init_states_sha256": "init-digest",
            "initial_state_count": 50,
            "instruction": "move the mug",
            "source_record_id": "libero_goal_object:0",
        },
        SimpleNamespace(source_id="hf", builder_version="1", source_order=0, split="test"),
    )
    assert example.env_payload["bddl_file"] == "task_0.bddl"
    assert example.env_payload["init_states_file"] == "task_0.pruned_init"
    assert example.env_payload["asset_bddl_path"] == "bddl_files/libero_goal_object/task_0.bddl"
    assert example.env_payload["asset_init_states_path"] == (
        "init_files/libero_goal_object/task_0.pruned_init"
    )
