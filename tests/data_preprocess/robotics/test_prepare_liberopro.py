"""Contract tests for the native published-asset LIBERO-Pro preparer."""

import hashlib
import io
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.data_preprocess.robotics import prepare_liberopro as pro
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


@pytest.fixture
def published_cell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    suite = "libero_goal_object"
    names = tuple(f"task_{index}" for index in range(10))
    assets = tmp_path / "assets"
    upstream = {}
    for name in names:
        for folder, extension, content in (
            ("bddl_files", ".bddl", f'(define (:language "move {name}"))\n'),
            ("init_files", ".pruned_init", "synthetic states, not a pickle"),
        ):
            relative = f"{folder}/{suite}/{name}{extension}"
            path = assets / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            upstream[relative] = pro._git_blob_oid(path)
    entries = [{"type": "file", "path": path, "oid": oid} for path, oid in upstream.items()]
    monkeypatch.setattr(pro, "LIBEROPRO_HF_TREE_SHA256", pro._hf_tree_digest(upstream))
    monkeypatch.setattr(pro, "urlopen", lambda *args, **kwargs: io.StringIO(json.dumps(entries)))
    monkeypatch.setattr(pro, "_official_task_names", lambda _: names)
    pro._hf_file_oids.cache_clear()
    yield assets, suite, names
    pro._hf_file_oids.cache_clear()


def test_asset_preparation_creates_usable_manifest_and_offline_cache(
    published_cell, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assets, suite, _ = published_cell
    manifest = pro.prepare_assets(asset_root=assets)
    _, files = _trusted_asset_manifest(assets)
    assert len(files) == 20
    before = manifest.read_bytes()
    assert pro.prepare_assets(asset_root=assets) == manifest
    assert manifest.read_bytes() == before

    def no_network(*args, **kwargs):
        pytest.fail("prepared assets must work offline")

    monkeypatch.setattr(pro, "urlopen", no_network)
    pro._hf_file_oids.cache_clear()
    monkeypatch.setattr(pro, "_initial_state_count", lambda _: 50)
    dataset = prepare(
        asset_root=assets, suite=suite, output_root=tmp_path / "output", output_format="jsonl"
    )
    rows = [json.loads(line) for line in dataset.private_splits["test"].read_text().splitlines()]
    assert len(rows) == 500
    payloads = [json.loads(row["env_payload"]) for row in rows]
    assert {payload["environment_version"] for payload in payloads} == {"liberopro_native_v1"}
    for task_index in range(10):
        assert [
            payload["initial_state_index"]
            for payload in payloads
            if payload["task_index"] == task_index
        ] == list(range(50))


@pytest.mark.parametrize(
    "folder,extension", [("bddl_files", ".bddl"), ("init_files", ".pruned_init")]
)
def test_asset_preparation_rejects_modified_published_file(
    published_cell, folder: str, extension: str
) -> None:
    assets, suite, names = published_cell
    (assets / folder / suite / f"{names[0]}{extension}").write_text("modified", encoding="utf-8")
    with pytest.raises(ValueError, match="pinned HF tree identity"):
        pro.prepare_assets(asset_root=assets)
    assert not (assets / "manifest.json").exists()
    assert not (assets / ".cache").exists()


def test_asset_preparation_rejects_incomplete_cell(published_cell) -> None:
    assets, suite, names = published_cell
    (assets / "init_files" / suite / f"{names[-1]}.pruned_init").unlink()
    with pytest.raises(ValueError, match="incomplete LIBERO-Pro cell"):
        pro.prepare_assets(asset_root=assets)
    assert not (assets / "manifest.json").exists()


def test_asset_preparation_rejects_empty_snapshot(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no published LIBERO-Pro cell"):
        pro.prepare_assets(asset_root=tmp_path)


def test_asset_preparation_preserves_conflicting_manifest(published_cell) -> None:
    assets, _, _ = published_cell
    manifest = assets / "manifest.json"
    original = json.dumps({"hf_revision": LIBEROPRO_HF_REVISION, "files": {"other.bddl": "old"}})
    manifest.write_text(original, encoding="utf-8")
    with pytest.raises(ValueError, match="existing LIBERO-Pro manifest does not match"):
        pro.prepare_assets(asset_root=assets)
    assert manifest.read_text(encoding="utf-8") == original
    assert not (assets / ".cache").exists()


@pytest.mark.parametrize(
    "folder,extension", [("bddl_files", ".bddl"), ("init_files", ".pruned_init")]
)
def test_prepare_checks_assets_before_loading_states(
    published_cell, monkeypatch: pytest.MonkeyPatch, folder: str, extension: str
) -> None:
    assets, suite, names = published_cell
    pro.prepare_assets(asset_root=assets)
    (assets / folder / suite / f"{names[0]}{extension}").write_text("modified", encoding="utf-8")

    def forbidden_load(*args):
        pytest.fail("must reject modified assets before loading initial states")

    monkeypatch.setattr(pro, "_initial_state_count", forbidden_load)
    with pytest.raises(ValueError, match="does not match the trusted manifest"):
        prepare(asset_root=assets, suite=suite)


def test_cli_prepares_assets_without_loading_states(published_cell, monkeypatch, capsys) -> None:
    assets, _, _ = published_cell

    def forbidden_load(*args):
        pytest.fail("asset preparation must never load initial states")

    monkeypatch.setattr(pro, "_initial_state_count", forbidden_load)
    assert pro.main(["--asset-root", str(assets), "--prepare-assets"]) == 0
    assert capsys.readouterr().out.strip() == str(assets / "manifest.json")
    assert (assets / "manifest.json").is_file()


def test_asset_metadata_publish_does_not_replace_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        pro._write_new_asset_metadata(path, {"new": "value"})
    assert path.read_text(encoding="utf-8") == "existing"
    assert list(tmp_path.iterdir()) == [path]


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


@pytest.fixture
def official_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Import a synthetic registry through the real Git and import checks."""
    source = tmp_path / "liberopro"
    package = source / "libero/libero"
    registry = package / "benchmark/__init__.py"
    registry.parent.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    registry.write_text(
        "from types import SimpleNamespace\n"
        "class Benchmark:\n"
        "    def get_num_tasks(self): return 10\n"
        "    def get_task(self, index): return SimpleNamespace(name=f'task_{9-index}')\n"
        "def get_benchmark_dict():\n"
        "    return {'libero_goal_object': lambda order: Benchmark()}\n",
        encoding="utf-8",
    )
    for args in (
        ("init",),
        ("add", "."),
        (
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-m",
            "Synthetic registry",
        ),
    ):
        subprocess.run(["git", "-C", str(source), *args], check=True, capture_output=True)
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    monkeypatch.setattr(pro, "LIBEROPRO_CHECKOUT", source)
    monkeypatch.setattr(pro, "LIBEROPRO_SOURCE_REVISION", revision)
    return source


def test_official_task_order_is_used(official_checkout: Path) -> None:
    assert _official_task_names("libero_goal_object") == tuple(
        f"task_{index}" for index in reversed(range(10))
    )


@pytest.mark.parametrize(
    "change", ["missing_git", "wrong_revision", "dirty", "untracked", "ignored"]
)
def test_official_task_names_reject_unverified_source_before_import(
    official_checkout: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    # Validate once, then change the checkout to catch accidental validation caching.
    _official_task_names("libero_goal_object")
    registry = official_checkout / "libero/libero/benchmark/__init__.py"
    if change == "missing_git":
        shutil.rmtree(official_checkout / ".git")
        message = "containers exec"
    elif change == "wrong_revision":
        monkeypatch.setattr(pro, "LIBEROPRO_SOURCE_REVISION", "0" * 40)
        message = "expected"
    elif change == "dirty":
        registry.write_text("raise AssertionError('must not import changed source')\n")
        message = "tracked or submodule changes"
    else:
        shadow = registry.with_name("shadow.py")
        shadow.write_text("SHADOW = True\n")
        if change == "ignored":
            (official_checkout / ".git/info/exclude").write_text("shadow.py\n")
        message = "can affect dataset preparation"

    def forbidden_import(*args):
        pytest.fail("unverified checkout must be rejected before importing its registry")

    monkeypatch.setattr(pro, "benchmark_api", forbidden_import)
    with pytest.raises(RuntimeError, match=message):
        _official_task_names("libero_goal_object")


def test_environment_version_changes_require_refresh(
    published_cell, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assets, suite, _ = published_cell
    pro.prepare_assets(asset_root=assets)
    monkeypatch.setattr(pro, "_initial_state_count", lambda _: 50)
    options = dict(
        asset_root=assets, suite=suite, output_root=tmp_path / "output", output_format="jsonl"
    )
    original = prepare(**options, environment_version="v1")
    original_bytes = original.private_splits["test"].read_bytes()
    reused = prepare(**options, environment_version="v1")
    assert reused.build_id == original.build_id
    with pytest.raises(ValueError, match="built from a different spec"):
        prepare(**options, environment_version="v2")
    assert original.private_splits["test"].read_bytes() == original_bytes
    refreshed = prepare(**options, environment_version="v2", if_exists="refresh")
    assert refreshed.build_id != original.build_id
    rows = [json.loads(line) for line in refreshed.private_splits["test"].read_text().splitlines()]
    assert {json.loads(row["env_payload"])["environment_version"] for row in rows} == {"v2"}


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


def test_trusted_manifest_also_checks_pinned_upstream_identity(tmp_path: Path) -> None:
    asset = tmp_path / "bddl.bddl"
    asset.write_text("original", encoding="utf-8")
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="pinned HF tree identity"):
        _verify_trusted_asset(
            tmp_path,
            "bddl.bddl",
            {"bddl.bddl": digest},
            {"bddl.bddl": "0" * 40},
        )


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
            "initial_state_index": 7,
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
    assert example.env_payload["initial_state_index"] == 7


def test_prepare_emits_one_indexed_row_per_scheduled_initial_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    suite = "libero_goal_object"
    bddl_root = tmp_path / "bddl_files" / suite
    init_root = tmp_path / "init_files" / suite
    bddl_root.mkdir(parents=True)
    init_root.mkdir(parents=True)
    task_names = tuple(f"task_{index}" for index in range(10))
    for name in task_names:
        (bddl_root / f"{name}.bddl").write_text(
            f'(define (:language "move {name}"))\n', encoding="utf-8"
        )
        (init_root / f"{name}.pruned_init").write_bytes(b"states")

    monkeypatch.setattr(
        "alphaapollo.data_preprocess.robotics.prepare_liberopro._official_task_names",
        lambda _: task_names,
    )
    monkeypatch.setattr(
        "alphaapollo.data_preprocess.robotics.prepare_liberopro._initial_state_count",
        lambda _: 50,
    )
    monkeypatch.setattr(
        "alphaapollo.data_preprocess.robotics.prepare_liberopro._trusted_asset_manifest",
        lambda _: ("manifest-1", {}),
    )
    monkeypatch.setattr(
        "alphaapollo.data_preprocess.robotics.prepare_liberopro._hf_file_oids",
        lambda _: {},
    )
    monkeypatch.setattr(
        "alphaapollo.data_preprocess.robotics.prepare_liberopro._verify_trusted_asset",
        lambda *args: None,
    )
    captured: dict[str, object] = {}

    def capture(*args: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(
        "alphaapollo.data_preprocess.robotics.prepare_liberopro.prepare_dataset", capture
    )
    prepare(asset_root=tmp_path, suite=suite)

    rows = captured["source_rows"]
    assert isinstance(rows, dict)
    test_rows = rows["test"]
    assert len(test_rows) == 10 * 50
    assert {row["task_index"] for row in test_rows} == set(range(10))
    for task_index in range(10):
        indexes = [
            row["initial_state_index"] for row in test_rows if row["task_index"] == task_index
        ]
        assert indexes == list(range(50))
