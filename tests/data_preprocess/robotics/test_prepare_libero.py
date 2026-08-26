"""Contract tests for pinned official LIBERO preparation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from alphaapollo.data_preprocess import read_prepared
from alphaapollo.data_preprocess.robotics import prepare_libero as preparer
from alphaapollo.data_preprocess.robotics._prepare_libero import provenance
from alphaapollo.data_preprocess.robotics._prepare_libero.checkout import (
    _initial_state_load_compat,
    benchmark_api,
)
from alphaapollo.data_preprocess.robotics.prepare_libero import (
    PINNED_LIBERO_REVISION,
    main,
    prepare,
)

_ENVIRONMENT_VERSION = "libero-fixture-runtime"


class _Task:
    name = "open_drawer"
    language = "open the top drawer"
    problem = "Libero"
    problem_folder = "libero_spatial"
    bddl_file = "open_drawer.bddl"
    init_states_file = "open_drawer.pruned_init"


class _Suite:
    demonstration_available = True

    def __init__(self, task_order_index: int) -> None:
        if task_order_index != 0:
            raise ValueError(task_order_index)

    def get_num_tasks(self) -> int:
        return 1

    def get_task(self, index: int) -> _Task:
        if index != 0:
            raise IndexError(index)
        return _Task()

    def get_task_init_states(self, index: int) -> list[list[float]]:
        if index != 0:
            raise IndexError(index)
        return [[0.0], [1.0]]

    def get_task_demonstration(self, index: int) -> str:
        if not self.demonstration_available:
            raise FileNotFoundError(index)
        return "libero_spatial/open_drawer_demo.hdf5"


def _get_benchmark_dict() -> dict[str, type[_Suite]]:
    return {"libero_spatial": _Suite}


def _patch_formal_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    revision: str = PINNED_LIBERO_REVISION,
) -> None:
    source = tmp_path / "libero-source"
    source.mkdir()
    monkeypatch.setattr(preparer, "require_pinned_source", lambda: (source, revision))

    @contextmanager
    def fake_benchmark_api(selected: Path) -> Iterator[object]:
        assert selected == source
        yield _get_benchmark_dict

    monkeypatch.setattr(preparer, "benchmark_api", fake_benchmark_api)


def _write_importable_libero(root: Path, *, marker: str) -> Path:
    benchmark = root / "libero" / "libero" / "benchmark"
    benchmark.mkdir(parents=True)
    (root / "libero" / "libero" / "__init__.py").write_text("", encoding="utf-8")
    (benchmark / "__init__.py").write_text(
        f"def get_benchmark_dict():\n    return {{'source': {marker!r}}}\n",
        encoding="utf-8",
    )
    for directory in ("bddl_files", "init_files", "assets"):
        (root / "libero" / "libero" / directory).mkdir()
    return root


def _commit_source(root: Path, *, ignore_runtime_data: bool = False) -> str:
    _write_importable_libero(root, marker="pinned")
    if ignore_runtime_data:
        (root / ".gitignore").write_text(
            "libero/datasets/\nlibero/results/\nlibero/videos/\n",
            encoding="utf-8",
        )
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(
        ["git", "-C", str(root), "config", "user.email", "tests@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(root), "config", "user.name", "AlphaApollo Tests"],
        check=True,
    )
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "fixture"], check=True)
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def clean_libero_modules() -> Iterator[None]:
    saved = {
        name: module
        for name, module in sys.modules.items()
        if name == "libero" or name.startswith("libero.")
    }
    for name in saved:
        sys.modules.pop(name, None)
    try:
        yield
    finally:
        for name in list(sys.modules):
            if name == "libero" or name.startswith("libero."):
                sys.modules.pop(name, None)
        sys.modules.update(saved)


def test_public_module_is_a_thin_facade() -> None:
    assert preparer.__all__ == ["LIBERO_SUITES", "PINNED_LIBERO_REVISION", "prepare"]
    assert not hasattr(preparer, "prepare_from_checkout")


def test_initial_state_safe_globals_are_scoped_to_benchmark_access() -> None:
    active = False
    captured: list[object] = []

    class _SafeGlobals:
        def __init__(self, allowed: list[object]) -> None:
            captured.extend(allowed)

        def __enter__(self) -> None:
            nonlocal active
            active = True

        def __exit__(self, *_args: object) -> None:
            nonlocal active
            active = False

    module = SimpleNamespace(
        torch=SimpleNamespace(serialization=SimpleNamespace(safe_globals=_SafeGlobals))
    )
    with _initial_state_load_compat(module):
        assert active
        assert captured
    assert not active


def test_prepare_expands_tasks_by_initial_state_and_records_actual_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_formal_source(monkeypatch, tmp_path)

    prepared = prepare(
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        output_root=tmp_path / "prepared",
        output_format="jsonl",
    )

    examples = read_prepared("libero_spatial", "v1", tmp_path / "prepared")
    assert len(examples) == 2
    assert [example.env_payload["initial_state_index"] for example in examples] == [0, 1]
    assert all(example.statement == "open the top drawer" for example in examples)
    assert all(example.source_revision == PINNED_LIBERO_REVISION for example in examples)
    assert all(
        example.env_payload["source_revision"] == PINNED_LIBERO_REVISION for example in examples
    )
    assert all(
        example.env_payload["demonstration_path"] == "libero_spatial/open_drawer_demo.hdf5"
        for example in examples
    )

    manifest = json.loads(prepared.manifest_path.read_text(encoding="utf-8"))
    assert manifest["data_source"].startswith("libero://pinned/")
    assert manifest["source_revision"] == PINNED_LIBERO_REVISION
    assert manifest["builder_version"] == "8"


def test_demonstration_availability_does_not_change_task_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_formal_source(monkeypatch, tmp_path)
    _Suite.demonstration_available = True
    prepare(
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        output_root=tmp_path / "with",
        output_format="jsonl",
    )
    complete = read_prepared("libero_spatial", "v1", tmp_path / "with")

    _Suite.demonstration_available = False
    try:
        prepare(
            suite="libero_spatial",
            environment_version=_ENVIRONMENT_VERSION,
            output_root=tmp_path / "without",
            output_format="jsonl",
        )
    finally:
        _Suite.demonstration_available = True
    partial = read_prepared("libero_spatial", "v1", tmp_path / "without")

    assert [example.task_uid for example in complete] == [example.task_uid for example in partial]
    assert all("demonstration_path" in example.env_payload for example in complete)
    assert all("demonstration_path" not in example.env_payload for example in partial)


def test_cli_uses_the_pinned_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_formal_source(monkeypatch, tmp_path)
    assert (
        main(
            [
                "--suite",
                "libero_spatial",
                "--environment-version",
                _ENVIRONMENT_VERSION,
                "--format",
                "jsonl",
                "--output-root",
                str(tmp_path / "prepared"),
            ]
        )
        == 0
    )
    assert (tmp_path / "prepared/libero_spatial/v1/manifest.json").exists()


@pytest.mark.parametrize("removed_option", ["--checkout-path", "--source-revision"])
def test_cli_rejects_removed_source_selection_options(removed_option: str) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "--suite",
                "libero_spatial",
                "--environment-version",
                _ENVIRONMENT_VERSION,
                removed_option,
                "unused",
            ]
        )


def test_preflight_requires_an_initialized_submodule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(provenance, "LIBERO_ROOT", tmp_path / "missing")
    with pytest.raises(RuntimeError, match="git submodule update --init"):
        provenance.require_pinned_source()


def test_preflight_returns_the_actual_pinned_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "libero"
    revision = _commit_source(source)
    monkeypatch.setattr(provenance, "LIBERO_ROOT", source)
    monkeypatch.setattr(provenance, "PINNED_LIBERO_REVISION", revision)

    assert provenance.require_pinned_source() == (source.resolve(), revision)


def test_preflight_rejects_a_revision_other_than_the_pin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "libero"
    _commit_source(source)
    monkeypatch.setattr(provenance, "LIBERO_ROOT", source)
    monkeypatch.setattr(provenance, "PINNED_LIBERO_REVISION", "0" * 40)

    with pytest.raises(RuntimeError, match="expected"):
        provenance.require_pinned_source()


def test_preflight_rejects_tracked_source_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "libero"
    revision = _commit_source(source)
    benchmark = source / "libero/libero/benchmark/__init__.py"
    benchmark.write_text("broken = True\n", encoding="utf-8")
    monkeypatch.setattr(provenance, "LIBERO_ROOT", source)
    monkeypatch.setattr(provenance, "PINNED_LIBERO_REVISION", revision)

    with pytest.raises(RuntimeError, match="tracked or submodule changes"):
        provenance.require_pinned_source()


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_preflight_rejects_hidden_index_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flag: str,
) -> None:
    source = tmp_path / flag.removeprefix("--")
    revision = _commit_source(source)
    relative = "libero/libero/benchmark/__init__.py"
    subprocess.run(["git", "-C", str(source), "update-index", flag, relative], check=True)
    monkeypatch.setattr(provenance, "LIBERO_ROOT", source)
    monkeypatch.setattr(provenance, "PINNED_LIBERO_REVISION", revision)

    with pytest.raises(RuntimeError, match="assume-unchanged or skip-worktree"):
        provenance.require_pinned_source()


def test_preflight_allows_ignored_demonstration_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "libero"
    revision = _commit_source(source, ignore_runtime_data=True)
    demonstration = source / "libero/datasets/libero_spatial/demo.hdf5"
    demonstration.parent.mkdir(parents=True)
    demonstration.write_bytes(b"optional demonstration trajectory")
    monkeypatch.setattr(provenance, "LIBERO_ROOT", source)
    monkeypatch.setattr(provenance, "PINNED_LIBERO_REVISION", revision)

    assert provenance.require_pinned_source() == (source.resolve(), revision)


def test_preflight_rejects_python_inside_an_ignored_runtime_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "libero"
    revision = _commit_source(source, ignore_runtime_data=True)
    shadow = source / "libero/datasets/shadow.py"
    shadow.parent.mkdir(parents=True)
    shadow.write_text("SHADOW = True\n", encoding="utf-8")
    monkeypatch.setattr(provenance, "LIBERO_ROOT", source)
    monkeypatch.setattr(provenance, "PINNED_LIBERO_REVISION", revision)

    with pytest.raises(RuntimeError, match="can affect dataset preparation"):
        provenance.require_pinned_source()


def test_preflight_rejects_untracked_importable_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "libero"
    revision = _commit_source(source)
    (source / "libero/libero/benchmark/shadow.py").write_text("SHADOW = True\n", encoding="utf-8")
    monkeypatch.setattr(provenance, "LIBERO_ROOT", source)
    monkeypatch.setattr(provenance, "PINNED_LIBERO_REVISION", revision)

    with pytest.raises(RuntimeError, match="can affect dataset preparation"):
        provenance.require_pinned_source()


def test_pinned_checkout_wins_over_an_installed_regular_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clean_libero_modules: None,
) -> None:
    pinned = _write_importable_libero(tmp_path / "pinned", marker="pinned")
    installed = _write_importable_libero(tmp_path / "installed", marker="installed")
    (installed / "libero/__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(installed))

    previous = ModuleType("libero")
    previous.__path__ = [str(installed / "libero")]
    sys.modules["libero"] = previous
    original_path = tuple(sys.path)
    original_config = os.environ.get("LIBERO_CONFIG_PATH")

    with benchmark_api(pinned) as get_benchmark_dict:
        assert get_benchmark_dict() == {"source": "pinned"}
        assert os.environ["LIBERO_CONFIG_PATH"]

    assert sys.modules["libero"] is previous
    assert tuple(sys.path) == original_path
    assert os.environ.get("LIBERO_CONFIG_PATH") == original_config
    assert not list(pinned.rglob("__pycache__"))
