"""Contract tests for canonical LIBERO checkout preparation."""

from __future__ import annotations

import importlib
import json
import os
import py_compile
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.data_preprocess import read_prepared
from alphaapollo.data_preprocess.robotics.prepare_libero import (
    _benchmark_api,
    _initial_state_load_compat,
    main,
    prepare_from_checkout,
)

_ENVIRONMENT_VERSION = "libero-fixture-revision"


def _write_fake_libero_checkout(root: Path) -> Path:
    benchmark = root / "libero" / "libero" / "benchmark"
    benchmark.mkdir(parents=True)
    (root / "libero" / "__init__.py").write_text("", encoding="utf-8")
    (root / "libero" / "libero" / "__init__.py").write_text("", encoding="utf-8")
    (benchmark / "__init__.py").write_text(
        """
class _Task:
    name = "open_drawer"
    language = "open the top drawer"
    problem = "Libero"
    problem_folder = "libero_spatial"
    bddl_file = "open_drawer.bddl"
    init_states_file = "open_drawer.pruned_init"


class _Suite:
    def __init__(self, task_order_index):
        if task_order_index != 0:
            raise ValueError(task_order_index)

    def get_num_tasks(self):
        return 1

    def get_task(self, index):
        if index != 0:
            raise IndexError(index)
        return _Task()

    def get_task_init_states(self, index):
        return [[0.0], [1.0]]

    def get_task_demonstration(self, index):
        return "libero_spatial/open_drawer_demo.hdf5"


def get_benchmark_dict():
    return {"libero_spatial": _Suite}
""".lstrip(),
        encoding="utf-8",
    )
    return root


def _commit_checkout(checkout: Path) -> str:
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    subprocess.run(
        ["git", "-C", str(checkout), "config", "user.email", "tests@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(checkout), "config", "user.name", "AlphaApollo Tests"],
        check=True,
    )
    subprocess.run(["git", "-C", str(checkout), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(checkout), "commit", "-qm", "fixture"],
        check=True,
    )
    revision = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return revision


def _commit_fake_libero_checkout(root: Path) -> tuple[Path, str]:
    checkout = _write_fake_libero_checkout(root)
    return checkout, _commit_checkout(checkout)


def test_libero_initial_state_safe_globals_are_scoped_to_the_import_session() -> None:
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
        torch=SimpleNamespace(
            serialization=SimpleNamespace(safe_globals=_SafeGlobals),
        )
    )

    with _initial_state_load_compat(module):
        assert active
        assert captured

    assert not active


def test_libero_canonical_path_generates_rows_from_the_official_api(
    tmp_path: Path,
) -> None:
    checkout = _write_fake_libero_checkout(tmp_path / "checkout")

    prepared = prepare_from_checkout(
        checkout_path=checkout,
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        source_revision="official-fixture-revision",
        output_root=tmp_path / "prepared",
        output_format="jsonl",
    )

    examples = read_prepared("libero_spatial", "v1", tmp_path / "prepared")
    assert len(examples) == 2
    assert [example.env_payload["initial_state_index"] for example in examples] == [0, 1]
    assert all(example.statement == "open the top drawer" for example in examples)
    assert all(example.env_payload["task_name"] == "open_drawer" for example in examples)
    assert all(
        example.env_payload["demonstration_path"] == "libero_spatial/open_drawer_demo.hdf5"
        for example in examples
    )
    assert all(example.source_revision == "official-fixture-revision" for example in examples)
    assert all(
        example.source_uri == "https://github.com/Lifelong-Robot-Learning/LIBERO"
        for example in examples
    )
    assert all(example.extra["source_metadata"]["problem"] == "Libero" for example in examples)

    manifest = json.loads((prepared.root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["data_source"].startswith("libero://checkout/")
    assert manifest["source_revision"] == "official-fixture-revision"
    assert not list(checkout.rglob("__pycache__"))


@pytest.mark.parametrize("source_revision", [None, "HEAD"])
def test_libero_git_checkout_records_its_actual_head(
    tmp_path: Path,
    source_revision: str | None,
) -> None:
    checkout, revision = _commit_fake_libero_checkout(tmp_path / "checkout")

    prepared = prepare_from_checkout(
        checkout_path=checkout,
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        source_revision=source_revision,
        output_root=tmp_path / "prepared",
        output_format="jsonl",
    )

    manifest = json.loads((prepared.root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_revision"] == revision


def test_libero_git_checkout_rejects_a_revision_other_than_head(tmp_path: Path) -> None:
    checkout, previous_revision = _commit_fake_libero_checkout(tmp_path / "checkout")
    subprocess.run(
        ["git", "-C", str(checkout), "commit", "--allow-empty", "-qm", "next"],
        check=True,
    )

    with pytest.raises(ValueError, match="does not match checkout_path HEAD"):
        prepare_from_checkout(
            checkout_path=checkout,
            suite="libero_spatial",
            environment_version=_ENVIRONMENT_VERSION,
            source_revision=previous_revision,
            output_root=tmp_path / "prepared",
            output_format="jsonl",
        )

    assert not (tmp_path / "prepared").exists()


def test_libero_git_checkout_rejects_worktree_changes(tmp_path: Path) -> None:
    checkout, _revision = _commit_fake_libero_checkout(tmp_path / "checkout")
    benchmark = checkout / "libero" / "libero" / "benchmark" / "__init__.py"
    benchmark.write_text(
        benchmark.read_text(encoding="utf-8").replace(
            "open the top drawer",
            "changed outside HEAD",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="content matching HEAD"):
        prepare_from_checkout(
            checkout_path=checkout,
            suite="libero_spatial",
            environment_version=_ENVIRONMENT_VERSION,
            output_root=tmp_path / "prepared",
            output_format="jsonl",
        )


@pytest.mark.parametrize("index_flag", ["--assume-unchanged", "--skip-worktree"])
def test_libero_git_checkout_rejects_hidden_index_changes(
    tmp_path: Path,
    index_flag: str,
) -> None:
    checkout, _revision = _commit_fake_libero_checkout(tmp_path / "checkout")
    relative = Path("libero/libero/benchmark/__init__.py")
    subprocess.run(
        ["git", "-C", str(checkout), "update-index", index_flag, "--", str(relative)],
        check=True,
    )
    benchmark = checkout / relative
    benchmark.write_text(
        benchmark.read_text(encoding="utf-8").replace(
            "open the top drawer",
            "hidden outside HEAD",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="index flags"):
        prepare_from_checkout(
            checkout_path=checkout,
            suite="libero_spatial",
            environment_version=_ENVIRONMENT_VERSION,
            output_root=tmp_path / "prepared",
            output_format="jsonl",
        )


def test_libero_git_checkout_rejects_ignored_package_files(tmp_path: Path) -> None:
    checkout = _write_fake_libero_checkout(tmp_path / "checkout")
    ignored = Path("libero/libero/benchmark/local_override.py")
    (checkout / ".gitignore").write_text(f"/{ignored}\n", encoding="utf-8")
    _commit_checkout(checkout)
    (checkout / ignored).write_text("raise RuntimeError\n", encoding="utf-8")

    with pytest.raises(ValueError, match="ignored file"):
        prepare_from_checkout(
            checkout_path=checkout,
            suite="libero_spatial",
            environment_version=_ENVIRONMENT_VERSION,
            output_root=tmp_path / "prepared",
            output_format="jsonl",
        )


def test_libero_canonical_path_ignores_stale_checkout_bytecode(tmp_path: Path) -> None:
    checkout = _write_fake_libero_checkout(tmp_path / "checkout")
    benchmark = checkout / "libero" / "libero" / "benchmark" / "__init__.py"
    original_stat = benchmark.stat()
    py_compile.compile(str(benchmark), doraise=True)
    benchmark.write_text(
        benchmark.read_text(encoding="utf-8").replace(
            "open the top drawer",
            "open the bot drawer",
        ),
        encoding="utf-8",
    )
    os.utime(
        benchmark,
        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
    )
    assert list(checkout.rglob("*.pyc"))

    prepare_from_checkout(
        checkout_path=checkout,
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        source_revision="official-fixture-revision",
        output_root=tmp_path / "prepared",
        output_format="jsonl",
    )

    examples = read_prepared("libero_spatial", "v1", tmp_path / "prepared")
    assert all(example.statement == "open the bot drawer" for example in examples)


def test_libero_explicit_checkout_wins_over_installed_regular_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = _write_fake_libero_checkout(tmp_path / "checkout")
    # Match the official repository: its outer ``libero`` directory is a
    # namespace-package candidate rather than a regular Python package.
    (checkout / "libero" / "__init__.py").unlink()

    installed = _write_fake_libero_checkout(tmp_path / "site-packages")
    installed_benchmark = installed / "libero" / "libero" / "benchmark" / "__init__.py"
    installed_benchmark.write_text(
        installed_benchmark.read_text(encoding="utf-8").replace(
            "open the top drawer",
            "installed package task",
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(installed))
    original_libero = importlib.import_module("libero")

    with _benchmark_api(checkout) as get_benchmark_dict:
        benchmark = get_benchmark_dict()["libero_spatial"](0)
        assert benchmark.get_task(0).language == "open the top drawer"
        loaded = Path(sys.modules["libero.libero.benchmark"].__file__).resolve()
        assert loaded.is_relative_to(checkout.resolve())

    assert sys.modules["libero"] is original_libero


def test_libero_explicit_checkout_cannot_shadow_external_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = _write_fake_libero_checkout(tmp_path / "checkout")
    benchmark_path = checkout / "libero" / "libero" / "benchmark" / "__init__.py"
    benchmark_path.write_text(
        "import fixture_dependency\n\n"
        + benchmark_path.read_text(encoding="utf-8").replace(
            'language = "open the top drawer"',
            "language = fixture_dependency.MARKER",
        ),
        encoding="utf-8",
    )

    trusted = tmp_path / "trusted-site-packages"
    trusted.mkdir()
    (trusted / "fixture_dependency.py").write_text(
        'MARKER = "trusted dependency"\n',
        encoding="utf-8",
    )
    ignored_source = tmp_path / "ignored_dependency.py"
    ignored_source.write_text('MARKER = "checkout shadow"\n', encoding="utf-8")
    py_compile.compile(
        str(ignored_source),
        cfile=str(checkout / "fixture_dependency.pyc"),
        doraise=True,
    )
    ignored_source.unlink()
    (checkout / ".gitignore").write_text("/fixture_dependency.pyc\n", encoding="utf-8")

    monkeypatch.syspath_prepend(str(trusted))
    monkeypatch.syspath_prepend(str(checkout))
    monkeypatch.delitem(sys.modules, "fixture_dependency", raising=False)
    original_path = tuple(sys.path)

    with _benchmark_api(checkout) as get_benchmark_dict:
        benchmark = get_benchmark_dict()["libero_spatial"](0)
        assert benchmark.get_task(0).language == "trusted dependency"
        assert all(
            not isinstance(entry, (str, os.PathLike))
            or Path(entry or os.curdir).resolve() != checkout.resolve()
            for entry in sys.path
        )

    assert tuple(sys.path) == original_path
    assert sys.modules["fixture_dependency"].MARKER == "trusted dependency"


def test_libero_explicit_checkout_rejects_a_preloaded_shadow_dependency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = _write_fake_libero_checkout(tmp_path / "checkout")
    shadow_source = tmp_path / "preloaded_shadow.py"
    shadow_source.write_text('MARKER = "checkout shadow"\n', encoding="utf-8")
    py_compile.compile(
        str(shadow_source),
        cfile=str(checkout / "preloaded_shadow.pyc"),
        doraise=True,
    )
    shadow_source.unlink()
    (checkout / ".gitignore").write_text("/preloaded_shadow.pyc\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(checkout))
    monkeypatch.delitem(sys.modules, "preloaded_shadow", raising=False)
    try:
        shadow = importlib.import_module("preloaded_shadow")
        assert Path(shadow.__file__).resolve().is_relative_to(checkout.resolve())

        with pytest.raises(RuntimeError, match="already loaded from it"):
            with _benchmark_api(checkout):
                pytest.fail("the contaminated checkout session must not start")
    finally:
        sys.modules.pop("preloaded_shadow", None)


def test_libero_checkout_imports_are_serialized_and_restore_process_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_checkout = _write_fake_libero_checkout(tmp_path / "first")
    second_checkout = _write_fake_libero_checkout(tmp_path / "second")
    second_benchmark = second_checkout / "libero" / "libero" / "benchmark" / "__init__.py"
    second_benchmark.write_text(
        second_benchmark.read_text(encoding="utf-8").replace(
            "open the top drawer",
            "open the bot drawer",
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("LIBERO_CONFIG_PATH", "alphaapollo-original-config")
    original_path = tuple(sys.path)
    original_dont_write_bytecode = sys.dont_write_bytecode
    original_pycache_prefix = sys.pycache_prefix
    original_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "libero" or name.startswith("libero.")
    }
    second_attempting = threading.Event()
    second_entered = threading.Event()
    results: dict[str, str] = {}
    errors: list[BaseException] = []

    def load_second_checkout() -> None:
        second_attempting.set()
        try:
            with _benchmark_api(second_checkout) as get_benchmark_dict:
                benchmark = get_benchmark_dict()["libero_spatial"](0)
                results["second"] = benchmark.get_task(0).language
                second_entered.set()
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    with _benchmark_api(first_checkout) as get_benchmark_dict:
        benchmark = get_benchmark_dict()["libero_spatial"](0)
        results["first"] = benchmark.get_task(0).language
        thread = threading.Thread(target=load_second_checkout)
        thread.start()
        assert second_attempting.wait(timeout=5)
        assert not second_entered.wait(timeout=0.25)

    assert second_entered.wait(timeout=5)
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert not errors
    assert results == {
        "first": "open the top drawer",
        "second": "open the bot drawer",
    }
    assert tuple(sys.path) == original_path
    assert sys.dont_write_bytecode is original_dont_write_bytecode
    assert sys.pycache_prefix == original_pycache_prefix
    assert os.environ["LIBERO_CONFIG_PATH"] == "alphaapollo-original-config"
    assert {
        name: module
        for name, module in sys.modules.items()
        if name == "libero" or name.startswith("libero.")
    } == original_modules


def test_libero_canonical_rows_prevent_stale_reuse(tmp_path: Path) -> None:
    checkout = _write_fake_libero_checkout(tmp_path / "checkout")
    output_root = tmp_path / "prepared"

    prepare_from_checkout(
        checkout_path=checkout,
        suite="libero_spatial",
        environment_version=_ENVIRONMENT_VERSION,
        source_revision="same-declared-revision",
        output_root=output_root,
        output_format="jsonl",
    )
    benchmark = checkout / "libero" / "libero" / "benchmark" / "__init__.py"
    benchmark.write_text(
        benchmark.read_text(encoding="utf-8").replace(
            "open the top drawer",
            "open the bottom drawer",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="different spec"):
        prepare_from_checkout(
            checkout_path=checkout,
            suite="libero_spatial",
            environment_version=_ENVIRONMENT_VERSION,
            source_revision="same-declared-revision",
            output_root=output_root,
            output_format="jsonl",
        )

    assert read_prepared("libero_spatial", "v1", output_root)[0].statement == (
        "open the top drawer"
    )


def test_libero_canonical_path_requires_an_explicit_checkout() -> None:
    with pytest.raises(ValueError, match="checkout_path"):
        prepare_from_checkout(
            checkout_path=None,
            suite="libero_spatial",
            environment_version=_ENVIRONMENT_VERSION,
            source_revision="claimed-official-revision",
        )


def test_libero_snapshot_requires_an_explicit_source_revision(tmp_path: Path) -> None:
    checkout = _write_fake_libero_checkout(tmp_path / "checkout")

    with pytest.raises(ValueError, match="source_revision"):
        prepare_from_checkout(
            checkout_path=checkout,
            suite="libero_spatial",
            environment_version=_ENVIRONMENT_VERSION,
        )


def test_libero_cli_can_use_the_canonical_checkout_path(tmp_path: Path) -> None:
    checkout = _write_fake_libero_checkout(tmp_path / "checkout")

    assert (
        main(
            [
                "--checkout-path",
                str(checkout),
                "--suite",
                "libero_spatial",
                "--environment-version",
                _ENVIRONMENT_VERSION,
                "--source-revision",
                "official-fixture-revision",
                "--format",
                "jsonl",
                "--output-root",
                str(tmp_path / "prepared"),
            ]
        )
        == 0
    )
    assert (tmp_path / "prepared" / "libero_spatial" / "v1" / "manifest.json").exists()


def test_libero_cli_requires_a_checkout() -> None:
    with pytest.raises(SystemExit):
        main(["--suite", "libero_spatial", "--environment-version", _ENVIRONMENT_VERSION])


def test_libero_canonical_identity_ignores_demonstration_availability(tmp_path: Path) -> None:
    """LIBERO ships demonstration HDF5s separately, so their absence is normal.

    Folding the demonstration into `task_uid` would give the identical task and
    initial state different ids on a machine that has not downloaded them, and
    prepared builds would stop joining.
    """

    with_demonstrations = _write_fake_libero_checkout(tmp_path / "with")
    without_demonstrations = _write_fake_libero_checkout(tmp_path / "without")
    benchmark = without_demonstrations / "libero" / "libero" / "benchmark" / "__init__.py"
    benchmark.write_text(
        benchmark.read_text(encoding="utf-8").replace(
            '        return "libero_spatial/open_drawer_demo.hdf5"',
            "        raise FileNotFoundError(index)",
        ),
        encoding="utf-8",
    )

    def prepared_examples(checkout: Path, output_root: Path) -> list:
        prepare_from_checkout(
            checkout_path=checkout,
            suite="libero_spatial",
            environment_version=_ENVIRONMENT_VERSION,
            source_revision="official-fixture-revision",
            output_root=output_root,
            output_format="jsonl",
        )
        return read_prepared("libero_spatial", "v1", output_root)

    complete = prepared_examples(with_demonstrations, tmp_path / "prepared-with")
    partial = prepared_examples(without_demonstrations, tmp_path / "prepared-without")

    assert [example.task_uid for example in complete] == [example.task_uid for example in partial]
    assert all("demonstration_path" in example.env_payload for example in complete)
    assert all("demonstration_path" not in example.env_payload for example in partial)
