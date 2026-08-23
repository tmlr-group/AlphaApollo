"""Contracts for the pinned official LIBERO Dataset conformance runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alphaapollo.data_preprocess.robotics import check_libero_dataset as check
from alphaapollo.data_preprocess.robotics.prepare_libero import LIBERO_SUITES


def _write_fake_checkout(root: Path) -> tuple[Path, Path]:
    package_root = root / "libero" / "libero"
    benchmark = package_root / "benchmark"
    benchmark.mkdir(parents=True)
    (root / "libero" / "__init__.py").write_text("", encoding="utf-8")
    (package_root / "__init__.py").write_text("", encoding="utf-8")
    (package_root / "assets").mkdir()
    for suite in LIBERO_SUITES:
        bddl_root = package_root / "bddl_files" / suite
        init_root = package_root / "init_files" / suite
        bddl_root.mkdir(parents=True)
        init_root.mkdir(parents=True)
        (bddl_root / f"{suite}_task.bddl").write_text(
            f"official BDDL fixture for {suite}\n",
            encoding="utf-8",
        )
        (init_root / f"{suite}_task.pruned_init").write_bytes(
            f"official Initial-State fixture for {suite}\n".encode()
        )
    (benchmark / "__init__.py").write_text(
        """
SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_90",
    "libero_10",
)


class _Task:
    def __init__(self, suite):
        self.name = f"{suite}_task"
        self.language = f"complete the {suite} task"
        self.problem = "Libero"
        self.problem_folder = suite
        self.bddl_file = f"{suite}_task.bddl"
        self.init_states_file = f"{suite}_task.pruned_init"


class _Suite:
    def __init__(self, suite, task_order_index):
        if task_order_index != 0:
            raise ValueError(task_order_index)
        self.suite = suite

    def get_num_tasks(self):
        return 1

    def get_task(self, index):
        if index != 0:
            raise IndexError(index)
        return _Task(self.suite)

    def get_task_init_states(self, index):
        if index != 0:
            raise IndexError(index)
        return [[0.0, 1.0], [2.0, 3.0]]

    def get_task_demonstration(self, index):
        if index != 0:
            raise IndexError(index)
        return f"{self.suite}/{self.suite}_task_demo.hdf5"


def _factory(suite):
    return lambda task_order_index: _Suite(suite, task_order_index)


def get_benchmark_dict():
    return {suite: _factory(suite) for suite in SUITES}
""".lstrip(),
        encoding="utf-8",
    )
    return root, package_root


@pytest.fixture
def small_official_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check, "EXPECTED_TASK_COUNTS", dict.fromkeys(LIBERO_SUITES, 1))
    monkeypatch.setattr(check, "EXPECTED_INITIAL_STATES_PER_TASK", 2)


def test_initial_state_fingerprint_covers_shape_dtype_and_content() -> None:
    first = check._initial_states_record(
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
        suite="libero_spatial",
        task_index=0,
    )
    same = check._initial_states_record(
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
        suite="libero_spatial",
        task_index=0,
    )
    changed = check._initial_states_record(
        np.array([[1.0, 2.0], [3.0, 5.0]], dtype=np.float64),
        suite="libero_spatial",
        task_index=0,
    )

    assert first == same
    assert first["count"] == 2
    assert first["shape"] == [2, 2]
    assert first["dtype"] == np.dtype(np.float64).str
    assert first["content_sha256"] != changed["content_sha256"]


@pytest.mark.parametrize(
    "states",
    [np.array([]), np.array([[object()]], dtype=object), np.array([[np.nan]])],
)
def test_initial_state_fingerprint_refuses_unusable_state_data(states: np.ndarray) -> None:
    with pytest.raises(RuntimeError, match="Initial States"):
        check._initial_states_record(states, suite="libero_spatial", task_index=0)


def test_full_runner_checks_every_partition_and_two_builds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    small_official_contract: None,
) -> None:
    checkout, package_root = _write_fake_checkout(tmp_path / "LIBERO")

    def fake_provenance(path: Path, expected_revision: str) -> dict[str, object]:
        assert path == checkout.resolve()
        return {
            "checkout_revision": expected_revision,
            "checkout_clean": True,
            "package_directories": ["assets", "bddl_files", "benchmark", "init_files"],
            "package_root": package_root,
        }

    monkeypatch.setattr(check, "_checkout_provenance", fake_provenance)

    report = check.run_conformance(
        checkout_path=checkout,
        expected_revision="official-fixture-revision",
    )

    assert report["status"] == "passed"
    assert report["coverage"] == {
        "task_count": 5,
        "initial_state_count": 10,
        "prepared_row_count": 10,
    }
    assert report["checks"]["two_build_determinism"] == "passed"
    assert list(report["suites"]) == list(LIBERO_SUITES)
    assert all(suite["prepared_row_count"] == 2 for suite in report["suites"].values())
    assert all(
        len(suite["tasks"][0]["initial_states"]["content_sha256"]) == 64
        for suite in report["suites"].values()
    )
    assert str(tmp_path) not in json.dumps(report)
    assert not list(checkout.rglob("__pycache__"))


def test_runner_fails_closed_on_official_task_count_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    small_official_contract: None,
) -> None:
    checkout, package_root = _write_fake_checkout(tmp_path / "LIBERO")
    monkeypatch.setitem(check.EXPECTED_TASK_COUNTS, "libero_spatial", 2)

    with pytest.raises(RuntimeError, match="task count mismatch"):
        check._official_snapshot(checkout, package_root)


def test_main_writes_a_machine_readable_failure_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_path = tmp_path / "reports" / "libero.json"

    def fail(**_: object) -> dict[str, object]:
        raise RuntimeError("fixture conformance failure")

    monkeypatch.setattr(check, "run_conformance", fail)

    assert (
        check.main(
            [
                "--checkout-path",
                str(tmp_path / "checkout"),
                "--report",
                str(report_path),
            ]
        )
        == 1
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["error"] == {
        "type": "RuntimeError",
        "message": "fixture conformance failure",
    }


def test_checkout_provenance_requires_the_exact_clean_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, _package_root = _write_fake_checkout(tmp_path / "LIBERO")

    def clean_git(_path: Path, *arguments: str) -> str:
        return "expected-revision" if arguments[0] == "rev-parse" else ""

    monkeypatch.setattr(check, "_git", clean_git)
    provenance = check._checkout_provenance(checkout, "expected-revision")
    assert provenance["checkout_revision"] == "expected-revision"
    assert provenance["checkout_clean"] is True

    def dirty_git(_path: Path, *arguments: str) -> str:
        return "expected-revision" if arguments[0] == "rev-parse" else " M task.bddl"

    monkeypatch.setattr(check, "_git", dirty_git)
    with pytest.raises(RuntimeError, match="tracked or untracked changes"):
        check._checkout_provenance(checkout, "expected-revision")
