"""Container source routing and retained provenance boundaries; no simulator imports."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError
from alphaapollo.common.execution.robotics.sources import source


@pytest.mark.parametrize(
    "name",
    [
        "libero",
        "liberopro",
        "calvin",
        "calvin_env",
        "robocasa",
        "robosuite",
        "robomme_benchmark",
        "vla-evaluation-harness",
    ],
)
def test_explicit_source_root_is_lazy_and_never_falls_back(monkeypatch, tmp_path, name):
    root = tmp_path / "container-sources"
    monkeypatch.setenv("ALPHAAPOLLO_ROBOTICS_SOURCES", str(root))
    assert source(name) == root / name
    assert not source(name).exists()


@pytest.mark.parametrize("root", ["", "   ", "relative"])
def test_source_root_requires_an_explicit_absolute_path(monkeypatch, root):
    monkeypatch.setenv("ALPHAAPOLLO_ROBOTICS_SOURCES", root)
    with pytest.raises(ValueError, match="absolute"):
        source("libero")


def test_source_names_cannot_escape_the_root(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPHAAPOLLO_ROBOTICS_SOURCES", str(tmp_path))
    with pytest.raises(ValueError, match="unknown"):
        source("../elsewhere")


def test_default_retains_checkout_compatibility(monkeypatch):
    monkeypatch.delenv("ALPHAAPOLLO_ROBOTICS_SOURCES", raising=False)
    assert source("libero") == Path(__file__).resolve().parents[4] / "third_party/libero"


def test_source_symlink_resolves_to_actual_image_checkout(monkeypatch, tmp_path):
    root, actual = tmp_path / "sources", tmp_path / "app/libero"
    root.mkdir()
    actual.mkdir(parents=True)
    (root / "libero").symlink_to(actual, target_is_directory=True)
    monkeypatch.setenv("ALPHAAPOLLO_ROBOTICS_SOURCES", str(root))
    assert source("libero") == actual


def test_all_constant_consumers_import_without_installed_simulators(tmp_path):
    root = tmp_path / "sources"
    code = """
from pathlib import Path
from alphaapollo.common.execution.robotics.backends.libero import runtime as libero
from alphaapollo.common.execution.robotics.backends.robocasa import scene as robocasa
from alphaapollo.data_preprocess.robotics._prepare_libero import provenance as lp
from alphaapollo.data_preprocess.robotics._prepare_calvin import provenance as cp
from alphaapollo.data_preprocess.robotics import prepare_liberopro as pp
import os
root = Path(os.environ["ALPHAAPOLLO_ROBOTICS_SOURCES"])
for actual, name in [
    (libero._OFFICIAL_LIBERO_CHECKOUT, "libero"),
    (libero._OFFICIAL_LIBEROPRO_CHECKOUT, "liberopro"),
    (robocasa._OFFICIAL_ROBOCASA_CHECKOUT, "robocasa"),
    (robocasa._OFFICIAL_ROBOSUITE_CHECKOUT, "robosuite"),
    (lp.LIBERO_ROOT, "libero"),
    (cp.CALVIN_ROOT, "calvin"),
    (cp.CALVIN_ENV_ROOT, "calvin_env"),
    (pp.LIBEROPRO_CHECKOUT, "liberopro"),
]:
    assert actual == root / name, (actual, name)
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "ALPHAAPOLLO_ROBOTICS_SOURCES": str(root)},
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("module,package", [("harness", "vla_eval"), ("robomme", "robomme")])
@pytest.mark.parametrize("failure", ["origin", "revision", "dirty"])
def test_loaders_keep_origin_revision_and_cleanliness_checks(
    monkeypatch, tmp_path, module, package, failure
):
    backend = importlib.import_module("alphaapollo.common.execution.robotics.backends." + module)
    name = "robomme_benchmark" if module == "robomme" else "vla-evaluation-harness"
    monkeypatch.setenv("ALPHAAPOLLO_ROBOTICS_SOURCES", str(tmp_path))
    checkout = tmp_path / ("wrong-origin" if failure == "origin" else name)
    monkeypatch.setattr(
        backend.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(checkout / "src" / package / "__init__.py")),
    )
    outputs = iter(
        [
            str(checkout),
            "wrong" if failure == "revision" else backend.REVISION,
            " M tracked.py" if failure == "dirty" else "",
        ]
    )
    monkeypatch.setattr(backend.subprocess, "check_output", lambda *args, **kwargs: next(outputs))
    with pytest.raises(RobotEvidenceError, match="clean"):
        if module == "harness":
            backend.resolve("vla_eval.benchmarks.libero.benchmark", "LIBEROBenchmark")
        else:
            backend._builder()
