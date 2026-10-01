"""Container source routing and retained provenance boundaries; no simulator imports."""

from __future__ import annotations

import importlib
import json
import os
import re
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
        "robocasa",
        "robosuite",
        "vla-evaluation-harness",
        "robodojo",
        "gpt-as-policy",
        "robodojo-openpi",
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
        source("robocasa")


def test_source_names_cannot_escape_the_root(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPHAAPOLLO_ROBOTICS_SOURCES", str(tmp_path))
    with pytest.raises(ValueError, match="unknown"):
        source("../elsewhere")


def test_default_retains_checkout_compatibility(monkeypatch):
    monkeypatch.delenv("ALPHAAPOLLO_ROBOTICS_SOURCES", raising=False)
    assert source("robocasa") == Path(__file__).resolve().parents[4] / "third_party/robocasa"


def test_source_symlink_resolves_to_actual_image_checkout(monkeypatch, tmp_path):
    root, actual = tmp_path / "sources", tmp_path / "app/robocasa"
    root.mkdir()
    actual.mkdir(parents=True)
    (root / "robocasa").symlink_to(actual, target_is_directory=True)
    monkeypatch.setenv("ALPHAAPOLLO_ROBOTICS_SOURCES", str(root))
    assert source("robocasa") == actual


def test_runtime_import_does_not_resolve_source_paths():
    code = """
from alphaapollo.common.execution.robotics.backends.robocasa import runtime
assert len(runtime.ROBOCASA_REVISION) == 40
assert len(runtime.ROBOSUITE_REVISION) == 40
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "ALPHAAPOLLO_ROBOTICS_SOURCES": "relative-invalid-until-verify"},
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("failure", ["origin", "revision", "dirty"])
def test_loaders_keep_origin_revision_and_cleanliness_checks(monkeypatch, tmp_path, failure):
    backend = importlib.import_module("alphaapollo.common.execution.robotics.backends.harness")
    name, package = "vla-evaluation-harness", "vla_eval"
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
    monkeypatch.setattr(backend, "git_output", lambda *args, **kwargs: next(outputs))
    with pytest.raises(RobotEvidenceError, match="clean"):
        backend.resolve("vla_eval.benchmarks.robocasa365.benchmark", "RoboCasa365Benchmark")


def test_runtime_build_and_metadata_select_the_same_versions():
    import yaml

    from alphaapollo.common.execution.robotics import containers
    from alphaapollo.common.execution.robotics.backends import harness
    from alphaapollo.common.execution.robotics.backends.libero import runtime as libero_runtime
    from alphaapollo.common.execution.robotics.backends.robocasa import runtime
    from alphaapollo.common.execution.robotics.sources import VERSIONS
    from alphaapollo.common.generation.vla.adapters.libero_openpi import (
        OPENPI_SOURCE_REVISION as LIBERO_OPENPI_SOURCE_REVISION,
    )
    from alphaapollo.common.generation.vla.adapters.robocasa_openpi import (
        OPENPI_SOURCE_REVISION,
    )
    from alphaapollo.data_preprocess.robotics import prepare_robocasa
    from alphaapollo.data_preprocess.robotics.prepare_liberopro import (
        LIBEROPRO_HF_REVISION,
        LIBEROPRO_HF_TREE_SHA256,
    )

    root = Path(__file__).resolve().parents[4]
    assert all(
        re.fullmatch(r"[0-9a-f]{40}", value)
        for key, value in VERSIONS.items()
        if key != "liberopro-asset-tree-sha256"
    )
    assert re.fullmatch(r"[0-9a-f]{64}", VERSIONS["liberopro-asset-tree-sha256"])
    assert containers.REVISION == harness.REVISION == VERSIONS["vla-evaluation-harness"]
    assert OPENPI_SOURCE_REVISION == VERSIONS["robocasa-openpi"]
    assert LIBERO_OPENPI_SOURCE_REVISION == VERSIONS["openpi"]
    assert LIBEROPRO_HF_REVISION == VERSIONS["liberopro-assets"]
    assert LIBEROPRO_HF_TREE_SHA256 == VERSIONS["liberopro-asset-tree-sha256"]
    assert VERSIONS["liberopro-asset-tree-sha256"] in containers.LIBEROPRO_ASSET_SCRIPT
    assert containers.CATALOG["robocasa"]["pins"] == {
        "ROBOCASA365_REF": runtime.ROBOCASA_REVISION,
        "ROBOSUITE_REF": runtime.ROBOSUITE_REVISION,
    }
    assert containers.CATALOG["libero"]["pins"] == {"LIBERO_REF": libero_runtime.LIBERO_REVISION}
    assert containers.CATALOG["liberopro"]["pins"] == {
        "LIBERO_PRO_REF": libero_runtime.LIBEROPRO_REVISION
    }
    profile = yaml.safe_load(
        (root / "alphaapollo/configs/robotics/profiles/robocasa/robocasa365_v1.yaml").read_text()
    )
    environment = yaml.safe_load(
        (root / "alphaapollo/configs/robotics/environment/robocasa.yaml").read_text()
    )
    metadata = json.loads(prepare_robocasa.SNAPSHOT_PATH.with_suffix(".meta.json").read_text())
    assert profile["benchmark_revision"] == VERSIONS["robocasa"]
    assert profile["authority_revision"] == VERSIONS["robocasa-openpi"]
    assert environment["options"]["backend"]["options"]["environment_version"] == (
        prepare_robocasa.ENVIRONMENT_VERSION
    )
    assert metadata["upstream_pins"] == {
        "robocasa": VERSIONS["robocasa"],
        "robosuite": VERSIONS["robosuite"],
    }
    # Updating Apollo pins also requires reviewing the pinned harness recipe.
    recipe = (root / "third_party/vla-evaluation-harness/docker/Dockerfile.robocasa365").read_text()
    for argument, revision in containers.CATALOG["robocasa"]["pins"].items():
        assert f"ARG {argument}={revision}" in recipe


def test_robodojo_public_imports_preserve_identity_and_shared_pins():
    from alphaapollo.common.execution.robotics.backends import robodojo, robodojo_protocol
    from alphaapollo.common.execution.robotics.backends.robodojo import (
        adapter,
        contracts,
        rpc,
        runtime,
    )
    from alphaapollo.common.execution.robotics.sources import VERSIONS

    assert robodojo.RoboDojoBackend is adapter.RoboDojoBackend
    assert robodojo.connect_robodojo is rpc.connect_robodojo
    assert robodojo_protocol.native_panel is runtime.native_panel
    assert robodojo_protocol.validate_robodojo_task is contracts.validate_robodojo_task
    assert contracts.ROBODOJO_REVISION == VERSIONS["robodojo"]
    assert contracts.GPT_AS_POLICY_REVISION == VERSIONS["gpt-as-policy"]
    assert contracts.OPENPI_REVISION == VERSIONS["robodojo-openpi"]
