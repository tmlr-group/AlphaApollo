"""Consumer aliases preserve identities, fallback paths and optional boundaries."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("legacy", "canonical"),
    [
        ("common.artifacts.schemas", "artifacts.schemas"),
        *[
            (f"common.execution.robotics.{name}", f"environments.robotics.{name}")
            for name in ("schemas", "protocol", "orientation", "geometry", "_libero_initial_states")
        ],
    ],
)
def test_contract_modules_are_canonical_objects(legacy, canonical):
    assert importlib.import_module(f"alphaapollo.{legacy}") is importlib.import_module(
        f"alphacore.{canonical}"
    )


def test_source_lookup_preserves_legacy_checkout_and_explicit_roots(monkeypatch, tmp_path):
    from alphaapollo.common.execution.robotics import containers, sources

    # The stdlib-only bootstrap retains a metadata snapshot until its CLI moves.
    assert containers.VERSIONS == sources.VERSIONS
    monkeypatch.delenv("ALPHAAPOLLO_ROBOTICS_SOURCES", raising=False)
    monkeypatch.delenv("ALPHACORE_ROBOTICS_SOURCES", raising=False)
    name = next(iter(sources.VERSIONS))
    assert (
        sources.source(name)
        == (Path(sources.__file__).resolve().parents[4] / "third_party" / name).resolve()
    )
    monkeypatch.setenv("ALPHAAPOLLO_ROBOTICS_SOURCES", str(tmp_path / "legacy"))
    assert sources.source(name) == (tmp_path / "legacy" / name).resolve()
    monkeypatch.setenv("ALPHACORE_ROBOTICS_SOURCES", str(tmp_path / "core"))
    assert sources.source(name) == (tmp_path / "core" / name).resolve()


def test_state_binding_and_receipt_types_share_core_identity():
    from alphacore.environments.bio import state_model as core
    from alphacore.environments.bio.state_receipts import StateInferenceReceipt
    from alphadiana.data_preprocess.bio import state_mapping

    from alphaapollo.common.execution.bio import state, state_model

    assert state_model.StateModelSpec is core.StateModelSpec
    assert state_model.StateModelBinding is core.StateModelBinding
    assert state.StateInferenceReceipt is StateInferenceReceipt
    assert state_model.StatePublicMapping is state_mapping.StatePublicMapping
    assert state_model.load_state_public_mapping is state_mapping.load_state_public_mapping


def test_generic_contract_imports_do_not_load_diana():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib.abc, sys\n"
            "class Reject(importlib.abc.MetaPathFinder):\n"
            " def find_spec(self, fullname, *args):\n"
            "  if fullname.split('.')[0] in {'alphadiana', 'alphahebe'}:\n"
            "   raise AssertionError('unexpected provider import: ' + fullname)\n"
            "sys.meta_path.insert(0, Reject())\n"
            "from alphaapollo.common.execution.bio.state_model import StateModelBinding\n"
            "from alphaapollo.common.execution.robotics.schemas import RobotTask\n"
            "from alphaapollo.common.execution.robotics.backends import FakeBackend\n"
            "from alphaapollo.common.artifacts.schemas import ArtifactRef\n",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("legacy", "canonical"),
    [
        ("robodojo.contracts", "robodojo_contracts"),
        ("robodojo.memory_panel", "robodojo_memory"),
        ("robodojo.runtime", "robodojo_panel"),
        ("vlabench.contracts", "vlabench_contracts"),
    ],
)
def test_benchmark_protocols_have_one_diana_owner(legacy, canonical):
    assert importlib.import_module(
        f"alphaapollo.common.execution.robotics.backends.{legacy}"
    ) is importlib.import_module(f"alphadiana.data_preprocess.robotics.protocols.{canonical}")


def test_mixed_robotics_runtime_keeps_execution_and_forwards_rules():
    from alphadiana.data_preprocess.robotics.protocols import libero, vlabench_track

    from alphaapollo.common.execution.robotics.backends.libero import runtime
    from alphaapollo.common.execution.robotics.backends.vlabench import runtime as vla

    assert runtime.horizon is libero.horizon
    assert runtime.validate_asset_metadata is libero.validate_asset_metadata
    assert runtime._LiberoProtocolValueError is libero._LiberoProtocolValueError
    assert vla.read_track is vlabench_track.read_track
    assert vla.verify_checkout is vlabench_track.verify_checkout
    assert runtime.verify.__module__.startswith("alphaapollo.")
    assert runtime.load_initial_states.__module__.startswith("alphaapollo.")
    assert vla.episode.__module__.startswith("alphaapollo.")
