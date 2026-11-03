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
            "from alphaapollo.common.artifacts.schemas import ArtifactRef\n",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
