"""Compatibility of the VLA facade after making its exports lazy."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_star_import_preserves_all_public_object_identities(tmp_path: Path) -> None:
    # Use a fresh interpreter: other tests may already have resolved the facade.
    script = """
import sys
sys.path.insert(0, sys.argv[1])
import alphaapollo.common.generation.vla as vla
assert 'alphaapollo.common.generation.vla.adapters' not in sys.modules
assert set(vla.__all__) <= set(dir(vla))
from alphaapollo.common.generation.vla import *
from alphaapollo.common.generation.vla import adapters, base, openpi, result
expected = {name: getattr(adapters, name) for name in adapters.__all__}
expected.update(
    VLAPolicy=base.VLAPolicy,
    PublicVLAAdapter=base.PublicVLAAdapter,
    OpenPIClientPolicy=openpi.OpenPIClientPolicy,
    VLAResult=result.VLAResult,
)
assert set(vla.__all__) == set(expected)
for name, implementation in expected.items():
    assert globals()[name] is implementation, name
    assert getattr(vla, name) is implementation, name
    assert vars(vla)[name] is implementation, name
assert not hasattr(vla, 'unknown_export')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(Path(__file__).resolve().parents[4])],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_public_adapter_contract_has_no_eager_model_or_reasoning_import(tmp_path: Path) -> None:
    script = """
import sys
sys.path.insert(0, sys.argv[1])
from alphaapollo.common.generation.vla import PublicVLAAdapter
assert PublicVLAAdapter.__module__ == 'alphaapollo.common.generation.vla.base'
assert 'numpy' not in sys.modules
assert 'alphaapollo.reasoning' not in sys.modules
assert 'alphaapollo.common.generation.vla.adapters' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(Path(__file__).resolve().parents[4])],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_openpi_alias_and_benchmark_adapters_use_public_contract() -> None:
    from alphaapollo.common.generation.vla import (
        LiberoOpenPIAdapter,
        PublicVLAAdapter,
        RoboCasaOpenPIAdapter,
    )
    from alphaapollo.common.generation.vla.adapters._openpi import OpenPIAdapterProtocol

    assert OpenPIAdapterProtocol is PublicVLAAdapter
    assert issubclass(LiberoOpenPIAdapter, PublicVLAAdapter)
    assert issubclass(RoboCasaOpenPIAdapter, PublicVLAAdapter)
