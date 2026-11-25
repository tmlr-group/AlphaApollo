"""The LIBERO adapter works on the default Core SDK and the coordinated install.

``compiled_model_cache`` and ``png_pipeline`` are optional coordinated Core
extensions. Importing the robotics workflow entry point, constructing the
default LIBERO adapter and encoding observations must all keep working on the
default Core SDK baseline (extensions absent), while the coordinated Direct
installation still uses the bounded PNG pipeline and the opt-in model cache.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from alphacore.environments.robotics.png_pipeline import PngPipeline

import alphaapollo
from alphaapollo.domains.robotics.runtime.backends.libero import LiberoBackend
from alphaapollo.domains.robotics.runtime.backends.libero import observation as libero_observation
from tests.unit.common.execution.robotics.test_libero_backend import (
    _backend,
    _context,
    _Env,
    _task,
)

_BLOCKED_MODULES = (
    "alphacore.environments.robotics.compiled_model_cache",
    "alphacore.environments.robotics.png_pipeline",
)


@pytest.fixture
def default_core_sdk(monkeypatch):
    """Simulate a Core installation without the optional serving extensions."""

    for name in _BLOCKED_MODULES:
        monkeypatch.setitem(sys.modules, name, None)


def test_workflow_imports_and_default_construction_on_default_core_sdk():
    """Import the evaluation entry point in a fresh interpreter without extensions."""

    repository_root = Path(alphaapollo.__file__).parent.parent
    program = "\n".join(
        [
            "import sys",
            *(
                f'sys.modules["{name}"] = None  # optional Core extension absent'
                for name in _BLOCKED_MODULES
            ),
            "from alphaapollo.workflows.robotics import run_robotics_evaluation",
            "from alphaapollo.domains.robotics.runtime.backends.libero.model_cache import (",
            "    compiled_models,",
            ")",
            "from alphaapollo.domains.robotics.runtime.backends.libero import LiberoBackend",
            "backend = LiberoBackend()",
            "backend.close()",
            "print('baseline-ok')",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(repository_root)},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "baseline-ok" in result.stdout


def test_default_adapter_reset_encoding_on_default_core_sdk(default_core_sdk, tmp_path):
    backend = _backend(_Env(), tmp_path / "artifacts")
    try:
        assert isinstance(backend._observations._images, libero_observation._InlineImages)
        reset = backend.reset(_task(), _context(0))
        roles = reset.observation.backend_metadata["artifact_roles"]
        assert sorted(roles) == ["fixed_camera", "wrist_camera"]
    finally:
        backend.close()


def test_baseline_pipeline_encodes_and_surfaces_failures(default_core_sdk):
    encoded = []

    def encoder(image):
        encoded.append(image)
        return b"png"

    pipeline = libero_observation._InlineImages(encoder)
    futures = pipeline.submit_many({"agentview": [[0]], "wrist": [[1]]})
    assert {name: future.result() for name, future in futures.items()} == {
        "agentview": b"png",
        "wrist": b"png",
    }
    assert encoded == [[[0]], [[1]]]
    pipeline.finish(futures)
    pipeline.close()

    failing = libero_observation._InlineImages(lambda image: 42)
    futures = failing.submit_many({"agentview": [[0]]})
    with pytest.raises(TypeError, match="image_encoder must return bytes"):
        failing.finish(futures)


def test_opt_in_model_cache_requires_the_coordinated_extension(default_core_sdk, tmp_path):
    with pytest.raises(ImportError, match="compiled_model_cache"):
        LiberoBackend(model_cache_dir=tmp_path / "models")


def test_coordinated_install_uses_bounded_pipeline_and_cache(tmp_path):
    backend = _backend(_Env(), tmp_path / "artifacts", model_cache_dir=tmp_path / "models")
    try:
        assert isinstance(backend._observations._images, PngPipeline)
        assert backend._model_cache is not None
    finally:
        backend.close()


def test_coordinated_reset_encoding_matches_baseline_contract(tmp_path):
    backend = _backend(_Env(), tmp_path / "artifacts")
    try:
        reset = backend.reset(_task(), _context(0))
        roles = reset.observation.backend_metadata["artifact_roles"]
        assert sorted(roles) == ["fixed_camera", "wrist_camera"]
    finally:
        backend.close()
