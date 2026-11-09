"""SDK namespace ownership across a later simulator import-path change."""

import importlib
import sys
from pathlib import Path

import pytest

from alphaapollo.domains.robotics.runtime.backends.robodojo.worker import _prepare_native_imports


@pytest.fixture
def isolated_utils():
    saved = {
        name: module
        for name, module in sys.modules.items()
        if name == "utils" or name.startswith("utils.")
    }
    paths = sys.path[:]
    for name in saved:
        sys.modules.pop(name)
    try:
        yield
    finally:
        for name in list(sys.modules):
            if name == "utils" or name.startswith("utils."):
                sys.modules.pop(name)
        sys.modules.update(saved)
        sys.path[:] = paths
        importlib.invalidate_caches()


def sdk(tmp_path):
    root = tmp_path / "sdk"
    (root / "utils").mkdir(parents=True)
    (root / "utils/load_file.py").write_text("owner = 'sdk'\n")
    (root / "utils/pipeline_utils.py").write_text("owner = 'sdk'\n")
    return root


def test_sdk_helpers_survive_later_regular_utils_package(tmp_path, isolated_utils):
    root = sdk(tmp_path)
    _prepare_native_imports(root)
    toolkit = tmp_path / "toolkit"
    (toolkit / "utils").mkdir(parents=True)
    (toolkit / "utils/__init__.py").write_text("owner = 'toolkit'\n")
    # A later regular package wins over an unbound namespace package even when
    # its path follows the SDK; this models the failure observed after Kit boot.
    sys.path.insert(0, str(toolkit))
    importlib.invalidate_caches()
    for name in ("load_file", "pipeline_utils"):
        module = importlib.import_module(f"utils.{name}")
        assert Path(module.__file__) == root / "utils" / f"{name}.py"
        assert module.owner == "sdk"


def test_foreign_loaded_utils_is_rejected_without_importing_its_helpers(tmp_path, isolated_utils):
    root = sdk(tmp_path)
    toolkit = tmp_path / "toolkit"
    (toolkit / "utils").mkdir(parents=True)
    (toolkit / "utils/__init__.py").write_text("owner = 'toolkit'\n")
    (toolkit / "utils/load_file.py").write_text("raise AssertionError('foreign helper ran')\n")
    sys.path.insert(0, str(toolkit))
    parent = importlib.import_module("utils")
    with pytest.raises(RuntimeError, match="outside its checked SDK"):
        _prepare_native_imports(root)
    assert sys.modules["utils"] is parent
    assert "utils.load_file" not in sys.modules
