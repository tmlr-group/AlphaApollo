"""Core owns transport and assets; retired Apollo UI roots are absent."""

import subprocess
import sys
from importlib.resources import files

from alphacore_gui.http import WorkbenchServer


def test_transport_and_assets_have_one_canonical_owner():
    assert WorkbenchServer.__module__ == "alphacore_gui.http"
    assert not files("alphaapollo").joinpath("workbench").is_dir()
    assert not files("alphaapollo").joinpath("applications").is_dir()
    assert not files("alphaapollo.task_service").joinpath("web").is_dir()
    assert files("alphacore_gui").joinpath("web", "app.js").is_file()


def test_core_gui_launcher_preserves_independent_help_arguments():
    result = subprocess.run(
        [sys.executable, "-m", "alphacore_gui", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for option in ("--registry", "--state", "--port"):
        assert option in result.stdout
