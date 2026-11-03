"""Legacy entry points delegate to the independent application owner."""

import subprocess
import sys
from importlib.resources import files

from alphacore_gui.http import WorkbenchServer

from alphaapollo.workbench.http import WorkbenchServer as LegacyServer


def test_transport_and_assets_have_one_canonical_owner():
    assert LegacyServer is WorkbenchServer
    assert not files("alphaapollo.workbench").joinpath("web").is_dir()
    assert files("alphacore_gui").joinpath("web", "app.js").is_file()


def test_legacy_launcher_preserves_independent_help_arguments():
    result = subprocess.run(
        [sys.executable, "-m", "alphaapollo.workbench", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for option in ("--registry", "--state", "--port"):
        assert option in result.stdout
