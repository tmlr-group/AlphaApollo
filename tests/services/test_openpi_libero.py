"""The standalone LIBERO service launcher does not need Workflow or model imports."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_module_help_runs_without_third_party_dependencies(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            "import runpy, sys; "
            "sys.path.insert(0, sys.argv.pop(1)); "
            "runpy.run_module('alphaapollo.services.openpi_libero', run_name='__main__')",
            str(project_root),
            "--help",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert "--checkpoint-identity" in result.stdout
    assert "--host" in result.stdout
