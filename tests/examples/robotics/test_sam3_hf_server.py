"""The original SAM3 example remains a compatibility command."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from alphaapollo.common.execution.tools.robotics.serving import sam3
from examples.robotics.services import sam3_hf_server


def test_public_functions_delegate_to_the_packaged_service() -> None:
    assert sam3_hf_server.build_server is sam3.build_server
    assert sam3_hf_server.main is sam3.main


def test_original_script_help_outside_repository(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, str(root / "examples/robotics/services/sam3_hf_server.py"), "--help"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "--model-path" in result.stdout
    assert "--artifact-root" in result.stdout
