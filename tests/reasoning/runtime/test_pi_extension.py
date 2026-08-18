"""Executable contract test for the TypeScript pi MCP extension."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_NODE = shutil.which("node")
_CONTRACT = Path(__file__).parent / "fixtures" / "pi_extension_image_contract.mjs"


def _supports_transform_types() -> bool:
    if _NODE is None:
        return False
    probe = subprocess.run(
        [_NODE, "--experimental-transform-types", "--eval", ""],
        check=False,
        capture_output=True,
        timeout=5,
    )
    return probe.returncode == 0


def test_pi_extension_preserves_mcp_image_content() -> None:
    if not _supports_transform_types():
        if os.environ.get("CI"):
            pytest.fail("CI must provide Node.js with TypeScript transform support")
        pytest.skip("a Node.js release with TypeScript transform support is required")

    completed = subprocess.run(
        [_NODE, "--experimental-transform-types", str(_CONTRACT)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
