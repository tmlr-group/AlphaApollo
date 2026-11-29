"""Compile/register only in private XDG directories; never load the Vulkan layer."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "component",
    [
        "ordinary",
        "with spaces",
        "with&ampersand",
        'with"quote',
        "with\\backslash",
        "with#hash",
        "with\nnewline",
        "with\ttab",
        "with\x01control",
    ],
)
def test_clamp_installer_preserves_private_library_path(tmp_path, component):
    headers = Path(os.environ.get("VULKAN_INCLUDE", "/usr/include"))
    if not shutil.which("gcc") or not (headers / "vulkan/vk_layer.h").is_file():
        pytest.skip("GCC-compatible compiler and Vulkan headers required (set VULKAN_INCLUDE)")
    root = Path(__file__).resolve().parents[5]
    layer = root / "examples/robotics/vulkan_clamp_layer"
    data = tmp_path / component
    manifest = data / "vulkan/implicit_layer.d/VkLayer_alphaapollo_clamp_max_allocation.json"
    library = data / "alphaapollo-vulkan-clamp-layer/libVkLayer_alphaapollo_clamp_max_allocation.so"
    env = dict(os.environ, XDG_DATA_HOME=str(data), VULKAN_INCLUDE=str(headers))
    command = ["bash", str(layer / "install.sh")]
    try:
        installed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
        assert installed.returncode == 0, installed.stdout + installed.stderr
        assert library.is_file()
        actual = json.loads(manifest.read_text())
        expected = json.loads(
            (layer / "VkLayer_alphaapollo_clamp_max_allocation.json.in").read_text()
        )
        expected["layer"]["library_path"] = str(library)
        assert actual == expected
    finally:
        removed = subprocess.run(
            [*command, "--uninstall"], env=env, capture_output=True, text=True, timeout=10
        )
        assert removed.returncode == 0, removed.stdout + removed.stderr
        assert not library.exists() and not manifest.exists()
