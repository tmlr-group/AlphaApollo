"""Compile the real clamp layer against Vulkan headers with a CPU-only next layer."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def layer_probe(tmp_path_factory):
    compiler = shutil.which("cc")
    headers = Path(os.environ.get("VULKAN_INCLUDE", "/usr/include"))
    if not compiler or not (headers / "vulkan/vk_layer.h").is_file():
        pytest.skip("A C compiler and Vulkan headers are required (set VULKAN_INCLUDE)")
    root = Path(__file__).resolve().parents[5]
    source = root / "examples/robotics/vulkan_clamp_layer/clamp_max_allocation_layer.c"
    probe = tmp_path_factory.mktemp("vulkan-layer") / "probe"
    completed = subprocess.run(
        [
            compiler,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-D_POSIX_C_SOURCE=200809L",
            f'-DALPHAAPOLLO_LAYER_SOURCE="{source}"',
            "-I",
            str(headers),
            str(Path(__file__).with_name("vulkan_layer_probe.c")),
            "-pthread",
            "-o",
            str(probe),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return probe


@pytest.mark.parametrize(
    "case",
    [
        "lifecycle",
        "capacity",
        "allocation_failure",
        "routing",
        "clamp",
        "parallel",
        "reentrant_destroy",
    ],
)
def test_clamp_layer_owned_dispatch_and_limit_only_behavior(layer_probe, case):
    completed = subprocess.run([str(layer_probe), case], capture_output=True, text=True, timeout=10)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout == f"{case} passed; no Vulkan driver or GPU executed\n"
