"""CPU-only contracts for the transformers-native SAM3 service."""

from __future__ import annotations

import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from alphaapollo.common.execution.tools.robotics.serving import sam3


@pytest.mark.parametrize(
    ("orientation", "expected"),
    [
        ("raw", lambda image: np.flip(image, axis=0)),
        ("rotate_180", lambda image: np.flip(image, axis=1)),
        ("upright", lambda image: image),
        (None, lambda image: image),
    ],
)
def test_planner_visible_frame_applies_the_shared_orientation_contract(
    orientation,
    expected,
) -> None:
    stored = np.arange(2 * 3 * 3, dtype=np.uint8).reshape((2, 3, 3))

    visible = sam3._planner_visible_frame(stored, orientation)

    np.testing.assert_array_equal(visible, expected(stored))
    assert visible.flags.c_contiguous


def test_fixed_camera_reference_keeps_the_selected_views_orientation() -> None:
    artifact_id = "a" * 64
    observation = {
        "rgb_views": [
            {
                "role": "wrist_camera",
                "orientation": "upright",
                "image_handle": {"artifact_id": "b" * 64},
            },
            {
                "role": "fixed_camera",
                "orientation": "raw",
                "image_handle": {"artifact_id": artifact_id},
            },
        ]
    }

    assert sam3._camera_frame_reference(observation) == (
        artifact_id,
        "raw",
    )


def test_fixed_camera_reference_rejects_an_unknown_orientation() -> None:
    observation = {
        "rgb_views": [
            {
                "role": "fixed_camera",
                "orientation": "sideways",
                "image_handle": {"artifact_id": "a" * 64},
            }
        ]
    }

    with pytest.raises(ValueError, match="image orientation is unsupported"):
        sam3._camera_frame_reference(observation)


def test_camera_selection_uses_public_name_without_falling_back() -> None:
    observation = {
        "rgb_views": [
            {
                "name": "fixed_camera",
                "role": "fixed_camera",
                "image_handle": {"artifact_id": "a" * 64},
            },
            {
                "name": "camera_view_1",
                "role": "auxiliary_camera",
                "orientation": "raw",
                "image_handle": {"artifact_id": "b" * 64},
            },
        ]
    }
    assert sam3._camera_frame_reference(observation, "camera_view_1") == (
        "b" * 64,
        "raw",
    )
    with pytest.raises(ValueError, match="no wrist_camera"):
        sam3._camera_frame_reference(observation, "wrist_camera")


def test_mask_sampling_avoids_holes_and_bounds_work() -> None:
    mask = np.ones((30, 40), dtype=bool)
    mask[5:25, 5:35] = False
    pixels = sam3._mask_pixels(mask)
    assert len(pixels) == len({tuple(p) for p in pixels}) == 64
    assert all(mask[y, x] for x, y in pixels)
    assert sam3._mask_pixels(np.zeros((3, 4), dtype=bool)) == []


def test_overlay_keeps_source_rgb_and_draws_numbered_masks(tmp_path) -> None:
    from PIL import Image

    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    mask = np.zeros((40, 40), dtype=bool)
    mask[5:35, 5:35] = True
    digest = sam3._store_overlay(
        frame, [({"grounding_pixels": [[5, 5], [10, 10], [20, 20]]}, mask)], tmp_path
    )
    rendered = np.asarray(Image.open(tmp_path / digest[:2] / digest))
    assert not frame.any()
    assert rendered.shape == frame.shape
    assert rendered[30, 30].any()  # mask tint
    assert (rendered[11:24, 10:30] > 100).any()  # antialiased white instance number


def test_overlay_labels_stay_visible_and_separate_at_image_edge(tmp_path, monkeypatch) -> None:
    from PIL import ImageDraw

    labels = []
    original = ImageDraw.ImageDraw.text

    def record(self, xy, text, *args, **kwargs):
        labels.append((xy, text))
        return original(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    sam3._store_overlay(
        frame, [({"grounding_pixels": [[255, 255]]}, None) for _ in range(10)], tmp_path
    )
    assert [text for _, text in labels] == [str(i) for i in range(1, 11)]
    assert len({xy for xy, _ in labels}) == 10
    assert all(0 <= x <= 236 and 0 <= y <= 241 for (x, y), _ in labels)


def test_server_runs_inference_on_the_planner_visible_fixed_frame(
    tmp_path,
    monkeypatch,
) -> None:
    """Exercise service wiring without importing MCP, torch, or transformers."""

    class FakeFastMCP:
        def __init__(self, _name, *, host, port) -> None:
            self.host = host
            self.port = port
            self.tools = {}

        def tool(self):
            def register(function):
                self.tools[function.__name__] = function
                return function

            return register

    fastmcp_module = ModuleType("mcp.server.fastmcp")
    fastmcp_module.FastMCP = FakeFastMCP
    server_module = ModuleType("mcp.server")
    server_module.fastmcp = fastmcp_module
    mcp_module = ModuleType("mcp")
    mcp_module.server = server_module
    monkeypatch.setitem(sys.modules, "mcp", mcp_module)
    monkeypatch.setitem(sys.modules, "mcp.server", server_module)
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", fastmcp_module)

    stored = np.arange(2 * 3 * 3, dtype=np.uint8).reshape((2, 3, 3))
    artifact_id = "a" * 64
    artifact_path = tmp_path / artifact_id[:2] / artifact_id
    artifact_path.parent.mkdir()
    artifact_path.write_bytes(b"encoded fixture")
    monkeypatch.setattr(sam3, "_decode_rgb_image", lambda _data: stored)

    class Inputs(dict):
        def to(self, _device):
            return self

    class Processor:
        def __init__(self) -> None:
            self.image = None

        def __call__(self, *, images, text, return_tensors):
            self.image = images
            assert text == "red block"
            assert return_tensors == "pt"
            return Inputs()

        def post_process_instance_segmentation(self, _outputs, *, threshold, target_sizes):
            assert threshold == 0.2
            assert target_sizes == [(2, 3)]
            return [{"boxes": None, "scores": None, "masks": None}]

    class Model:
        device = "cpu"

        def __call__(self, **_inputs):
            return object()

    processor = Processor()
    fake_torch = SimpleNamespace(no_grad=nullcontext)
    monkeypatch.setattr(
        sam3,
        "_load_model",
        lambda _model_path, _device: (Model(), processor, fake_torch),
    )
    server = sam3.build_server(
        host="127.0.0.1",
        port=8003,
        model_path="facebook/sam3",
        artifact_root=tmp_path,
        device="cpu",
    )
    observation = {
        "rgb_views": [
            {
                "role": "wrist_camera",
                "orientation": "upright",
                "image_handle": {"artifact_id": "b" * 64},
            },
            {
                "role": "fixed_camera",
                "orientation": "raw",
                "image_handle": {"artifact_id": artifact_id},
            },
        ]
    }

    result = server.tools["detect_objects"](
        observation=observation,
        query="red block",
    )

    np.testing.assert_array_equal(processor.image, np.flip(stored, axis=0))
    assert processor.image.flags.c_contiguous
    assert result["items"] == []
    assert result["metadata"]["frame"] == {"height": 2, "width": 3}
    assert result["metadata"]["pixel_frame"] == "planner_visible"
    assert result["metadata"]["input_transform"] == "flip_top_bottom"


def test_module_help_without_model_or_mcp_dependencies(tmp_path: Path) -> None:
    script = """
import runpy, sys
sys.path.insert(0, sys.argv.pop(1))
for name in ('torch', 'transformers', 'mcp'):
    sys.modules[name] = None
import alphaapollo.common.execution.tools.robotics
runpy.run_module('alphaapollo.common.execution.tools.robotics.serving.sam3',
                run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(Path(__file__).resolve().parents[6]), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    for flag in ("--host", "--port", "--model-path", "--artifact-root", "--device"):
        assert flag in result.stdout


@pytest.mark.parametrize("custom", [False, True])
def test_main_preserves_options_and_streamable_http_transport(
    monkeypatch, tmp_path, custom
) -> None:
    calls = []

    def build_server(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(run=lambda **kwargs: calls.append(kwargs))

    argv = [
        "alphaapollo-sam3",
        "--model-path",
        "model with spaces",
        "--artifact-root",
        str(tmp_path),
    ]
    if custom:
        argv += ["--host", "localhost", "--port", "8123", "--device", "cuda"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sam3, "build_server", build_server)

    sam3.main()

    assert calls == [
        {
            "host": "localhost" if custom else "127.0.0.1",
            "port": 8123 if custom else 8003,
            "model_path": "model with spaces",
            "artifact_root": tmp_path,
            "device": "cuda" if custom else "cpu",
        },
        {"transport": "streamable-http"},
    ]


def test_missing_required_flags_fail_before_model_loading(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["alphaapollo-sam3"])
    monkeypatch.setattr(sam3, "build_server", lambda **_: pytest.fail("server must not start"))
    with pytest.raises(SystemExit) as error:
        sam3.main()
    assert error.value.code == 2
