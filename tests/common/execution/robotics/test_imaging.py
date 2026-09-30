"""Shared image/depth primitives keep the benchmark pixel and error contracts."""

from __future__ import annotations

import pytest

from alphaapollo.common.execution.robotics.backends import imaging
from alphaapollo.common.execution.robotics.backends.libero.observation import _encode_png


@pytest.mark.parametrize("encoder", [imaging.encode_png, _encode_png], ids=["robocasa", "libero"])
def test_png_encoding_preserves_rgb_pixels_after_uint8_conversion(encoder):
    np = pytest.importorskip("numpy")
    iio = pytest.importorskip("imageio.v3")
    pixels = np.array([[[1, 2, 3], [254, 128, 0]], [[9, 8, 7], [33, 44, 55]]], dtype=np.float32)
    encoded = encoder(pixels)
    assert encoded.startswith(b"\x89PNG\r\n\x1a\n")
    restored = iio.imread(encoded, extension=".png")
    np.testing.assert_array_equal(restored, pixels.astype(np.uint8))


@pytest.mark.parametrize(
    "encoder,prefix", [(imaging.encode_png, "benchmark"), (_encode_png, "LIBERO")]
)
@pytest.mark.parametrize("shape", [(2, 3), (2, 3, 4)])
def test_png_encoding_rejects_wrong_rgb_shape_with_benchmark_context(encoder, prefix, shape):
    np = pytest.importorskip("numpy")
    with pytest.raises(ValueError, match=rf"^{prefix} RGB image must have HxWx3 shape"):
        encoder(np.zeros(shape, dtype=np.uint8))


@pytest.mark.parametrize("single_channel", [False, True])
def test_depth_pixel_keeps_raw_row_and_accepts_scalar_or_single_channel(single_channel):
    np = pytest.importorskip("numpy")
    depth = np.array([[0.5, 0.75], [1.5, 2.0]])
    if single_channel:
        depth = depth[..., None]
    assert imaging.depth_pixel(depth, pixel_x=1, pixel_y=0) == 0.75
    assert imaging.depth_pixel(depth.tolist(), pixel_x=0, pixel_y=1) == 1.5


@pytest.mark.parametrize(
    "depth,match",
    [
        ([], "does not match the advertised camera size"),
        ([[[0.5, 1.0]]], "scalar or single-channel"),
        ([[0.0]], "invalid metric depth"),
        ([[float("nan")]], "invalid metric depth"),
        ([[float("inf")]], "invalid metric depth"),
    ],
)
def test_depth_pixel_refuses_missing_multichannel_and_invalid_metric_values(depth, match):
    with pytest.raises(ValueError, match=match):
        imaging.depth_pixel(depth, pixel_x=0, pixel_y=0)
