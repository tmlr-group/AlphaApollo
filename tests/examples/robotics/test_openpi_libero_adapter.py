"""CPU tests for ``OpenPILiberoAdapter`` (#294 policy-layer slice).

``openpi_client.image_tools`` is stubbed via ``sys.modules`` so the base
install never needs it. The stub keeps the official helpers' contracts
(returns after resize, uint8 conversion) while staying deterministic; the
real helpers are exercised by the pinned-evaluator parity case, not here.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest


@pytest.fixture()
def image_tools_stub(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    def resize_with_pad(image: np.ndarray, height: int, width: int) -> np.ndarray:
        assert (height, width) == (224, 224)
        return image  # shape stand-in: resize fidelity belongs to the parity case

    def convert_to_uint8(image: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(image, dtype=np.uint8)

    module = types.ModuleType("openpi_client.image_tools")
    module.resize_with_pad = resize_with_pad  # type: ignore[attr-defined]
    module.convert_to_uint8 = convert_to_uint8  # type: ignore[attr-defined]
    package = types.ModuleType("openpi_client")
    monkeypatch.setitem(sys.modules, "openpi_client", package)
    monkeypatch.setitem(sys.modules, "openpi_client.image_tools", module)
    return module


def _adapter():
    from examples.robotics.openpi_libero_adapter import OpenPILiberoAdapter

    return OpenPILiberoAdapter()


def _proprio() -> dict:
    return {
        "robot0_eef_pos": [0.1, 0.2, 0.3],
        "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],  # identity rotation
        "robot0_gripper_qpos": [0.04, 0.04],
    }


def _frame() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)


def test_encode_rotates_180_and_builds_official_keys(image_tools_stub) -> None:
    frame = _frame()
    encoded = _adapter().encode(
        instruction="put the bowl on the plate",
        fixed_rgb=frame,
        wrist_rgb=frame,
        proprio=_proprio(),
    )
    assert set(encoded) == {
        "observation/image",
        "observation/wrist_image",
        "observation/state",
        "prompt",
    }
    np.testing.assert_array_equal(encoded["observation/image"], frame[::-1, ::-1])
    np.testing.assert_array_equal(encoded["observation/wrist_image"], frame[::-1, ::-1])
    assert encoded["observation/state"].shape == (8,)  # 3 + 3 + 2
    np.testing.assert_allclose(encoded["observation/state"][:3], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(encoded["observation/state"][3:6], [0.0, 0.0, 0.0])  # identity quat
    assert encoded["prompt"] == "put the bowl on the plate"


def test_encode_pads_zero_wrist_when_absent(image_tools_stub) -> None:
    encoded = _adapter().encode(
        instruction="task", fixed_rgb=_frame(), wrist_rgb=None, proprio=_proprio()
    )
    assert encoded["observation/wrist_image"].shape == (224, 224, 3)
    assert not encoded["observation/wrist_image"].any()


@pytest.mark.parametrize(
    ("instruction", "proprio"),
    [
        ("", None),
        ("   ", None),
        ("task", {"robot0_eef_pos": [0, 0, 0]}),  # missing quat and qpos
    ],
)
def test_encode_refuses_bad_inputs(image_tools_stub, instruction, proprio) -> None:
    with pytest.raises(ValueError):
        _adapter().encode(
            instruction=instruction,
            fixed_rgb=_frame(),
            wrist_rgb=None,
            proprio=proprio if proprio is not None else _proprio(),
        )


def test_encode_refuses_non_hwc_frame(image_tools_stub) -> None:
    with pytest.raises(ValueError, match="HxWx3"):
        _adapter().encode(
            instruction="task",
            fixed_rgb=np.zeros((3, 256, 256), dtype=np.uint8),
            wrist_rgb=None,
            proprio=_proprio(),
        )


def test_decode_returns_finite_float32_chunk() -> None:
    chunk = _adapter().decode({"actions": np.zeros((10, 7))})
    assert chunk.shape == (10, 7)
    assert chunk.dtype == np.float32


@pytest.mark.parametrize(
    "output",
    [
        {},  # missing key
        {"actions": np.zeros(7)},  # wrong rank
        {"actions": np.zeros((10, 8))},  # wrong width
        {"actions": np.zeros((0, 7))},  # empty chunk
        {"actions": np.full((10, 7), np.nan)},  # non-finite
    ],
)
def test_decode_refuses_malformed_output(output) -> None:
    with pytest.raises(ValueError):
        _adapter().decode(output)
