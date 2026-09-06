from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution.robotics import (
    PublicRobotObservation,
    PublicRobotProprioception,
    PublicRobotRGBView,
    RobotCameraRole,
    RobotImageOrientation,
    RobotObservation,
)
from alphaapollo.common.execution.robotics.schemas import to_public_robot_observation
from alphaapollo.common.execution.workspace import ArtifactStore
from alphaapollo.common.generation.vla import RoboCasaOpenPIAdapter
from alphaapollo.common.generation.vla.adapters.robocasa_openpi import (
    NATIVE_ACTION_CHUNK_SIZE,
    NATIVE_ACTION_DIM,
    OPENPI_POLICY_CONFIG,
    OPENPI_SOURCE_REVISION,
    QUATERNION_NORM_TOLERANCE,
    ROBOCASA_OPENPI_ADAPTER_IDENTITY,
    STATE_REVISION,
    RoboCasaOpenPICompatibilityError,
    RoboCasaOpenPIEvidenceError,
    RoboCasaOpenPIProtocolError,
)

_OPENPI_REVISION = OPENPI_SOURCE_REVISION


def _policy_provenance() -> dict[str, Any]:
    expected = {
        "openpi_source_revision": _OPENPI_REVISION,
        "policy_config": OPENPI_POLICY_CONFIG,
        "model_type": "pi05",
        "checkpoint_identity": "robocasa365-checkpoints/pi05_pretrain_human300@75000",
        "checkpoint_sha256": "a" * 64,
        "normalization_identity": "pi05_pretrain_human300/assets/norm_stats",
        "normalization_sha256": "b" * 64,
    }
    return {
        "expected": expected,
        "server_reported": {
            "alphaapollo": {
                "schema_version": 1,
                "openpi_source_revision": expected["openpi_source_revision"],
                "policy_config": expected["policy_config"],
                "checkpoint_identity": expected["checkpoint_identity"],
                "checkpoint_identity_verified": False,
            }
        },
        "endpoint": "ws://127.0.0.1:8000",
        "client": "openpi_client.websocket_client_policy.WebsocketClientPolicy",
    }


@dataclass
class _FakePolicy:
    output: Any = field(
        default_factory=lambda: {
            "actions": np.arange(
                NATIVE_ACTION_CHUNK_SIZE * NATIVE_ACTION_DIM, dtype=np.float32
            ).reshape(NATIVE_ACTION_CHUNK_SIZE, NATIVE_ACTION_DIM)
        }
    )
    provenance: Any = field(default_factory=_policy_provenance)
    inputs: list[dict[str, Any]] = field(default_factory=list)
    error: BaseException | None = None

    def infer(self, inputs):
        self.inputs.append(dict(inputs))
        if self.error is not None:
            raise self.error
        return self.output


@pytest.fixture()
def image_tools_stub(monkeypatch: pytest.MonkeyPatch) -> list[np.ndarray]:
    """Record the exact pre-resize arrays and return a valid 224px payload."""

    received: list[np.ndarray] = []

    def resize_with_pad(image: np.ndarray, height: int, width: int) -> np.ndarray:
        assert (height, width) == (224, 224)
        received.append(image.copy())
        return np.zeros((height, width, 3), dtype=image.dtype)

    def convert_to_uint8(image: np.ndarray) -> np.ndarray:
        # Fortran order proves the adapter normalizes the final transport array.
        return np.asfortranarray(image, dtype=np.uint8)

    module = types.ModuleType("openpi_client.image_tools")
    module.resize_with_pad = resize_with_pad  # type: ignore[attr-defined]
    module.convert_to_uint8 = convert_to_uint8  # type: ignore[attr-defined]
    package = types.ModuleType("openpi_client")
    package.image_tools = module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openpi_client", package)
    monkeypatch.setitem(sys.modules, "openpi_client.image_tools", module)
    return received


def _png(array: np.ndarray, *, mode: str | None = None) -> bytes:
    stream = BytesIO()
    Image.fromarray(array, mode=mode).save(stream, format="PNG")
    return stream.getvalue()


def _raw_frames() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, x = np.indices((256, 256), dtype=np.uint16)
    fixed = np.stack((x % 256, y % 256, (x + y) % 256), axis=-1).astype(np.uint8)
    wrist = np.stack((y % 256, (2 * x) % 256, (x + 2 * y) % 256), axis=-1).astype(np.uint8)
    right = np.stack(((3 * x) % 256, y % 256, (x - y) % 256), axis=-1).astype(np.uint8)
    return fixed, wrist, right


def _stored_ref(
    store: ArtifactStore,
    content: bytes,
    *,
    type_: str = "image/png",
) -> ArtifactRef:
    return store.ref(store.put(content, type_=type_, created_by="test"))


def _views(store: ArtifactStore) -> tuple[PublicRobotRGBView, ...]:
    fixed, wrist, right = _raw_frames()
    return (
        PublicRobotRGBView(
            name="fixed_camera",
            role=RobotCameraRole.FIXED,
            artifact_ref=_stored_ref(store, _png(fixed)),
            orientation=RobotImageOrientation.RAW,
        ),
        PublicRobotRGBView(
            name="wrist_camera",
            role=RobotCameraRole.WRIST,
            artifact_ref=_stored_ref(store, _png(wrist)),
            orientation=RobotImageOrientation.RAW,
        ),
        PublicRobotRGBView(
            name="camera_view_1",
            role=RobotCameraRole.AUXILIARY,
            artifact_ref=_stored_ref(store, _png(right)),
            orientation=RobotImageOrientation.RAW,
        ),
    )


def _replace_view(view: PublicRobotRGBView, **updates: Any) -> PublicRobotRGBView:
    """Rebuild one view with changed fields (pydantic models have no replace)."""

    return PublicRobotRGBView(
        name=updates.get("name", view.name),
        role=updates.get("role", view.role),
        artifact_ref=updates.get("artifact_ref", view.artifact_ref),
        orientation=updates.get("orientation", view.orientation),
    )


def _proprioception(**overrides: Any) -> PublicRobotProprioception:
    values: dict[str, Any] = {
        "end_effector_position_in_base_m": (0.1, 0.2, 0.3),
        "end_effector_quaternion_in_base_xyzw": (0.0, 0.0, 0.6, 0.8),
        "base_position_m": (1.0, 2.0, 0.0),
        "base_quaternion_xyzw": (0.0, 0.0, 0.6, 0.8),
        "gripper_joint_positions_m": (0.04, 0.05),
    }
    values.update(overrides)
    return PublicRobotProprioception(**values)


def _observation(
    store: ArtifactStore,
    *,
    views: tuple[PublicRobotRGBView, ...] | None = None,
    proprioception: PublicRobotProprioception | None = None,
) -> PublicRobotObservation:
    if views is None:
        views = _views(store)
    if proprioception is None:
        proprioception = _proprioception()
    return PublicRobotObservation(rgb_views=views, proprioception=proprioception)


def _adapter(policy: _FakePolicy, store: ArtifactStore) -> RoboCasaOpenPIAdapter:
    return RoboCasaOpenPIAdapter(policy=policy, load_artifact=store.get)


def _infer(adapter: RoboCasaOpenPIAdapter, observation: PublicRobotObservation):
    return adapter.infer(observation=observation, prompt="prepare the meal")


def test_adapter_builds_the_pinned_request_and_validates_the_complete_chunk(
    tmp_path: Path, image_tools_stub: list[np.ndarray]
) -> None:
    store = ArtifactStore(tmp_path)
    policy = _FakePolicy()
    result = _infer(_adapter(policy, store), _observation(store))

    assert len(policy.inputs) == 1
    inputs = policy.inputs[0]
    assert set(inputs) == {
        "observation/image",
        "observation/wrist_image",
        "observation/right_image",
        "observation/state",
        "prompt",
    }
    assert inputs["prompt"] == "prepare the meal"
    for key in ("observation/image", "observation/wrist_image", "observation/right_image"):
        image = inputs[key]
        assert image.shape == (224, 224, 3)
        assert image.dtype == np.uint8
        assert image.flags["C_CONTIGUOUS"]

    expected_state = np.array(
        [0.1, 0.2, 0.3, 0.0, 0.0, 0.6, 0.8, 1.0, 2.0, 0.0, 0.0, 0.0, 0.6, 0.8, 0.04, 0.05]
    )
    assert inputs["observation/state"].shape == (16,)
    np.testing.assert_allclose(inputs["observation/state"], expected_state)

    actions = result.actions
    assert len(actions) == NATIVE_ACTION_CHUNK_SIZE
    for index, action in enumerate(actions):
        assert action.kind == "continuous"
        assert len(action.arguments["values"]) == NATIVE_ACTION_DIM
        assert action.provenance["chunk_index"] == index
        assert action.provenance["adapter"]["policy_config"] == OPENPI_POLICY_CONFIG
    evidence = result.metadata
    assert evidence["adapter"]["native_action_chunk_size"] == NATIVE_ACTION_CHUNK_SIZE
    assert evidence["input"]["state_fields"] == [
        "end_effector_position_in_base_m",
        "end_effector_quaternion_in_base_xyzw",
        "base_position_m",
        "base_quaternion_xyzw",
        "gripper_joint_positions_m",
    ]
    assert evidence["input"]["state_shape"] == [16]


def test_adapter_pins_vertical_flip_before_resize(
    tmp_path: Path, image_tools_stub: list[np.ndarray]
) -> None:
    """The pinned robosuite raw buffer is bottom-up while the reference
    client consumes the wrapper's upright image (same-scene byte comparison
    on the real runtime, 2026-09-03): the decoded artifact must be flipped
    vertically before resize_with_pad."""

    store = ArtifactStore(tmp_path)
    policy = _FakePolicy()
    _infer(_adapter(policy, store), _observation(store))

    fixed, wrist, right = _raw_frames()
    received = image_tools_stub
    assert len(received) == 3
    np.testing.assert_array_equal(received[0], fixed[::-1])
    np.testing.assert_array_equal(received[1], wrist[::-1])
    np.testing.assert_array_equal(received[2], right[::-1])


def test_adapter_rejects_a_non_unit_base_quaternion(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    policy = _FakePolicy()
    drifted = 1.0 + QUATERNION_NORM_TOLERANCE * 10
    observation = _observation(
        store,
        proprioception=_proprioception(
            base_quaternion_xyzw=(0.0, 0.0, 0.6 * drifted, 0.8 * drifted)
        ),
    )

    with pytest.raises(RoboCasaOpenPIProtocolError, match="unit quaternion"):
        _infer(_adapter(policy, store), observation)
    # Rejected before any policy call or artifact resolution.
    assert policy.inputs == []


def test_adapter_rejects_a_non_unit_base_frame_end_effector_quaternion(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    policy = _FakePolicy()

    with pytest.raises(RoboCasaOpenPIProtocolError, match="unit quaternion"):
        _infer(
            _adapter(policy, store),
            _observation(
                store,
                proprioception=_proprioception(
                    end_effector_quaternion_in_base_xyzw=(0.0, 0.0, 0.7, 0.8)
                ),
            ),
        )


def test_adapter_requires_exactly_one_auxiliary_view(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    policy = _FakePolicy()
    views = _views(store)

    with pytest.raises(RoboCasaOpenPIProtocolError, match="one auxiliary RGB view"):
        _infer(_adapter(policy, store), _observation(store, views=views[:2]))
    second_auxiliary = PublicRobotRGBView(
        name="camera_view_2",
        role=views[2].role,
        artifact_ref=views[2].artifact_ref,
        orientation=views[2].orientation,
    )
    with pytest.raises(RoboCasaOpenPIProtocolError, match="one auxiliary RGB view"):
        _infer(_adapter(policy, store), _observation(store, views=views + (second_auxiliary,)))
    assert policy.inputs == []


def test_adapter_requires_raw_orientation(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    fixed, wrist, right = _raw_frames()
    views = _views(store)
    upright = views[0]
    assert upright.orientation is not None
    flipped = PublicRobotRGBView(
        name=upright.name,
        role=upright.role,
        artifact_ref=_stored_ref(store, _png(fixed[::-1, ::-1])),
        orientation=None,
    )
    with pytest.raises(RoboCasaOpenPIProtocolError, match="orientation must be 'raw'"):
        _infer(
            _adapter(_FakePolicy(), store),
            _observation(store, views=(flipped, views[1], views[2])),
        )


def test_adapter_rejects_a_wrong_resolution_png(
    tmp_path: Path, image_tools_stub: list[np.ndarray]
) -> None:
    store = ArtifactStore(tmp_path)
    small = np.zeros((128, 128, 3), dtype=np.uint8)
    views = _views(store)
    resized_view = PublicRobotRGBView(
        name=views[0].name,
        role=views[0].role,
        artifact_ref=_stored_ref(store, _png(small)),
        orientation=RobotImageOrientation.RAW,
    )

    from alphaapollo.common.generation.vla.adapters.robocasa_openpi import (
        RoboCasaOpenPIEvidenceError,
    )

    with pytest.raises(RoboCasaOpenPIEvidenceError, match="256x256"):
        _infer(
            _adapter(_FakePolicy(), store),
            _observation(store, views=(resized_view, views[1], views[2])),
        )


@pytest.mark.parametrize(
    ("actions", "match"),
    [
        (np.zeros((49, NATIVE_ACTION_DIM)), "exactly 50"),
        (np.zeros((50, 7)), r"shape \(K, 12\)"),
        (np.full((50, NATIVE_ACTION_DIM), np.nan), "NaN or infinity"),
    ],
)
def test_adapter_validates_the_native_chunk(
    tmp_path: Path, image_tools_stub: list[np.ndarray], actions: np.ndarray, match: str
) -> None:
    store = ArtifactStore(tmp_path)
    policy = _FakePolicy(output={"actions": actions})

    with pytest.raises(RoboCasaOpenPIProtocolError, match=match):
        _infer(_adapter(policy, store), _observation(store))


def test_adapter_matches_reference_gripper_and_control_mode_conversion(
    tmp_path: Path, image_tools_stub: list[np.ndarray]
) -> None:
    store = ArtifactStore(tmp_path)
    actions = np.arange(50 * 12, dtype=np.float64).reshape(50, 12) / 1000
    # The reference gym wrapper switches at 0.5; the raw robosuite controller
    # switches at zero. Positive predictions below 0.5 must still become -1.
    predictions = [-1.0, 0.0, 0.25, np.nextafter(0.5, 0.0), 0.5, 0.75, 1.0]
    expected = [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0]
    actions[:, 6] = np.resize(predictions, 50)
    actions[:, 11] = np.resize(predictions[::-1], 50)
    original = actions.copy()
    actions.setflags(write=False)
    policy = _FakePolicy(output={"actions": actions})

    result = _infer(_adapter(policy, store), _observation(store))

    native = np.array([action.arguments["values"] for action in result.actions])
    np.testing.assert_array_equal(native[:, 6], np.resize(expected, 50))
    np.testing.assert_array_equal(native[:, 11], np.resize(expected[::-1], 50))
    continuous = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10]
    np.testing.assert_array_equal(native[:, continuous], original[:, continuous])
    np.testing.assert_array_equal(actions, original)
    assert (
        "PandaOmronKeyConverter.unmap_action"
        in (result.metadata["adapter"]["action_extraction_revision"])
    )


@pytest.mark.parametrize("column", [6, 11])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_adapter_rejects_nonfinite_discrete_predictions_before_conversion(
    tmp_path: Path, image_tools_stub: list[np.ndarray], column: int, value: float
) -> None:
    actions = np.zeros((50, 12), dtype=np.float32)
    actions[-1, column] = value
    store = ArtifactStore(tmp_path)
    policy = _FakePolicy(output={"actions": actions})

    with pytest.raises(RoboCasaOpenPIProtocolError, match="NaN or infinity"):
        _infer(_adapter(policy, store), _observation(store))


def test_adapter_rejects_a_mismatched_policy_identity(tmp_path: Path) -> None:
    provenance = _policy_provenance()
    provenance["expected"]["policy_config"] = "pi0_robocasa_pretrain_human300"
    policy = _FakePolicy(provenance=provenance)
    store = ArtifactStore(tmp_path)

    with pytest.raises(RoboCasaOpenPICompatibilityError, match="policy_config"):
        _adapter(policy, store)


def test_public_projection_publishes_the_fork_state_fields() -> None:
    """The RoboCasa Backend passes the robosuite sensors through verbatim;
    the public projection must pick every 16-D ingredient up by alias."""

    state = {
        "proprio": {
            "robot0_eef_pos": [9.0, 9.0, 9.0],
            "robot0_base_pos": [1.0, 2.0, 0.0],
            "robot0_base_quat": [0.0, 0.0, 0.6, 0.8],
            "robot0_base_to_eef_pos": [0.1, 0.2, 0.3],
            "robot0_base_to_eef_quat": [0.0, 0.0, 0.6, 0.8],
            "robot0_gripper_qpos": [0.04, 0.05],
        }
    }
    observation = RobotObservation(state=state, backend_metadata={})
    public = to_public_robot_observation(observation)

    proprio = public.proprioception
    assert proprio is not None
    assert proprio.end_effector_position_in_base_m == (0.1, 0.2, 0.3)
    assert proprio.end_effector_quaternion_in_base_xyzw == (0.0, 0.0, 0.6, 0.8)
    assert proprio.base_position_m == (1.0, 2.0, 0.0)
    assert proprio.base_quaternion_xyzw == (0.0, 0.0, 0.6, 0.8)
    assert proprio.gripper_joint_positions_m == (0.04, 0.05)


def test_adapter_maps_camera_roles_to_the_official_input_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A swapped slot assignment (left/right agent views are mirror images)
    would silently corrupt inference — pin which role lands in which input
    key with per-call markers through the transform stub.
    """

    store = ArtifactStore(tmp_path)
    policy = _FakePolicy()

    def resize_with_pad(image, height, width):
        marker = np.full((height, width, 3), len(markers), dtype=np.uint8)
        markers.append(image.copy())
        return marker

    markers: list[np.ndarray] = []
    module = types.ModuleType("openpi_client.image_tools")
    module.resize_with_pad = resize_with_pad  # type: ignore[attr-defined]
    module.convert_to_uint8 = lambda image: np.asfortranarray(image, dtype=np.uint8)  # type: ignore[attr-defined]
    package = types.ModuleType("openpi_client")
    package.image_tools = module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openpi_client", package)
    monkeypatch.setitem(sys.modules, "openpi_client.image_tools", module)

    _infer(_adapter(policy, store), _observation(store))
    inputs = policy.inputs[0]
    # The call order follows _CAMERA_ROLES = (FIXED, WRIST, AUXILIARY); the
    # slot mapping must agree with it.
    assert inputs["observation/image"][0, 0, 0] == 0
    assert inputs["observation/wrist_image"][0, 0, 0] == 1
    assert inputs["observation/right_image"][0, 0, 0] == 2


def test_identity_serializes_every_pinned_revision() -> None:
    """Every transform whose drift would corrupt inference silently carries a
    provenance string in the serialized identity — including the 16-D state
    order, which was previously pinned as a constant but never recorded.
    """

    identity = ROBOCASA_OPENPI_ADAPTER_IDENTITY.to_dict()
    assert identity["state_revision"] == STATE_REVISION
    for key in ("image_transform_revision", "action_extraction_revision", "state_revision"):
        assert identity[key].startswith("robocasa-benchmark/openpi@")
        assert OPENPI_SOURCE_REVISION in identity[key]
    assert "RoboCasa runtime (external to OpenPI):" in identity["image_transform_revision"]


# --- failure paths -----------------------------------------------------------
#
# Mirrors of the LIBERO suite's failure coverage for the branches this adapter
# duplicates: a regression copied (or miscopied) from libero_openpi must turn
# one of these red instead of passing silently.


@pytest.mark.parametrize("drop", ["fixed", "wrist"])
def test_adapter_rejects_an_absent_required_camera_role(
    tmp_path: Path, image_tools_stub: list[np.ndarray], drop: str
) -> None:
    store = ArtifactStore(tmp_path)
    fixed, wrist, right = _views(store)
    views = {"fixed": (wrist, right), "wrist": (fixed, right)}[drop]

    with pytest.raises(RoboCasaOpenPIProtocolError, match="missing"):
        _infer(_adapter(_FakePolicy(), store), _observation(store, views=views))


@pytest.mark.parametrize("views_name", ["double_fixed", "double_wrist"])
def test_adapter_rejects_duplicate_required_cameras(
    tmp_path: Path, image_tools_stub: list[np.ndarray], views_name: str
) -> None:
    store = ArtifactStore(tmp_path)
    fixed, wrist, right = _views(store)
    second_fixed = _replace_view(fixed, name="fixed_camera_2")
    second_wrist = _replace_view(wrist, name="wrist_camera_2")
    views = {
        "double_fixed": (fixed, second_fixed, right),
        "double_wrist": (fixed, wrist, second_wrist),
    }[views_name]

    with pytest.raises(RoboCasaOpenPIProtocolError, match="exactly one"):
        _infer(_adapter(_FakePolicy(), store), _observation(store, views=views))


def test_adapter_rejects_a_missing_state_field(
    tmp_path: Path, image_tools_stub: list[np.ndarray]
) -> None:
    store = ArtifactStore(tmp_path)

    with pytest.raises(RoboCasaOpenPIProtocolError, match="base_position_m is required"):
        _infer(
            _adapter(_FakePolicy(), store),
            _observation(store, proprioception=_proprioception(base_position_m=None)),
        )


def test_adapter_rejects_a_wrong_width_state_field(
    tmp_path: Path, image_tools_stub: list[np.ndarray]
) -> None:
    """The schema pins the pose widths itself; the gripper width is
    embodiment-open there, so the adapter's own (2,) gate is the only guard
    and must fail loudly on a wrong-width gripper.
    """

    store = ArtifactStore(tmp_path)

    with pytest.raises(RoboCasaOpenPIProtocolError, match="must have shape"):
        _infer(
            _adapter(_FakePolicy(), store),
            _observation(
                store, proprioception=_proprioception(gripper_joint_positions_m=(0.04, 0.05, 0.06))
            ),
        )


def test_adapter_rejects_tampered_or_mismatched_artifacts(
    tmp_path: Path, image_tools_stub: list[np.ndarray]
) -> None:
    """A ref whose id and hash disagree is refused by the store; a loader
    that returns different bytes than the ref's digest is refused here.
    """

    store = ArtifactStore(tmp_path)
    fixed, wrist, right = _views(store)

    forged = _replace_view(
        fixed, artifact_ref=fixed.artifact_ref.model_copy(update={"hash": "0" * 64})
    )
    with pytest.raises(RoboCasaOpenPIEvidenceError, match="cannot resolve"):
        _infer(_adapter(_FakePolicy(), store), _observation(store, views=(forged, wrist, right)))

    fixed_frame, _, _ = _raw_frames()
    wrong_content = _png(fixed_frame[::-1])
    with pytest.raises(RoboCasaOpenPIEvidenceError, match="hash mismatch"):
        _infer(
            RoboCasaOpenPIAdapter(policy=_FakePolicy(), load_artifact=lambda ref: wrong_content),
            _observation(store),
        )


def test_adapter_rejects_a_non_png_artifact(
    tmp_path: Path, image_tools_stub: list[np.ndarray]
) -> None:
    store = ArtifactStore(tmp_path)
    _, wrist, right = _views(store)

    with pytest.raises(RoboCasaOpenPIEvidenceError, match="not a readable PNG"):
        _infer(
            _adapter(_FakePolicy(), store),
            _observation(
                store,
                views=(
                    PublicRobotRGBView(
                        name="fixed_camera",
                        role=RobotCameraRole.FIXED,
                        artifact_ref=_stored_ref(store, b"definitely not a png"),
                        orientation=RobotImageOrientation.RAW,
                    ),
                    wrist,
                    right,
                ),
            ),
        )


def test_adapter_wraps_loader_failures_as_evidence(
    tmp_path: Path, image_tools_stub: list[np.ndarray]
) -> None:
    """A loader's ValueError is normalized evidence corruption; anything it
    returns must be the bytes the digest is computed over.
    """

    store = ArtifactStore(tmp_path)
    observation = _observation(store)

    def missing(ref: ArtifactRef) -> bytes:
        raise ValueError("artifact not found")

    with pytest.raises(RoboCasaOpenPIEvidenceError, match="cannot resolve"):
        _infer(RoboCasaOpenPIAdapter(policy=_FakePolicy(), load_artifact=missing), observation)

    with pytest.raises(RoboCasaOpenPIEvidenceError, match="must return bytes"):
        _infer(
            RoboCasaOpenPIAdapter(policy=_FakePolicy(), load_artifact=lambda ref: "not bytes"),
            _observation(store),
        )


@pytest.mark.parametrize("prompt", [None, "", "   "])
def test_adapter_rejects_an_invalid_prompt(
    tmp_path: Path, image_tools_stub: list[np.ndarray], prompt: object
) -> None:
    store = ArtifactStore(tmp_path)

    with pytest.raises(RoboCasaOpenPIProtocolError, match="prompt"):
        _adapter(_FakePolicy(), store).infer(observation=_observation(store), prompt=prompt)


@pytest.mark.parametrize(
    "output",
    [
        {"no_actions_here": 1},
        [1, 2, 3],
        {"actions": np.zeros((NATIVE_ACTION_CHUNK_SIZE, NATIVE_ACTION_DIM), dtype=np.int64)},
    ],
)
def test_adapter_rejects_malformed_policy_output(
    tmp_path: Path, image_tools_stub: list[np.ndarray], output: Any
) -> None:
    store = ArtifactStore(tmp_path)
    policy = _FakePolicy(output=output)

    with pytest.raises(RoboCasaOpenPIProtocolError):
        _infer(_adapter(policy, store), _observation(store))
