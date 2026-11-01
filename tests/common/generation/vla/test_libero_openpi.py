"""CPU contract tests for the shared LIBERO OpenPI adapter (#304)."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field, replace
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
)
from alphaapollo.common.execution.workspace import ArtifactStore
from alphaapollo.common.generation.vla import (
    LIBERO_OPENPI_ADAPTER_IDENTITY,
    LiberoOpenPIAdapter,
    LiberoOpenPICompatibilityError,
    LiberoOpenPIEvidenceError,
    LiberoOpenPIProtocolError,
)
from alphaapollo.common.generation.vla.adapters.libero_openpi import (
    QUATERNION_NORM_TOLERANCE,
)
from alphaapollo.reasoning.robotics import DriverDecision

_OPENPI_REVISION = "15a9616a00943ada6c20a0f158e3adb39df2ccac"


def _policy_provenance() -> dict[str, Any]:
    expected = {
        "openpi_source_revision": _OPENPI_REVISION,
        "policy_config": "pi05_libero",
        "model_type": "pi05",
        "checkpoint_identity": "openpi-assets/pi05_libero@immutable",
        "checkpoint_sha256": "a" * 64,
        "normalization_identity": "openpi-assets/pi05_libero/norm_stats",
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
        default_factory=lambda: {"actions": np.arange(70, dtype=np.float32).reshape(10, 7)}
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


def _raw_frames() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.indices((256, 256), dtype=np.uint16)
    fixed = np.stack((x % 256, y % 256, (x + y) % 256), axis=-1).astype(np.uint8)
    wrist = np.stack((y % 256, (2 * x) % 256, (x + 2 * y) % 256), axis=-1).astype(np.uint8)
    return fixed, wrist


def _stored_ref(
    store: ArtifactStore,
    content: bytes,
    *,
    type_: str = "image/png",
) -> ArtifactRef:
    return store.ref(store.put(content, type_=type_, created_by="test"))


def _proprioception(**overrides: Any) -> PublicRobotProprioception:
    values: dict[str, Any] = {
        "end_effector_position_m": (0.1, 0.2, 0.3),
        "end_effector_quaternion_xyzw": (0.0, 0.0, 0.0, 1.0),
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
        fixed, wrist = _raw_frames()
        views = (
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
        )
    if proprioception is None:
        proprioception = _proprioception()
    return PublicRobotObservation(rgb_views=views, proprioception=proprioception)


def _with_fixed_ref(observation, ref):
    return replace(
        observation,
        rgb_views=(replace(observation.rgb_views[0], artifact_ref=ref), observation.rgb_views[1]),
    )


def _infer(
    adapter: LiberoOpenPIAdapter,
    observation: PublicRobotObservation,
    *,
    instruction: str = "task",
):
    return adapter.infer(observation=observation, prompt=instruction)


def _plain(value: Any) -> Any:
    if isinstance(value, dict) or hasattr(value, "items"):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def test_adapter_builds_the_pinned_request_and_validates_the_complete_chunk(
    tmp_path: Path,
    image_tools_stub: list[np.ndarray],
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    observation = _observation(store)
    policy = _FakePolicy()
    prompt = "  put the bowl on the plate  "
    adapter = LiberoOpenPIAdapter(policy=policy, load_artifact=store.get)

    result = _infer(adapter, observation, instruction=prompt)

    assert len(policy.inputs) == 1
    policy_request = policy.inputs[0]
    assert set(policy_request) == {
        "observation/image",
        "observation/wrist_image",
        "observation/state",
        "prompt",
    }
    fixed, wrist = _raw_frames()
    np.testing.assert_array_equal(image_tools_stub[0], fixed[::-1, ::-1])
    np.testing.assert_array_equal(image_tools_stub[1], wrist[::-1, ::-1])
    for key in ("observation/image", "observation/wrist_image"):
        assert policy_request[key].shape == (224, 224, 3)
        assert policy_request[key].dtype == np.uint8
        assert policy_request[key].flags.c_contiguous
    np.testing.assert_allclose(
        policy_request["observation/state"],
        [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.04, 0.05],
    )
    assert policy_request["observation/state"].flags.c_contiguous
    assert policy_request["prompt"] == prompt

    assert result.provider == "openpi"
    assert result.model == "pi05"
    assert len(result.actions) == 10
    assert result.actions[0].arguments["values"] == tuple(float(value) for value in range(7))
    assert result.actions[0].provenance["chunk_index"] == 0
    assert result.actions[-1].provenance["chunk_index"] == 9
    decision = DriverDecision(actions=result.actions)
    action_inference = _plain(decision.actions[0].provenance["inference"])
    assert action_inference["policy"]["expected"]["checkpoint_sha256"] == "a" * 64
    assert action_inference["adapter"] == LIBERO_OPENPI_ADAPTER_IDENTITY.to_dict()
    metadata = _plain(result.metadata)
    assert action_inference == metadata
    assert metadata["policy"] == _policy_provenance()
    assert metadata["input"]["prompt"] == prompt
    assert metadata["input"]["source_image_orientations"] == {
        "fixed_camera": "raw",
        "wrist_camera": "raw",
    }
    assert metadata["input"]["required_source_image_orientation"] == "libero_simulator_raw"
    assert metadata["input"]["policy_image_orientation"] == "rotate_180_from_raw"
    assert metadata["input"]["state_fields"] == [
        "end_effector_position_m[0]",
        "end_effector_position_m[1]",
        "end_effector_position_m[2]",
        "end_effector_axis_angle_rad[0]",
        "end_effector_axis_angle_rad[1]",
        "end_effector_axis_angle_rad[2]",
        "gripper_joint_positions_m[0]",
        "gripper_joint_positions_m[1]",
    ]
    assert metadata["output"] == {
        "actions_shape": [10, 7],
        "actions_count": 10,
        "actions_dtype": "float32",
        "native_action_chunk_size": 10,
    }


def test_adapter_projects_xyzw_quaternion_with_the_pinned_axis_angle_formula(
    tmp_path: Path,
    image_tools_stub: list[np.ndarray],
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    half_angle = np.pi / 4
    observation = _observation(
        store,
        proprioception=_proprioception(
            end_effector_quaternion_xyzw=(0.0, 0.0, np.sin(half_angle), np.cos(half_angle))
        ),
    )
    policy = _FakePolicy()

    _infer(LiberoOpenPIAdapter(policy=policy, load_artifact=store.get), observation)

    np.testing.assert_allclose(
        policy.inputs[0]["observation/state"],
        [0.1, 0.2, 0.3, 0.0, 0.0, np.pi / 2, 0.04, 0.05],
    )


@pytest.mark.parametrize(
    "quaternion",
    [
        (0.0, 0.0, 0.7653669, 1.8477590),
        (0.0, 0.0, 0.1913417, 0.4619398),
        (0.0, 0.0, 0.0003827, 0.0009239),
        (0.0, 0.0, 0.0, 0.0),
    ],
    ids=["norm-2", "norm-half", "norm-tiny", "all-zero"],
)
def test_adapter_rejects_a_non_unit_quaternion_before_loading_artifacts(
    tmp_path: Path,
    image_tools_stub: list[np.ndarray],
    quaternion: tuple[float, float, float, float],
) -> None:
    """Every one of these silently produced a wrong orientation before the norm check.

    The pinned conversion divides by ``sqrt(1 - w*w)``, which is the rotation
    angle only on the unit sphere. Off it the result is wrong but still finite
    and still eight values, so the shape and finiteness checks passed it
    through to the policy. The first three are one 45-degree rotation about z
    at norm 2, 0.5 and 0.001; the fourth is the all-zero vector.
    """

    store = ArtifactStore(tmp_path / "artifacts")
    observation = _observation(
        store,
        proprioception=_proprioception(end_effector_quaternion_xyzw=quaternion),
    )
    loaded: list[ArtifactRef] = []

    with pytest.raises(LiberoOpenPIProtocolError, match="must be a unit quaternion"):
        _infer(
            LiberoOpenPIAdapter(
                policy=_FakePolicy(),
                load_artifact=lambda ref: loaded.append(ref) or store.get(ref),
            ),
            observation,
        )

    assert loaded == []


@pytest.mark.parametrize(
    ("offset", "accepted"),
    [(0.0, True), (QUATERNION_NORM_TOLERANCE, True), (QUATERNION_NORM_TOLERANCE * 10.0, False)],
    ids=["exact", "at-tolerance", "past-tolerance"],
)
def test_adapter_quaternion_norm_check_holds_at_the_tolerance_boundary(
    tmp_path: Path,
    image_tools_stub: list[np.ndarray],
    offset: float,
    accepted: bool,
) -> None:

    store = ArtifactStore(tmp_path / "artifacts")
    half_angle = np.pi / 4
    scaled = np.array([0.0, 0.0, np.sin(half_angle), np.cos(half_angle)]) * (1.0 + offset)
    observation = _observation(
        store,
        proprioception=_proprioception(end_effector_quaternion_xyzw=tuple(scaled)),
    )
    policy = _FakePolicy()
    adapter = LiberoOpenPIAdapter(policy=policy, load_artifact=store.get)

    if not accepted:
        with pytest.raises(LiberoOpenPIProtocolError, match="must be a unit quaternion"):
            _infer(adapter, observation)
        return

    _infer(adapter, observation)
    np.testing.assert_allclose(
        policy.inputs[0]["observation/state"],
        [0.1, 0.2, 0.3, 0.0, 0.0, np.pi / 2, 0.04, 0.05],
        atol=1e-5,
    )


@pytest.mark.parametrize(
    "quaternion",
    [(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, -1.0)],
    ids=["identity", "negated-identity"],
)
def test_adapter_keeps_unit_quaternions_whose_axis_angle_is_legitimately_zero(
    tmp_path: Path,
    image_tools_stub: list[np.ndarray],
    quaternion: tuple[float, float, float, float],
) -> None:

    store = ArtifactStore(tmp_path / "artifacts")
    observation = _observation(
        store,
        proprioception=_proprioception(end_effector_quaternion_xyzw=quaternion),
    )
    policy = _FakePolicy()

    _infer(LiberoOpenPIAdapter(policy=policy, load_artifact=store.get), observation)

    np.testing.assert_allclose(
        policy.inputs[0]["observation/state"],
        [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.04, 0.05],
    )


@pytest.mark.parametrize("prompt", [None, "", "   "])
def test_adapter_rejects_an_invalid_prompt_before_loading_artifacts(
    tmp_path: Path,
    prompt: Any,
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    policy = _FakePolicy()
    loaded: list[ArtifactRef] = []
    adapter = LiberoOpenPIAdapter(
        policy=policy,
        load_artifact=lambda ref: loaded.append(ref) or store.get(ref),
    )

    with pytest.raises(LiberoOpenPIProtocolError, match="prompt"):
        adapter.infer(observation=_observation(store), prompt=prompt)

    assert loaded == []
    assert policy.inputs == []


@pytest.mark.parametrize(
    "orientation",
    [None, RobotImageOrientation.UPRIGHT, RobotImageOrientation.ROTATE_180],
    ids=["missing", "upright", "already-rotated"],
)
def test_adapter_requires_explicit_raw_source_orientation_before_loading(
    tmp_path: Path,
    orientation: RobotImageOrientation | None,
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    base = _observation(store)
    views = tuple(replace(view, orientation=orientation) for view in base.rgb_views)
    policy = _FakePolicy()
    loaded: list[ArtifactRef] = []

    with pytest.raises(LiberoOpenPIProtocolError, match="orientation must be 'raw'"):
        _infer(
            LiberoOpenPIAdapter(
                policy=policy,
                load_artifact=lambda ref: loaded.append(ref) or store.get(ref),
            ),
            PublicRobotObservation(rgb_views=views, proprioception=base.proprioception),
        )

    assert loaded == []
    assert policy.inputs == []


@pytest.mark.parametrize(
    "roles",
    [
        (RobotCameraRole.WRIST,),
        (RobotCameraRole.FIXED,),
        (RobotCameraRole.FIXED, RobotCameraRole.FIXED, RobotCameraRole.WRIST),
        (RobotCameraRole.FIXED, RobotCameraRole.WRIST, RobotCameraRole.WRIST),
    ],
    ids=["missing-fixed", "missing-wrist", "duplicate-fixed", "duplicate-wrist"],
)
def test_adapter_rejects_missing_or_ambiguous_camera_roles_before_loading(
    tmp_path: Path,
    image_tools_stub: list[np.ndarray],
    roles: tuple[RobotCameraRole, ...],
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    fixed, _ = _raw_frames()
    ref = _stored_ref(store, _png(fixed))
    views = tuple(
        PublicRobotRGBView(
            name=f"camera_{index}",
            role=role,
            artifact_ref=ref,
            orientation=RobotImageOrientation.RAW,
        )
        for index, role in enumerate(roles)
    )
    policy = _FakePolicy()
    loaded: list[ArtifactRef] = []

    with pytest.raises(LiberoOpenPIProtocolError, match="exactly one"):
        _infer(
            LiberoOpenPIAdapter(
                policy=policy,
                load_artifact=lambda candidate: loaded.append(candidate) or store.get(candidate),
            ),
            _observation(store, views=views),
        )

    assert loaded == []
    assert policy.inputs == []
    assert image_tools_stub == []


def test_adapter_allows_fixed_and_wrist_to_share_one_artifact(tmp_path, image_tools_stub):
    store = ArtifactStore(tmp_path / "artifacts")
    base = _observation(store)
    ref = base.rgb_views[1].artifact_ref
    policy = _FakePolicy()
    loaded = []
    adapter = LiberoOpenPIAdapter(
        policy=policy,
        load_artifact=lambda ref: loaded.append(ref.id) or store.get(ref),
    )
    _infer(adapter, _with_fixed_ref(base, ref))
    assert loaded == [ref.id, ref.id]
    assert len(policy.inputs) == 1
    np.testing.assert_array_equal(image_tools_stub[0], image_tools_stub[1])


def test_adapter_rejects_non_png_ref_before_loading(tmp_path, image_tools_stub):
    store = ArtifactStore(tmp_path / "artifacts")
    base = _observation(store)
    observation = _with_fixed_ref(
        base, base.rgb_views[0].artifact_ref.model_copy(update={"type": "image/jpeg"})
    )
    policy = _FakePolicy()

    def forbidden_load(_ref):
        pytest.fail("invalid media type must be rejected before loading")

    with pytest.raises(LiberoOpenPIProtocolError, match="image/png"):
        _infer(LiberoOpenPIAdapter(policy=policy, load_artifact=forbidden_load), observation)
    assert policy.inputs == image_tools_stub == []


@pytest.mark.parametrize("missing", [True, False], ids=["missing", "tampered"])
def test_adapter_rejects_missing_or_tampered_artifacts(tmp_path, image_tools_stub, missing):
    store = ArtifactStore(tmp_path / "artifacts")
    observation = _observation(store)
    path = store.root / observation.rgb_views[0].artifact_ref.location
    if missing:
        path.unlink()
    else:
        path.write_bytes(b"tampered")
    policy = _FakePolicy()
    message = "content is missing" if missing else "content hash mismatch"
    with pytest.raises(LiberoOpenPIEvidenceError, match=message):
        _infer(LiberoOpenPIAdapter(policy=policy, load_artifact=store.get), observation)
    assert policy.inputs == image_tools_stub == []


def test_adapter_does_not_reclassify_artifact_loader_system_failure(
    tmp_path: Path,
    image_tools_stub: list[np.ndarray],
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    policy = _FakePolicy()

    def unavailable_loader(_ref: ArtifactRef) -> bytes:
        raise PermissionError("artifact storage is unavailable")

    with pytest.raises(PermissionError, match="artifact storage is unavailable"):
        _infer(
            LiberoOpenPIAdapter(policy=policy, load_artifact=unavailable_loader),
            _observation(store),
        )

    assert policy.inputs == []
    assert image_tools_stub == []


def test_adapter_rejects_loader_content_that_does_not_match_the_artifact_ref(
    tmp_path,
    image_tools_stub,
):
    store = ArtifactStore(tmp_path / "artifacts")
    base = _observation(store)
    policy = _FakePolicy()
    # Valid PNG bytes from another view must fail even when the loader skips verification.
    wrong_content = store.get(base.rgb_views[1].artifact_ref)
    with pytest.raises(LiberoOpenPIEvidenceError, match="content hash mismatch"):
        _infer(LiberoOpenPIAdapter(policy=policy, load_artifact=lambda _: wrong_content), base)
    assert policy.inputs == image_tools_stub == []


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"not a png", "not a readable PNG"),
        (_png(np.zeros((256, 256), dtype=np.uint8), mode="L"), "RGB PNG"),
        (_png(np.zeros((256, 256, 4), dtype=np.uint8), mode="RGBA"), "RGB PNG"),
        (_png(np.zeros((128, 256, 3), dtype=np.uint8)), "256x256x3"),
    ],
    ids=["corrupt", "grayscale", "rgba", "wrong-shape"],
)
def test_adapter_rejects_invalid_png_payload_before_inference(
    tmp_path: Path,
    image_tools_stub: list[np.ndarray],
    content: bytes,
    message: str,
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    observation = _observation(store)
    invalid_ref = _stored_ref(store, content)
    observation = _with_fixed_ref(observation, invalid_ref)
    policy = _FakePolicy()

    with pytest.raises(LiberoOpenPIEvidenceError, match=message):
        _infer(LiberoOpenPIAdapter(policy=policy, load_artifact=store.get), observation)

    assert policy.inputs == []


@pytest.mark.parametrize(
    "proprioception",
    [
        None,
        _proprioception(end_effector_position_m=None),
        _proprioception(end_effector_quaternion_xyzw=None),
        _proprioception(gripper_joint_positions_m=None),
        _proprioception(gripper_joint_positions_m=(0.04,)),
    ],
    ids=["none", "missing-position", "missing-quaternion", "missing-gripper", "gripper-shape"],
)
def test_adapter_requires_the_complete_eight_dimensional_public_state(
    tmp_path: Path,
    image_tools_stub: list[np.ndarray],
    proprioception: PublicRobotProprioception | None,
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    base = _observation(store)
    observation = PublicRobotObservation(
        rgb_views=base.rgb_views,
        proprioception=proprioception,
    )
    policy = _FakePolicy()
    loaded: list[ArtifactRef] = []

    with pytest.raises(
        LiberoOpenPIProtocolError,
        match="requires proprioception|required|shape",
    ):
        _infer(
            LiberoOpenPIAdapter(
                policy=policy,
                load_artifact=lambda ref: loaded.append(ref) or store.get(ref),
            ),
            observation,
        )

    assert loaded == []
    assert policy.inputs == []
    assert image_tools_stub == []


@pytest.mark.parametrize(
    "output,message",
    [
        (None, "must be a mapping"),
        ({}, "no 'actions'"),
        ({"actions": np.zeros(7)}, "shape"),
        ({"actions": np.zeros((10, 8))}, "shape"),
        ({"actions": [[0.0] * 7, [0.0] * 6]}, "converted to an array"),
        ({"actions": np.zeros((9, 7))}, "exactly 10"),
        ({"actions": np.zeros((11, 7))}, "exactly 10"),
        ({"actions": np.zeros((10, 7), dtype=np.int64)}, "floating dtype"),
        ({"actions": np.full((10, 7), np.nan)}, "NaN or infinity"),
        ({"actions": np.full((10, 7), np.inf)}, "NaN or infinity"),
    ],
    ids=[
        "non-mapping",
        "missing-actions",
        "rank",
        "dimension",
        "ragged",
        "short",
        "long",
        "integer",
        "nan",
        "infinity",
    ],
)
def test_adapter_rejects_malformed_output_without_retry(
    tmp_path, image_tools_stub, output, message
):
    store = ArtifactStore(tmp_path / "artifacts")
    policy = _FakePolicy(output=output)
    with pytest.raises(LiberoOpenPIProtocolError, match=message):
        _infer(LiberoOpenPIAdapter(policy=policy, load_artifact=store.get), _observation(store))
    assert len(policy.inputs) == 1


def test_adapter_propagates_policy_failure_without_retry(
    tmp_path: Path,
    image_tools_stub: list[np.ndarray],
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    policy = _FakePolicy(error=TimeoutError("inference timed out"))

    with pytest.raises(TimeoutError, match="inference timed out"):
        _infer(
            LiberoOpenPIAdapter(policy=policy, load_artifact=store.get),
            _observation(store),
        )

    assert len(policy.inputs) == 1


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("expected", "openpi_source_revision", "0" * 40),
        ("expected", "policy_config", "pi0_libero"),
        ("expected", "model_type", "pi0"),
        ("server_reported", "openpi_source_revision", "0" * 40),
        ("server_reported", "policy_config", "pi0_libero"),
        ("server_reported", "model_type", "pi0"),
    ],
)
def test_adapter_refuses_incompatible_policy_identity_before_artifact_loading(
    tmp_path: Path,
    section: str,
    key: str,
    value: str,
) -> None:
    provenance = _policy_provenance()
    identity = (
        provenance["expected"]
        if section == "expected"
        else provenance["server_reported"]["alphaapollo"]
    )
    identity[key] = value
    policy = _FakePolicy(provenance=provenance)
    loaded: list[ArtifactRef] = []

    with pytest.raises(LiberoOpenPICompatibilityError, match=key):
        LiberoOpenPIAdapter(
            policy=policy,
            load_artifact=lambda ref: loaded.append(ref) or b"",
        )

    assert loaded == []
    assert policy.inputs == []


@pytest.mark.parametrize("domain", ["libero", "robocasa"])
def test_supported_adapter_exports_have_one_identity(domain):
    from importlib import import_module

    import alphaapollo.common.generation.vla as vla
    import alphaapollo.common.generation.vla.adapters as adapters

    assert {"OpenPIClientPolicy", "PublicVLAAdapter", "VLAPolicy", "VLAResult"} <= set(vla.__all__)
    implementation = import_module(f"alphaapollo.common.generation.vla.adapters.{domain}_openpi")
    prefix = "Libero" if domain == "libero" else "RoboCasa"
    names = [f"{domain.upper()}_OPENPI_ADAPTER_IDENTITY"] + [
        f"{prefix}OpenPI{suffix}"
        for suffix in (
            "Adapter",
            "AdapterError",
            "AdapterIdentity",
            "CompatibilityError",
            "EvidenceError",
            "ProtocolError",
        )
    ]
    for name in names:
        assert getattr(vla, name) is getattr(adapters, name) is getattr(implementation, name)
        assert name in adapters.__all__ and name in vla.__all__


def test_vla_result_compatibility_exports_have_one_identity() -> None:
    from alphaapollo.common.execution.tools.robotics import VLAResult as RoboticsResult
    from alphaapollo.common.execution.tools.robotics.vla import VLAResult as ToolModuleResult
    from alphaapollo.common.generation.vla import VLAResult
    from alphaapollo.common.generation.vla.result import VLAResult as ResultImplementation

    assert VLAResult is ResultImplementation
    assert RoboticsResult is ResultImplementation
    assert ToolModuleResult is ResultImplementation


def test_call_site_contract_matches_the_pinned_real_image_tools() -> None:
    image_tools = pytest.importorskip("openpi_client.image_tools")
    image = np.zeros((256, 256, 3), dtype=np.uint8)

    resized = image_tools.resize_with_pad(image, 224, 224)
    converted = image_tools.convert_to_uint8(resized)

    assert converted.shape == (224, 224, 3)
    assert converted.dtype == np.uint8
