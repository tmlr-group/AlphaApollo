"""Pixel-center geometry and depth-only renderer ownership contracts."""

import sys
from types import SimpleNamespace

import pytest

from alphaapollo.domains.robotics.runtime.backends.libero import observation


def test_pixel_center_calibration_does_not_mutate_native_metadata():
    camera = {
        "intrinsics": [[100.0, 0.0, 2.5], [0.0, 100.0, 2.5], [0.0, 0.0, 1.0]],
        "extrinsics": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    }
    corrected = observation._pixel_center_camera(camera)
    from alphacore.environments.robotics.geometry import ground_metric_depth

    point = ground_metric_depth(
        camera="fixed_camera",
        pixel_x=0,
        pixel_y=4,
        calibration_pixel_x=0,
        calibration_pixel_y=0,
        image_width=5,
        image_height=5,
        depth_m=2.0,
        intrinsics=corrected["intrinsics"],
        camera_to_world=corrected["extrinsics"],
        steps_used=0,
        observation_timestamp="now",
    )
    # A center at image-edge coordinate (0.5, 0.5) on the z=2 plane.
    assert point.world_xyz == pytest.approx((-0.04, -0.04, 2.0))
    assert camera["intrinsics"][0][2] == camera["intrinsics"][1][2] == 2.5
    assert corrected["extrinsics"] == camera["extrinsics"]


def _renderer_fixture(monkeypatch, *, initialization_error=False):
    events = []
    original = SimpleNamespace(offSamples=4)
    quality = SimpleNamespace(offsamples=4)
    renderer = SimpleNamespace(
        con=original, gl_ctx=SimpleNamespace(make_current=lambda: events.append("current"))
    )
    sim = SimpleNamespace(
        _render_context_offscreen=renderer,
        model=SimpleNamespace(vis=SimpleNamespace(quality=quality), _model=object()),
    )
    created = []

    def create(model, font):
        assert model is sim.model._model and quality.offsamples == 0 and font == 150
        if initialization_error:
            raise RuntimeError("context creation failed")
        context = SimpleNamespace(offSamples=0, free=lambda: events.append("free"))
        created.append(context)
        return context

    module = SimpleNamespace(
        MjrContext=create,
        mjtFontScale=SimpleNamespace(mjFONTSCALE_150=150),
        mjtFramebuffer=SimpleNamespace(mjFB_OFFSCREEN=1),
        mjr_setBuffer=lambda buffer, context: events.append((buffer, context)),
    )
    monkeypatch.setitem(sys.modules, "mujoco", module)
    return sim, original, quality, created, events


@pytest.mark.parametrize("render_error", [False, True])
def test_depth_context_restores_native_rgb_context_and_frees_only_its_own(
    monkeypatch, render_error
):
    sim, original, quality, created, events = _renderer_fixture(monkeypatch)

    def render():
        with observation._single_sample_depth_context(sim):
            assert quality.offsamples == 0
            assert sim._render_context_offscreen.con is created[0]
            assert created[0].offSamples == 0
            if render_error:
                raise RuntimeError("depth render failed")

    if render_error:
        with pytest.raises(RuntimeError, match="depth render failed"):
            render()
    else:
        render()
    assert sim._render_context_offscreen.con is original
    assert quality.offsamples == original.offSamples == 4
    assert events == ["current", (1, created[0]), (1, original), "free"]


def test_context_creation_failure_restores_model_settings_and_rgb_buffer(monkeypatch):
    sim, original, quality, created, events = _renderer_fixture(
        monkeypatch, initialization_error=True
    )
    with pytest.raises(RuntimeError, match="context creation failed"):
        with observation._single_sample_depth_context(sim):
            pytest.fail("a failed context cannot be used")
    assert not created
    assert sim._render_context_offscreen.con is original
    assert quality.offsamples == 4
    assert events == ["current", (1, original)]


def test_existing_single_sample_context_is_reused_without_allocating(monkeypatch):
    sim, original, quality, created, events = _renderer_fixture(monkeypatch)
    original.offSamples = 0
    with observation._single_sample_depth_context(sim):
        assert sim._render_context_offscreen.con is original
    assert not events and not created and quality.offsamples == 4


def test_resize_allocation_failure_restores_rgb_without_double_free(monkeypatch):
    sim, original, quality, created, events = _renderer_fixture(monkeypatch)
    allocation_error = RuntimeError("resized context allocation failed")

    with pytest.raises(RuntimeError) as caught:
        with observation._single_sample_depth_context(sim):
            # Match robosuite's order: release, delete, then allocate. The
            # replacement constructor fails before con can be assigned again.
            created[0].free()
            del sim._render_context_offscreen.con
            raise allocation_error

    assert caught.value is allocation_error
    assert sim._render_context_offscreen.con is original
    assert quality.offsamples == original.offSamples == 4
    assert events == ["current", (1, created[0]), "free", (1, original)]


@pytest.mark.parametrize("render_error", [False, True])
def test_resized_depth_context_stays_single_sample_and_is_freed(monkeypatch, render_error):
    sim, original, quality, created, events = _renderer_fixture(monkeypatch)
    resized = SimpleNamespace(offSamples=0, free=lambda: events.append("free-resized"))

    def render():
        with observation._single_sample_depth_context(sim):
            assert quality.offsamples == 0
            # robosuite update_offscreen_size frees/replaces its active context.
            created[0].free()
            sim._render_context_offscreen.con = resized
            if render_error:
                raise RuntimeError("resized render failed")

    if render_error:
        with pytest.raises(RuntimeError, match="resized render failed"):
            render()
    else:
        render()
    assert sim._render_context_offscreen.con is original
    assert quality.offsamples == original.offSamples == 4
    assert events == ["current", (1, created[0]), "free", (1, original), "free-resized"]
