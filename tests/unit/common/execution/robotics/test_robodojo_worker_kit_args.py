"""Host-only Kit arguments of the RoboDojo worker (--kit-args)."""

import sys
import types

import pytest

from alphaapollo.domains.robotics.runtime.backends.robodojo import worker


def test_only_settings_and_extension_enables_are_accepted():
    assert worker._kit_arguments("") == ""
    assert worker._kit_arguments("  --/app/extensions/fsWatcherEnabled=0 ") == (
        "--/app/extensions/fsWatcherEnabled=0"
    )
    assert worker._kit_arguments("--/a/b=1 --enable omni.x.y") == "--/a/b=1 --enable omni.x.y"
    assert worker._kit_arguments(["--/a/b=1", "--enable omni.x.y"]) == "--/a/b=1 --enable omni.x.y"
    for bad in ("--exec evil.py", "; rm -rf /", "--/a/b=$(id)", "--portable"):
        with pytest.raises(ValueError):
            worker._kit_arguments(bad)


def test_the_arguments_are_appended_to_the_benchmarks_own(monkeypatch):
    seen = {}

    class AppLauncher:
        def __init__(self, headless=False, enable_cameras=False, kit_args=""):
            seen["kit_args"] = kit_args

    module = types.ModuleType("isaaclab.app")
    module.AppLauncher = AppLauncher
    monkeypatch.setitem(sys.modules, "isaaclab", types.ModuleType("isaaclab"))
    monkeypatch.setitem(sys.modules, "isaaclab.app", module)
    worker._extend_kit_args("")
    AppLauncher(kit_args="--enable a.b")
    assert seen["kit_args"] == "--enable a.b"
    worker._extend_kit_args("--/app/extensions/fsWatcherEnabled=0")
    worker._extend_kit_args("--/app/extensions/fsWatcherEnabled=0")  # idempotent
    AppLauncher(headless=True, kit_args="--enable a.b")
    assert seen["kit_args"] == "--enable a.b --/app/extensions/fsWatcherEnabled=0"
    # Updating or clearing --kit-args replaces the wrapper instead of stacking.
    worker._extend_kit_args(["--/app/extensions/fsWatcherEnabled=0", "--enable omni.x.y"])
    AppLauncher(headless=True, kit_args="--enable a.b")
    assert seen["kit_args"] == "--enable a.b --/app/extensions/fsWatcherEnabled=0 --enable omni.x.y"
    worker._extend_kit_args("")
    AppLauncher(headless=True, kit_args="--enable a.b")
    assert seen["kit_args"] == "--enable a.b"


def test_native_zero_delay_kit_args_loads_and_merges_without_duplicates(monkeypatch):
    monkeypatch.delitem(sys.modules, "env.camera_manager.capture.render_sync", raising=False)
    # Without RoboDojo's render_sync module importable, helper returns empty string.
    assert worker._native_zero_delay_kit_args() == ""

    sync_mod = types.ModuleType("env.camera_manager.capture.render_sync")
    sync_mod.zero_delay_kit_args = lambda: (
        "--/app/updateOrder/checkForHydraRenderComplete=1000 "
        "--/app/renderer/waitIdle=true "
        "--/app/hydraEngine/waitIdle=true"
    )
    monkeypatch.setitem(sys.modules, "env", types.ModuleType("env"))
    monkeypatch.setitem(sys.modules, "env.camera_manager", types.ModuleType("env.camera_manager"))
    monkeypatch.setitem(
        sys.modules, "env.camera_manager.capture", types.ModuleType("env.camera_manager.capture")
    )
    monkeypatch.setitem(sys.modules, "env.camera_manager.capture.render_sync", sync_mod)

    native = worker._native_zero_delay_kit_args()
    assert "--/app/updateOrder/checkForHydraRenderComplete=1000" in native
    merged = worker._merge_kit_args(
        native,
        ["--/app/hangDetector/enabled=false", "--/app/renderer/waitIdle=true"],
    )
    assert merged == (
        "--/app/updateOrder/checkForHydraRenderComplete=1000 "
        "--/app/renderer/waitIdle=true "
        "--/app/hydraEngine/waitIdle=true "
        "--/app/hangDetector/enabled=false"
    )
