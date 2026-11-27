"""Compatibility and layout tests for the split RoboDojo Harness Inspector server."""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[5]
INSPECTOR_DIR = ROOT / "docs/domains/robotics/robodojo-inspector"
SERVER_PATH = INSPECTOR_DIR / "server.py"
INTERNAL_PKG_DIR = INSPECTOR_DIR / "_inspector"


def _load_server_module(module_name: str, monkeypatch: pytest.MonkeyPatch):
    spec = importlib.util.spec_from_file_location(module_name, SERVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def test_server_facade_reexports_split_implementations(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _load_server_module("robodojo_inspector_server_layout", monkeypatch)

    actions = importlib.import_module("_inspector.actions")
    catalog = importlib.import_module("_inspector.catalog")
    constants = importlib.import_module("_inspector.constants")
    diagnostics = importlib.import_module("_inspector.diagnostics")
    http_server = importlib.import_module("_inspector.http_server")
    kinematics = importlib.import_module("_inspector.kinematics")
    program_metrics = importlib.import_module("_inspector.program_metrics")

    # Core classes and server factory preserve canonical identity.
    assert server.TrajectoryCatalog is catalog.TrajectoryCatalog
    assert server.InspectorHTTPHandler is http_server.InspectorHTTPHandler
    assert server.ReusableThreadingHTTPServer is http_server.ReusableThreadingHTTPServer
    assert server.create_server is http_server.create_server
    assert server._PILImage is http_server._PILImage

    # Public helper functions and constants are canonical split implementations.
    for name in (
        "ENV_ROOTS_VAR",
        "HEX64_RE",
        "resolve_initial_roots",
        "make_ep_id",
        "natural_key",
        "round_nested",
        "safe_mean",
        "safe_median",
    ):
        assert getattr(server, name) is getattr(constants, name)

    for name in (
        "quat_xyzw_rotate",
        "quat_xyzw_to_mat",
        "mat_T_vec",
        "dist3",
        "dist2",
        "compute_site_pos",
    ):
        assert getattr(server, name) is getattr(kinematics, name)

    for name in ("extract_program_code", "summarize_tool_call"):
        assert getattr(server, name) is getattr(actions, name)

    # Legacy TrajectoryCatalog static helpers stay bound to canonical split functions.
    assert server.TrajectoryCatalog._extract_rigid_positions is kinematics.extract_rigid_positions
    assert server.TrajectoryCatalog._extract_skeleton is kinematics.extract_skeleton
    assert server.TrajectoryCatalog._build_step_entry is kinematics.build_step_entry
    assert server.TrajectoryCatalog._locate_receipt_valid is actions.locate_receipt_valid
    assert server.TrajectoryCatalog._is_action_warn is actions.is_action_warn
    assert server.TrajectoryCatalog._build_locate_overlay is actions.build_locate_overlay
    assert (
        server.TrajectoryCatalog._compute_program_metrics is program_metrics.compute_program_metrics
    )
    assert server.TrajectoryCatalog._compute_skill_stats is diagnostics.compute_skill_stats
    assert server.TrajectoryCatalog._compute_diagnostics is diagnostics.compute_diagnostics

    # All declared __all__ symbols exist on the facade.
    assert set(server.__all__).issubset(set(dir(server)))


def test_spec_from_file_location_reuses_canonical_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    mod_a = _load_server_module("robodojo_inspector_server_a", monkeypatch)
    mod_b = _load_server_module("robodojo_inspector_server_b", monkeypatch)
    assert mod_a.TrajectoryCatalog is mod_b.TrajectoryCatalog
    assert mod_a.InspectorHTTPHandler is mod_b.InspectorHTTPHandler
    assert mod_a.create_server is mod_b.create_server


@pytest.mark.parametrize("extra_flags", [[], ["-I"]])
def test_server_cli_help_runs_directly_and_in_isolated_mode(extra_flags: list[str]) -> None:
    result = subprocess.run(
        [sys.executable, *extra_flags, str(SERVER_PATH), "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert "--roots" in result.stdout
    assert "ROBODOJO_INSPECTOR_ROOTS" in result.stdout


def test_inspector_module_line_budgets() -> None:
    server_lines = len(SERVER_PATH.read_text(encoding="utf-8").splitlines())
    assert server_lines < 250, f"server.py facade should stay < 250 LOC (got {server_lines})"

    internal_modules = sorted(INTERNAL_PKG_DIR.glob("*.py"))
    assert internal_modules, "expected internal modules under _inspector/"
    for mod_path in internal_modules:
        loc = len(mod_path.read_text(encoding="utf-8").splitlines())
        assert loc < 550, f"{mod_path.name} exceeded 550 LOC budget (got {loc})"
