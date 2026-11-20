"""The rd-sim harness host env recipe and its fail-fast import preflight."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

BACKEND = (
    Path(__file__).resolve().parents[5] / "alphaapollo/domains/robotics/runtime/backends/robodojo"
)
LAUNCH = ["python3", str(BACKEND / "rdsim_launch.py"), "-m", "worker"]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hostenv = _load("rdsim_hostenv_under_test", BACKEND / "rdsim_hostenv.py")


def test_source_root_contains_the_package():
    assert (Path(hostenv.SOURCE_ROOT) / "alphaapollo/domains/robotics").is_dir()


def test_missing_modules_probes_like_the_bridge(tmp_path, monkeypatch):
    (tmp_path / "only_on_source.py").write_text("")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "ignored"))
    missing = hostenv.missing_modules(
        sys.executable, str(tmp_path), ("json", "only_on_source", "no_such_module_rdh")
    )
    assert [name for name, _ in missing] == ["no_such_module_rdh"]


def test_preflight_ignores_native_worker_commands(monkeypatch):
    monkeypatch.setattr(hostenv, "missing_modules", pytest.fail)
    hostenv.preflight(["python", "-m", "alphaapollo...worker"])


def test_preflight_names_missing_modules(monkeypatch):
    monkeypatch.setattr(
        hostenv, "missing_modules", lambda python, source: [["mcp", "ModuleNotFoundError"]]
    )
    with pytest.raises(RuntimeError, match=r"/env/python cannot import mcp .*rdsim_hostenv.py"):
        hostenv.preflight(LAUNCH, python="/env/python")


def test_preflight_passes_a_complete_env(monkeypatch):
    seen = []
    monkeypatch.setattr(
        hostenv, "missing_modules", lambda python, source: seen.append(python) or []
    )
    hostenv.preflight(LAUNCH)
    assert seen == [sys.executable]


def test_check_exits_2_with_build_hint(monkeypatch, capsys):
    monkeypatch.setattr(hostenv, "missing_modules", lambda python, source: [["alphacore", "x"]])
    assert hostenv.main(["check", "--python", "/env/python"]) == 2
    assert "alphacore: x" in capsys.readouterr().err


def test_requirements_are_exact_pins():
    lines = [
        line.strip()
        for line in Path(hostenv.REQUIREMENTS).read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert lines and all("==" in line for line in lines)
    assert "mcp==1.30.0" in lines


def test_build_layers_site_dirs_over_the_base(tmp_path):
    private = tmp_path / "private"
    (private / "fake_alphacore").mkdir(parents=True)
    (private / "fake_alphacore/__init__.py").write_text("")
    empty = tmp_path / "req.txt"
    empty.write_text("# nothing to install\n")
    python = hostenv.build(sys.executable, tmp_path / "env", [private], requirements=empty)
    assert Path(python).exists()
    assert hostenv.missing_modules(python, str(tmp_path), ("fake_alphacore", "json")) == []


def test_preflight_matches_only_the_launcher_entry_point(monkeypatch):
    monkeypatch.setattr(hostenv, "missing_modules", pytest.fail)
    hostenv.preflight(["python3", "/x/legacy_rdsim_launch.py", "-m", "worker"])


def test_pillow_is_probed():
    assert "PIL.Image" in hostenv.REQUIRED


def test_probe_is_bounded(tmp_path):
    (tmp_path / "hangs.py").write_text("import time\ntime.sleep(30)\n")
    missing = hostenv.missing_modules(sys.executable, str(tmp_path), ("hangs",), timeout_s=1)
    assert missing[0][0] == "<interpreter>" and "1 s" in missing[0][1]


def test_wheel_ships_the_files_next_to_the_launcher():
    tomllib = pytest.importorskip("tomllib")

    pyproject = Path(hostenv.SOURCE_ROOT) / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text())["tool"]["setuptools"]["package-data"]
    shipped = data["alphaapollo.domains.robotics.runtime.backends.robodojo"]
    for name in shipped:
        assert (BACKEND / name).is_file()
    assert Path(hostenv.REQUIREMENTS).name in shipped


def test_shutdown_timeout_must_exceed_teardown_bound(tmp_path):
    cfg = tmp_path / "launch.json"
    cfg.write_text('{"teardown_grace_s": 20}')
    env = {"RDSIM_LAUNCH_CONFIG": str(cfg)}
    with pytest.raises(ValueError, match=r"must exceed teardown_grace_s \+ 10 \(30\)"):
        hostenv.check_shutdown_timeout(LAUNCH, 30, env)
    hostenv.check_shutdown_timeout(LAUNCH, 31, env)
    with pytest.raises(ValueError, match=r"\(20\)"):  # default grace 10
        hostenv.check_shutdown_timeout(LAUNCH, 20, {})
    hostenv.check_shutdown_timeout(LAUNCH, 21, {})
    hostenv.check_shutdown_timeout(
        ["python3", "-m", "worker"], 1, env
    )  # native worker: not checked
    cfg.write_text('{"teardown_grace_s": 0}')
    with pytest.raises(ValueError, match="positive integer"):
        hostenv.check_shutdown_timeout(LAUNCH, 99, env)


def test_external_policy_worker_gets_a_shutdown_budget_past_the_bound(tmp_path):
    """An external shared policy declares no shutdown_timeout_s (lifecycle: external)."""
    cfg = tmp_path / "launch.json"
    cfg.write_text('{"teardown_grace_s": 20}')
    env = {"RDSIM_LAUNCH_CONFIG": str(cfg)}
    assert hostenv.worker_shutdown_timeout(LAUNCH, None, env) == 40.0
    assert hostenv.worker_shutdown_timeout(LAUNCH, None, {}) == 30.0
    assert hostenv.worker_shutdown_timeout(["python3", "-m", "worker"], None, env) == 20.0
    assert hostenv.worker_shutdown_timeout(LAUNCH, 31, env) == 31  # a declared budget stays
    with pytest.raises(ValueError, match=r"\(30\)"):
        hostenv.worker_shutdown_timeout(LAUNCH, 30, env)


def test_teardown_bound_matches_the_launcher():
    """The launcher may take grace + KILL_AFTER_S, then STRAGGLER_WAIT_S for leftover processes."""
    from alphaapollo.domains.robotics.runtime.backends.robodojo import rdsim_launch

    assert hostenv.LAUNCHER_TEARDOWN_S == rdsim_launch.KILL_AFTER_S + rdsim_launch.STRAGGLER_WAIT_S


def test_module_style_launcher_counts_as_rd_sim_mode():
    assert hostenv.uses_launcher(
        ["python3", "-m", "alphaapollo.domains.robotics.runtime.backends.robodojo.rdsim_launch"]
    )
    assert not hostenv.uses_launcher(["python3", "-m", "pkg.legacy_rdsim_launch"])
    assert not hostenv.uses_launcher(["python3", "-m", "worker"])


def test_launch_root_must_contain_the_worker_files(tmp_path):
    root = tmp_path / "rdh"
    root.mkdir()
    cfg = tmp_path / "launch.json"
    cfg.write_text(json.dumps({"root": str(root)}))
    env = {"RDSIM_LAUNCH_CONFIG": str(cfg)}
    hostenv.check_launch_root(LAUNCH, root / "runs" / "native", env)
    with pytest.raises(ValueError, match="binds only"):
        hostenv.check_launch_root(LAUNCH, tmp_path / "elsewhere" / "native", env)
    hostenv.check_launch_root(["python3", "-m", "worker"], tmp_path / "x", env)  # native mode


def test_check_gpu_requires_an_explicit_gpu_in_rd_sim_mode(tmp_path):
    command = ["python3", "rdsim_launch.py", "-m", "worker"]
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"root": "/r"}))
    env = {"RDSIM_LAUNCH_CONFIG": str(cfg)}
    with pytest.raises(ValueError, match="explicit GPU"):
        hostenv.check_gpu(command, env)
    hostenv.check_gpu(command, dict(env, ROBODOJO_GPU="1"))
    cfg.write_text(json.dumps({"root": "/r", "gpu": 0}))
    hostenv.check_gpu(command, env)
    hostenv.check_gpu(["python3", "-m", "worker"], {})  # native mode: no requirement
