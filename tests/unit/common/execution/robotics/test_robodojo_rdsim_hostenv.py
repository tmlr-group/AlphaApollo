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


def test_default_managed_robodojo_deployment_clears_default_rdsim_teardown_bound():
    import yaml

    deployment = yaml.safe_load(
        (
            Path(hostenv.SOURCE_ROOT)
            / "alphaapollo/configs/domains/robotics/deployment/openpi/robodojo_native.yaml"
        ).read_text(encoding="utf-8")
    )
    timeout_s = deployment["options"]["shutdown_timeout_s"]
    hostenv.check_shutdown_timeout(LAUNCH, timeout_s, {})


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


def _robodojo_checkout(tmp_path):
    """A committed checkout with one digested source and one layout, and its panel."""
    import subprocess

    checkout = tmp_path / "RoboDojo"
    (checkout / "env").mkdir(parents=True)
    (checkout / "env/scene.py").write_text("X = 1\n")
    layout = checkout / "Assets/Eval_Layout/RoboDojo/arx_x5/0/stack_bowls_0.json"
    layout.parent.mkdir(parents=True)
    layout.write_text("{}")
    git = ["git", "-C", str(checkout), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-qm", "pin"], check=True)
    panel = {
        "native_source_files": [{"path": "env/scene.py", "sha256": "x"}],
        "layout_candidates": {
            "stack_bowls": [
                {
                    "layout": {"path": str(layout.relative_to(checkout)), "sha256": "y"},
                    "native_support_trajectories": [],
                }
            ]
        },
    }
    return checkout, layout, panel


RDSIM_COMMAND = ["python3", "rdsim_launch.py", "-m", "worker"]


def test_rd_sim_mode_accepts_a_clean_checkout_and_unrelated_files(tmp_path):
    checkout, _, panel = _robodojo_checkout(tmp_path)
    hostenv.check_native_checkout(RDSIM_COMMAND, checkout, panel)
    (checkout / "env/notes.txt").write_text("not digested")  # suffix the panel ignores
    (checkout / "README.md").write_text("outside the panel's paths")
    hostenv.check_native_checkout(RDSIM_COMMAND, checkout, panel)


@pytest.mark.parametrize("change", ["modified", "deleted", "untracked", "layout"])
def test_rd_sim_mode_refuses_a_patched_checkout(tmp_path, change):
    checkout, layout, panel = _robodojo_checkout(tmp_path)
    if change == "modified":
        (checkout / "env/scene.py").write_text("X = 2\n")
    elif change == "deleted":
        (checkout / "env/scene.py").unlink()
    elif change == "untracked":
        (checkout / "env/patch.py").write_text("")
    else:
        layout.write_text('{"patched": true}')
    with pytest.raises(ValueError, match="has local changes in files the evaluation panel"):
        hostenv.check_native_checkout(RDSIM_COMMAND, checkout, panel)
    hostenv.check_native_checkout(["python3", "-m", "worker"], checkout, panel)  # native mode


def test_rd_sim_backend_refuses_a_patched_checkout_at_config_load(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from alphaapollo.domains.robotics.runtime.backends.robodojo import session

    checkout, _, panel = _robodojo_checkout(tmp_path)
    (checkout / "env/scene.py").write_text("X = 2\n")
    panel_path = tmp_path / "panel.json"
    panel_path.write_text(json.dumps(panel))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"root": str(tmp_path), "gpu": 0}))
    monkeypatch.setenv("RDSIM_LAUNCH_CONFIG", str(cfg))
    monkeypatch.setattr(session, "preflight", lambda command: None)
    monkeypatch.setattr(session, "native_panel", lambda **kw: pytest.fail("checked too late"))
    worker = {
        "worker_command": ["python3", str(BACKEND / "rdsim_launch.py"), "-m", "worker"],
        "evaluation_panel": str(panel_path),
        "native_checkout": str(checkout),
    }
    policy = SimpleNamespace(options={"shutdown_timeout_s": 30})
    with pytest.raises(ValueError, match="env/scene.py"):
        session.ManagedRoboDojoBackend(
            worker=worker, policy=policy, root=tmp_path, artifact_root=tmp_path, eval_seed=0
        )
