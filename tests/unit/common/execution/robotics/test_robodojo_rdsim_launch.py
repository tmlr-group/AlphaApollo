"""The opt-in rd-sim worker launcher and its in-container source attestation."""

import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

BACKEND = (
    Path(__file__).resolve().parents[5] / "alphaapollo/domains/robotics/runtime/backends/robodojo"
)
WORKER = "alphaapollo.domains.robotics.runtime.backends.robodojo.worker"
RD_REV = "fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f"
IMAGE = "a" * 64  # the released image sha256 the tests pin
requires_linux_launcher = pytest.mark.skipif(
    not sys.platform.startswith("linux")
    or not callable(getattr(os, "waitid", None))
    or not hasattr(os, "WNOWAIT"),
    reason="rd-sim supervision requires Linux parent-death signals and waitid/WNOWAIT",
)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launch = _load("rdsim_launch_under_test", BACKEND / "rdsim_launch.py")


def _git(cwd, *args):
    return subprocess.run(
        ("git", "-C", str(cwd)) + args, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def layout(tmp_path):
    """A bound root with source, deps (pinned versions) and a clean vla_eval checkout."""
    root = tmp_path / "rdh"
    vla = root / "vla-evaluation-harness"
    (vla / "src/vla_eval/benchmarks").mkdir(parents=True)
    (vla / "src/vla_eval/__init__.py").write_text("")
    (vla / "src/vla_eval/benchmarks/robodojo.py").write_text("X = 1\n")
    _git(vla, "init", "-q")
    _git(vla, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(vla, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "pin")
    revision = _git(vla, "rev-parse", "HEAD")
    pins = root / "deps/alphacore/environments/robotics"
    pins.mkdir(parents=True)
    (pins / "versions.json").write_text(
        json.dumps({"vla-evaluation-harness": revision, "robodojo": "ee67a146"})
    )
    (root / "src/alphaapollo").mkdir(parents=True)
    case = root / "batches/b1/cases/e1"
    case.mkdir(parents=True)
    rd_sim = tmp_path / "rd-sim"
    rd_sim.write_text("#!/bin/sh\nexit 0\n")
    rd_sim.chmod(0o755)
    cfg = {
        "rd_sim": str(rd_sim),
        "root": str(root),
        "cache_base": str(tmp_path / "cache"),
        "source": str(root / "src"),
        "deps": str(root / "deps"),
        "vla_eval": str(vla),
        "robodojo_revision": RD_REV,
        "image_sha256": IMAGE,
        "gpu": 3,
    }
    return dict(root=root, vla=vla, revision=revision, case=case, cfg=cfg)


def _args(case, port=31850):
    return [
        "-m",
        WORKER,
        "--task",
        "stack_bowls",
        "--native-checkout",
        "/host/RoboDojo",
        "--eval-seed",
        "0",
        "--port",
        str(port),
        "--output",
        str(case / "artifacts/native"),
        "--eval-manifest",
        str(case / "panel.json"),
        "--case-file",
        str(case / "case.json"),
    ]


@pytest.fixture
def no_selftest(monkeypatch):
    probe = {
        "container": {"robodojo_commit": RD_REV},
        "image": {"sha256": IMAGE},
        "launcher": {"sha256": "lau"},
    }
    monkeypatch.setattr(launch, "selftest", lambda cfg, env: probe)
    monkeypatch.setattr(launch, "SITE_DIR", None)


def test_rewrite_points_native_checkout_at_image_and_keeps_the_rest():
    args = ["-m", WORKER, "--task", "t", "--native-checkout", "/host/RD", "--port", "5"]
    out = launch.rewrite_args(args)
    assert out[out.index("--native-checkout") + 1] == "/workspace/RoboDojo"
    assert [a for a in out if a != "/workspace/RoboDojo"] == [a for a in args if a != "/host/RD"]


def test_paths_outside_the_bound_root_are_rejected(layout, monkeypatch):
    monkeypatch.setattr(launch, "SITE_DIR", str(layout["root"]))
    args = _args(layout["case"])
    args[args.index("--case-file") + 1] = "/elsewhere/case.json"
    with pytest.raises(launch.LaunchError, match="--case-file=/elsewhere/case.json"):
        launch.check_paths(layout["cfg"], args)


def test_vla_eval_must_be_clean_at_the_pinned_revision(layout):
    att = launch.attest_vla_eval(str(layout["vla"]), layout["revision"])
    assert att["tree_sha256"] == launch.tree_sha256(str(layout["vla"] / "src/vla_eval"))
    with pytest.raises(launch.LaunchError, match="pins"):
        launch.attest_vla_eval(str(layout["vla"]), "0" * 40)
    (layout["vla"] / "src/vla_eval/benchmarks/robodojo.py").write_text("X = 2\n")
    with pytest.raises(launch.LaunchError, match="locally modified"):
        launch.attest_vla_eval(str(layout["vla"]), layout["revision"])


def test_image_robodojo_must_match_the_configured_revision():
    cfg = {"robodojo_revision": RD_REV, "image_sha256": IMAGE}
    probe = {"container": {"robodojo_commit": "fbfbbcb"}, "image": {"sha256": IMAGE}}
    assert launch.attest_robodojo(cfg, probe)["revision"] == RD_REV
    with pytest.raises(launch.LaunchError):
        launch.attest_robodojo(cfg, dict(probe, container={"robodojo_commit": "ee67a14"}))
    with pytest.raises(launch.LaunchError):
        launch.attest_robodojo(dict(cfg, robodojo_revision="fbfbbcb"), probe)


def test_image_sha256_is_required_and_must_match():
    cfg = {"robodojo_revision": RD_REV, "image_sha256": IMAGE}
    probe = {"container": {"robodojo_commit": "fbfbbcb"}, "image": {"sha256": IMAGE}}
    with pytest.raises(launch.LaunchError, match="image_sha256 must be"):
        launch.attest_robodojo({"robodojo_revision": RD_REV}, probe)
    other = dict(probe, image={"sha256": "b" * 64})  # same RoboDojo commit, another image
    with pytest.raises(launch.LaunchError, match="configured image_sha256"):
        launch.attest_robodojo(cfg, other)


def test_build_runs_the_unchanged_module_through_rd_sim_shell(layout, no_selftest, monkeypatch):
    monkeypatch.setattr(launch, "SITE_DIR", str(layout["root"] / "site"))
    argv, env, rid, att, attest_path = launch.build(
        layout["cfg"], _args(layout["case"]), {"ROBODOJO_GPU": "1"}
    )
    assert argv[:7] == [layout["cfg"]["rd_sim"], "--gpus", "1", "--run-id", rid, "shell", "--"]
    tail = argv[argv.index("rdh") + 4 :]
    assert (
        tail[:2] == ["-m", WORKER]
        and tail[tail.index("--native-checkout") + 1] == "/workspace/RoboDojo"
    )
    pythonpath, sources = argv[argv.index("rdh") + 1], argv[argv.index("rdh") + 2]
    assert pythonpath.split(os.pathsep)[-1] == str(layout["vla"] / "src")
    assert sources == str(layout["root"])
    assert env["RD_OUT"] == str(layout["root"]) and env["RD_CACHE"].endswith("gpu1-port31850")
    assert env["RD_NUM_ENVS"] == "1" and env["RD_EVAL_PATCHES"] == "0"
    assert env["RD_TEARDOWN_GRACE"] == "10"
    assert att["robodojo"]["revision"] == RD_REV and att["harness_pins"] == {"robodojo": "ee67a146"}
    assert attest_path.startswith(str(layout["root"]))


def _fake_sources():
    sources = types.ModuleType("sources")
    sources.VERSIONS = {"robodojo": "ee67a146", "vla-evaluation-harness": "x"}
    sources.calls = []
    sources.git_output = lambda checkout, *a: sources.calls.append((checkout, a)) or "host"
    return sources


def test_site_answers_attested_git_queries_and_fails_closed(layout):
    site = _load("rdsim_site_under_test", BACKEND / "rdsim_site/sitecustomize.py")
    att = {
        "vla_eval": launch.attest_vla_eval(str(layout["vla"]), layout["revision"]),
        "robodojo": {"root": str(layout["root"] / "RoboDojo"), "revision": RD_REV},
    }
    (layout["root"] / "RoboDojo").mkdir()
    sources = _fake_sources()
    git = site.install(att, sources)
    package = layout["vla"] / "src/vla_eval"
    assert sources.VERSIONS["robodojo"] == RD_REV
    assert git(package, "rev-parse", "--show-toplevel") == str(layout["vla"])
    assert git(layout["vla"], "rev-parse", "HEAD") == layout["revision"]
    assert git(layout["vla"], "status", "--porcelain", "--untracked-files=normal") == ""
    assert git(layout["root"] / "RoboDojo", "rev-parse", "HEAD") == RD_REV
    with pytest.raises(RuntimeError, match="does not cover"):
        git(layout["root"] / "RoboDojo", "status", "--porcelain")
    assert git("/other", "rev-parse", "HEAD") == "host" and sources.calls == [
        ("/other", ("rev-parse", "HEAD"))
    ]

    tampered = _fake_sources()
    git = site.install(att, tampered)
    (package / "benchmarks/robodojo.py").write_text("X = 3\n")
    assert git(layout["vla"], "status", "--porcelain", "--untracked-files=normal").endswith(
        "mismatch)"
    )


def test_site_digest_matches_launcher_digest(layout):
    site = _load("rdsim_site_digest", BACKEND / "rdsim_site/sitecustomize.py")
    package = str(layout["vla"] / "src/vla_eval")
    (layout["vla"] / "src/vla_eval/__pycache__").mkdir()
    (layout["vla"] / "src/vla_eval/__pycache__/x.cpython-311.pyc").write_bytes(b"\0")
    assert site.tree_sha256(package) == launch.tree_sha256(package)


@requires_linux_launcher
def test_main_writes_attestation_and_pointer_and_returns_child_code(layout, tmp_path, monkeypatch):
    """End to end with a fake rd-sim that runs the shell command locally."""
    fake = tmp_path / "fake-rd-sim"
    fake.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = selftest ]; then\n'
        'echo \'{"container": {"robodojo_commit": "fbfbbcb"}, "image": {"sha256": '
        f'"{IMAGE}"}}}}\'; exit 0; fi\n'
        'while [ "$1" != -- ]; do shift; done; shift\n'
        'echo "gpus=$RD_OUT" > "$RD_OUT/ran.txt"; "$@"; exit 7\n'
    )
    fake.chmod(0o755)
    layout["cfg"]["rd_sim"] = str(fake)
    site = layout["root"] / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text("")
    monkeypatch.setattr(launch, "SITE_DIR", str(site))
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(layout["cfg"]))
    monkeypatch.setenv("RDSIM_LAUNCH_CONFIG", str(cfg_path))
    args = _args(layout["case"])
    args[1] = (
        "json.tool"  # a harmless module: prints an attestation-free usage error, exits non-zero
    )
    args = args[:2]
    out = layout["case"] / "artifacts/native"
    args += ["--output", str(out)]
    code = launch.main(args)
    assert code == 7
    pointer = json.loads(Path(str(out) + "-rdsim.json").read_text())
    att = json.loads(Path(pointer["attestation"]).read_text())
    assert att["schema"] == "rdsim-attest/v1" and att["vla_eval"]["revision"] == layout["revision"]
    assert pointer["manifest"].endswith(pointer["run_id"] + ".json")
    assert isinstance(pointer["session_pid"], int) and pointer["session_pid"] != os.getpid()
    assert (layout["root"] / "ran.txt").exists()


def test_main_reports_configuration_errors(monkeypatch, capsys):
    monkeypatch.delenv("RDSIM_LAUNCH_CONFIG", raising=False)
    assert launch.main(["-m", WORKER]) == 2
    assert "rdsim_launch:" in capsys.readouterr().err


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_unsupported_host_is_rejected_before_setup(tmp_path, monkeypatch, capsys, platform):
    cfg = tmp_path / "cfg.json"
    cfg.write_text("{}")
    monkeypatch.setenv("RDSIM_LAUNCH_CONFIG", str(cfg))
    monkeypatch.setattr(launch.sys, "platform", platform)

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported host reached setup or process startup")

    monkeypatch.setattr(launch, "build", forbidden)
    monkeypatch.setattr(launch, "_write", forbidden)
    monkeypatch.setattr(launch.subprocess, "Popen", forbidden)
    assert launch.main(["-m", WORKER]) == 2
    assert "requires Linux" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [cfg]


@pytest.mark.parametrize("missing", ["waitid", "killpg", "P_PID", "WEXITED", "WNOHANG", "WNOWAIT"])
def test_missing_supervision_is_rejected_before_setup(tmp_path, monkeypatch, capsys, missing):
    cfg = tmp_path / "cfg.json"
    cfg.write_text("{}")
    monkeypatch.setenv("RDSIM_LAUNCH_CONFIG", str(cfg))
    monkeypatch.setattr(launch.sys, "platform", "linux")
    monkeypatch.delattr(launch.os, missing, raising=False)

    def forbidden(*args, **kwargs):
        pytest.fail("missing supervision reached setup or process startup")

    monkeypatch.setattr(launch, "build", forbidden)
    monkeypatch.setattr(launch, "_write", forbidden)
    monkeypatch.setattr(launch.subprocess, "Popen", forbidden)
    assert launch.main(["-m", WORKER]) == 2
    assert missing in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [cfg]


def test_linux_host_support_accepts_required_primitives(monkeypatch):
    monkeypatch.setattr(launch.sys, "platform", "linux")
    for name in ("waitid", "killpg"):
        monkeypatch.setattr(launch.os, name, lambda *args: None, raising=False)
    for name in ("P_PID", "WEXITED", "WNOHANG", "WNOWAIT"):
        monkeypatch.setattr(launch.os, name, 1, raising=False)
    launch._check_host_support()


def test_launcher_parses_as_python_3_6():
    """Runners on EL8 hosts start the launcher with the system Python 3.6."""
    import ast

    ast.parse((BACKEND / "rdsim_launch.py").read_text(), feature_version=(3, 6))


def test_host_pin_moves_only_the_robodojo_pin():
    site = _load("rdsim_site_host", BACKEND / "rdsim_site/sitecustomize.py")
    sources = _fake_sources()
    original = sources.git_output
    site.pin_host(RD_REV, sources)
    assert sources.VERSIONS == {"robodojo": RD_REV, "vla-evaluation-harness": "x"}
    assert sources.git_output is original
    with pytest.raises(ValueError, match="full commit"):
        site.pin_host("fbfbbcb", _fake_sources())


def test_host_pin_is_inert_in_interpreters_without_alphacore(tmp_path):
    """The runner's PYTHONPATH also reaches the launcher on the system Python."""
    env = {
        "PATH": os.environ["PATH"],
        "RDSIM_HOST_ROBODOJO": RD_REV,
        "PYTHONPATH": str(BACKEND / "rdsim_site"),
        "PYTHONNOUSERSITE": "1",
    }
    # Hide alphacore from this interpreter, whatever is installed on the host: a meta-path finder
    # that refuses it is installed before site.main() runs the sitecustomize under test.
    hide = (
        "import sys\n"
        "class Hide:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] == 'alphacore':\n"
        "            raise ModuleNotFoundError(name)\n"
        "sys.meta_path.insert(0, Hide())\n"
        "import site; site.main()\n"
    )
    probe = "print('alphacore.environments.robotics.sources' not in sys.modules)"
    r = subprocess.run(
        [sys.executable, "-S", "-c", hide + probe],
        env=env,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "True"


# a fake rd-sim's run manifest, naming the image (none) and launcher the selftest attested
FAKE_MANIFEST = (
    'mkdir -p "$RD_OUT/manifests"; python3 -c "import hashlib, json, sys; '
    f"json.dump({{'image': {{'sha256': '{IMAGE}'}}, 'launcher': {{'sha256': "
    "hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest()}, 'exit_code': 0}, "
    'open(sys.argv[2], \'w\'))" "$0" "$RD_OUT/manifests/$ROBODOJO_RUN_ID.json"\n'
)


@requires_linux_launcher
def test_rd_sim_runs_in_its_own_session(layout, tmp_path, monkeypatch):
    """The harness rejects unknown processes in its worker's process group."""
    fake = tmp_path / "fake-rd-sim"
    fake.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = selftest ]; then\n'
        'echo \'{"container": {"robodojo_commit": "fbfbbcb"}, "image": {"sha256": '
        f'"{IMAGE}"}}}}\'; exit 0; fi\n'
        'python3 -c "import os; print(os.getsid(0), os.getpgid(0))" > "$RD_OUT/ids.txt"\n'
        + FAKE_MANIFEST
    )
    fake.chmod(0o755)
    layout["cfg"]["rd_sim"] = str(fake)
    site = layout["root"] / "site"
    site.mkdir()
    monkeypatch.setattr(launch, "SITE_DIR", str(site))
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(layout["cfg"]))
    monkeypatch.setenv("RDSIM_LAUNCH_CONFIG", str(cfg_path))
    assert launch.main(["-m", WORKER]) == 0
    sid, pgid = map(int, (layout["root"] / "ids.txt").read_text().split())
    assert sid != os.getsid(0) and pgid != os.getpgid(0)


def test_host_pin_is_inert_when_alphacore_lacks_its_dependencies(tmp_path):
    """alphacore on the path but not importable (e.g. no pydantic) is not the harness process."""
    pkg = tmp_path / "alphacore/environments/robotics"
    pkg.mkdir(parents=True)
    for d in (tmp_path / "alphacore", tmp_path / "alphacore/environments", pkg):
        (d / "__init__.py").write_text("")
    (pkg / "sources.py").write_text("import no_such_dependency_xyz\n")
    env = {
        "PATH": os.environ["PATH"],
        "RDSIM_HOST_ROBODOJO": RD_REV,
        "PYTHONPATH": os.pathsep.join([str(BACKEND / "rdsim_site"), str(tmp_path)]),
        "PYTHONNOUSERSITE": "1",
    }
    r = subprocess.run(["python3", "-c", "print('ok')"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_num_envs_other_than_one_is_rejected(layout, no_selftest):
    layout["cfg"]["num_envs"] = 10
    with pytest.raises(launch.LaunchError, match="num_envs must be 1, not"):
        launch.build(layout["cfg"], _args(layout["case"]), {})


def test_relative_path_arguments_reach_the_container_absolute(layout, no_selftest, monkeypatch):
    monkeypatch.setattr(launch, "SITE_DIR", str(layout["root"] / "site"))
    monkeypatch.chdir(layout["case"])
    args = _args(layout["case"])
    for name, rel in (("--output", "artifacts/native"), ("--case-file", "case.json")):
        args[args.index(name) + 1] = rel
    argv = launch.build(layout["cfg"], args, {})[0]
    assert argv[argv.index("--output") + 1] == str(layout["case"] / "artifacts/native")
    assert argv[argv.index("--case-file") + 1] == str(layout["case"] / "case.json")


def test_selftest_probes_the_image_rd_sim_resolves_now(tmp_path):
    """No cache keyed by the launcher alone: a new image must not inherit an old attestation."""
    fake = tmp_path / "rd-sim"
    fake.write_text('#!/bin/sh\necho "{\\"image\\": {\\"path\\": \\"$RD_SIF\\"}}"\n')
    fake.chmod(0o755)
    cfg = {"rd_sim": str(fake), "cache_base": str(tmp_path / "cache")}
    env = dict(os.environ)
    first = launch.selftest(cfg, dict(env, RD_SIF="/a.sif"))
    second = launch.selftest(cfg, dict(env, RD_SIF="/b.sif"))
    assert (first["image"]["path"], second["image"]["path"]) == ("/a.sif", "/b.sif")
    assert not (tmp_path / "cache").exists()


# rd-sim stand-in: records its process group, keeps a child in it, and on TERM tears both down
# the way rd-sim does (or, with STUBBORN=1, leaves a TERM-immune child behind).
_SESSION_RD_SIM = """#!/bin/bash
if [ "$1" = selftest ]; then
  echo '{"container": {"robodojo_commit": "fbfbbcb"}, "image": {"sha256": "@IMAGE@"}}'; exit 0
fi
if [ -n "$STUBBORN" ]; then bash -c 'trap "" TERM; while :; do sleep 0.2; done' & fi
trap 'kill $SLEEPER 2>/dev/null; exit 143' TERM
sleep 300 & SLEEPER=$!
ps -o pgid= $$ | tr -d ' ' > "$RD_OUT/pgid"
wait
""".replace("@IMAGE@", IMAGE)


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def _start_launcher(layout, tmp_path, extra_env=None, grace=1):
    import sys
    import time

    fake = tmp_path / "session-rd-sim"
    fake.write_text(_SESSION_RD_SIM)
    fake.chmod(0o755)
    site = layout["root"] / "site"
    site.mkdir(exist_ok=True)
    layout["cfg"].update(rd_sim=str(fake), teardown_grace_s=grace)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(layout["cfg"]))
    code = (
        "import importlib.util, sys\n"
        f"path = {str(BACKEND / 'rdsim_launch.py')!r}\n"
        "spec = importlib.util.spec_from_file_location('l', path)\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        f"m.SITE_DIR = {str(site)!r}\n"
        f"sys.exit(m.main(['-m', {WORKER!r}]))\n"
    )
    env = dict(os.environ, RDSIM_LAUNCH_CONFIG=str(cfg_path), **(extra_env or {}))
    proc = subprocess.Popen([sys.executable, "-c", code], env=env, start_new_session=True)
    marker = layout["root"] / "pgid"
    deadline = time.monotonic() + 20
    while not (marker.exists() and marker.read_text().strip()):
        assert proc.poll() is None and time.monotonic() < deadline
        time.sleep(0.05)
    return proc, int(marker.read_text())


def _gone(pgid, timeout_s):
    import time

    deadline = time.monotonic() + timeout_s
    while _group_alive(pgid):
        if time.monotonic() > deadline:
            os.killpg(pgid, 9)
            return False
        time.sleep(0.05)
    return True


@requires_linux_launcher
def test_term_leaves_no_rd_sim_session_behind(layout, tmp_path):
    import signal

    proc, pgid = _start_launcher(layout, tmp_path)
    assert pgid != os.getpgid(proc.pid)
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=20)
    assert not _group_alive(pgid)


@requires_linux_launcher
def test_term_immune_session_members_are_killed_after_the_grace(layout, tmp_path):
    import signal

    proc, pgid = _start_launcher(layout, tmp_path, {"STUBBORN": "1"}, grace=1)
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=30)
    assert not _group_alive(pgid)


@requires_linux_launcher
def test_killed_launcher_still_tears_down_rd_sim(layout, tmp_path):
    """SIGKILL (the ManagedProcesses escalation) reaches rd-sim as SIGTERM via the kernel."""
    proc, pgid = _start_launcher(layout, tmp_path)
    proc.kill()
    proc.wait(timeout=10)
    assert _gone(pgid, 15)


@requires_linux_launcher
def test_pointer_write_failure_stops_the_started_session(layout, tmp_path, monkeypatch):
    fake = tmp_path / "session-rd-sim"
    fake.write_text(_SESSION_RD_SIM)
    fake.chmod(0o755)
    site = layout["root"] / "site"
    site.mkdir()
    monkeypatch.setattr(launch, "SITE_DIR", str(site))
    layout["cfg"].update(rd_sim=str(fake), teardown_grace_s=1)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(layout["cfg"]))
    monkeypatch.setenv("RDSIM_LAUNCH_CONFIG", str(cfg_path))
    real_write = launch._write
    marker = layout["root"] / "pgid"

    def failing_write(path, data):
        if path.endswith("-rdsim.json"):
            import time

            while not (marker.exists() and marker.read_text().strip()):
                time.sleep(0.05)
            raise OSError("disk full")
        return real_write(path, data)

    monkeypatch.setattr(launch, "_write", failing_write)
    out = layout["case"] / "artifacts/native"
    with pytest.raises(OSError, match="disk full"):
        launch.main(["-m", WORKER, "--output", str(out)])
    assert not _group_alive(int(marker.read_text()))


def test_caller_rd_settings_and_config_do_not_reach_rd_sim(layout, no_selftest, monkeypatch):
    site = layout["root"] / "site"
    site.mkdir()
    monkeypatch.setattr(launch, "SITE_DIR", str(site))
    environ = {
        "RD_PHYSX_THREADS": "1",
        "RD_NONRTX": "on",
        "RD_CONFIG": "/home/u/.config/rd-sim/env",
        "RD_SIF": "/rel/images/x.sif",
        "RD_GPU_ISOLATION": "jail",
        "HOME": "/home/u",
    }
    env = launch.build(layout["cfg"], _args(layout["case"]), environ)[1]
    assert "RD_PHYSX_THREADS" not in env and "RD_NONRTX" not in env
    assert env["RD_CONFIG"] == os.devnull  # rd-sim sources no ~/.config/rd-sim/env
    assert env["RD_SIF"] == "/rel/images/x.sif" and env["RD_GPU_ISOLATION"] == "jail"
    assert env["RD_EVAL_PATCHES"] == "0" and env["HOME"] == "/home/u"
    layout["cfg"]["rd_config"] = "/rel/rd-sim.env"
    env = launch.build(layout["cfg"], _args(layout["case"]), environ)[1]
    assert env["RD_CONFIG"] == "/rel/rd-sim.env"


def test_manifest_must_name_the_attested_image_and_launcher(tmp_path):
    att = {"robodojo": {"image_sha256": "a" * 64, "launcher_sha256": "b" * 64}}
    man = tmp_path / "m.json"
    man.write_text(json.dumps({"image": {"sha256": "a" * 64}, "launcher": {"sha256": "b" * 64}}))
    ok = launch.check_manifest(str(man), att)
    assert ok["problems"] == [] and len(ok["manifest_sha256"]) == 64
    man.write_text(json.dumps({"image": {"sha256": "c" * 64}, "launcher": {"sha256": "b" * 64}}))
    assert any("image" in p for p in launch.check_manifest(str(man), att)["problems"])
    assert launch.check_manifest(str(tmp_path / "none.json"), att)["problems"]


def test_group_members_ignore_zombies(tmp_path):
    for pid, state, pgrp in ((10, "Z", 10), (11, "S", 10), (12, "R", 99)):
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "stat").write_text(f"{pid} (x y) {state} 1 {pgrp} {pgrp} 0 -1\n")
    assert launch._group_members(10, str(tmp_path)) == [11]
    (tmp_path / "11" / "stat").write_text("11 (x) Z 1 10 10 0 -1\n")
    assert launch._group_members(10, str(tmp_path)) == []


@requires_linux_launcher
def test_a_finished_session_is_not_held_for_the_straggler_wait():
    """rd-sim stays an unreaped zombie in its group; that alone must not count as alive."""
    import time

    child = subprocess.Popen(["true"], start_new_session=True)
    start = time.monotonic()
    assert launch.supervise(child, 1, {"deadline": None}) == 0
    assert time.monotonic() - start < launch.STRAGGLER_WAIT_S


@requires_linux_launcher
def test_dead_harness_tears_rd_sim_down(layout, tmp_path):
    """Harness SIGKILLed: the launcher (reparented) forwards TERM instead of leaving the worker."""
    import signal
    import sys
    import time

    fake = tmp_path / "session-rd-sim"
    fake.write_text(_SESSION_RD_SIM)
    fake.chmod(0o755)
    site = layout["root"] / "site"
    site.mkdir(exist_ok=True)
    layout["cfg"].update(rd_sim=str(fake), teardown_grace_s=1)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(layout["cfg"]))
    path = str(BACKEND / "rdsim_launch.py")
    launcher = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('l', {path!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        f"m.SITE_DIR = {str(site)!r}\n"
        f"sys.exit(m.main(['-m', {WORKER!r}]))\n"
    )
    harness = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {launcher!r}], start_new_session=True)\n"
        "time.sleep(300)\n"
    )
    env = dict(os.environ, RDSIM_LAUNCH_CONFIG=str(cfg_path))
    proc = subprocess.Popen([sys.executable, "-c", harness], env=env, start_new_session=True)
    marker = layout["root"] / "pgid"
    deadline = time.monotonic() + 20
    while not (marker.exists() and marker.read_text().strip()):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    pgid = int(marker.read_text())
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=10)
    assert _gone(pgid, 15)


_MANIFEST_RD_SIM = """#!/bin/bash
if [ "$1" = selftest ]; then
  echo '{"container": {"robodojo_commit": "fbfbbcb"}, "image": {"sha256": "@IMAGE@"}}'; exit 0
fi
mkdir -p "$RD_OUT/manifests"
lau=$(sha256sum "$0" | cut -d' ' -f1)
printf '{"image": {"sha256": "%s"}, "launcher": {"sha256": "%s"}, "exit_code": null}' \\
  "$RUN_IMAGE" "$lau" > "$RD_OUT/manifests/$ROBODOJO_RUN_ID.json"
trap 'echo stopped > "$RD_OUT/stopped"; exit 143' TERM
for i in $(seq 20); do sleep 0.1; done
exit 0
""".replace("@IMAGE@", IMAGE)


@pytest.mark.parametrize(
    ("image", "code"),
    [(IMAGE, 0), ("other", 2)],
)
@requires_linux_launcher
def test_a_run_of_another_image_is_stopped_before_the_worker_serves(
    layout, tmp_path, monkeypatch, image, code
):
    """rd-sim writes the run manifest before its container starts; the launcher checks it then."""
    import time

    fake = tmp_path / "manifest-rd-sim"
    fake.write_text(_MANIFEST_RD_SIM)
    fake.chmod(0o755)
    layout["cfg"].update(rd_sim=str(fake), teardown_grace_s=1)
    site = layout["root"] / "site"
    site.mkdir(exist_ok=True)
    monkeypatch.setattr(launch, "SITE_DIR", str(site))
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(layout["cfg"]))
    monkeypatch.setenv("RDSIM_LAUNCH_CONFIG", str(cfg_path))
    monkeypatch.setenv("RUN_IMAGE", image)  # not RD_*: passes to the fake rd-sim
    out = layout["case"] / "artifacts/native"
    t0 = time.monotonic()
    assert launch.main(["-m", WORKER, "--output", str(out)]) == code
    record = json.loads(Path(f"{out}-rdsim.json").read_text())
    start = record["manifest_check_at_start"]
    # the start record is final once checked (its sha256 is in every episode's evidence); the
    # post-run check goes to its own file
    assert "manifest_check" not in record
    final = json.loads(Path(f"{out}-rdsim-final.json").read_text())
    assert final["run_id"] == record["run_id"] and "problems" in final["manifest_check"]
    if code:
        assert any(f"run image other != attested {IMAGE}" in p for p in start["problems"])
        assert (layout["root"] / "stopped").exists() and time.monotonic() - t0 < 1.5
    else:
        assert start["problems"] == [] and not (layout["root"] / "stopped").exists()


@pytest.mark.parametrize(
    ("start", "final", "errors"),
    [
        ({"manifest_check_at_start": {"problems": []}}, None, []),
        ({"manifest_check_at_start": {"problems": []}}, {"manifest_check": {"problems": []}}, []),
        (
            {"manifest_check_at_start": {"problems": ["run image b != attested a"]}},
            None,
            ["rd-sim manifest_check_at_start: run image b != attested a"],
        ),
        (
            {"manifest_check_at_start": {"problems": []}},
            {"manifest_check": {"problems": ["rd-sim manifest unreadable: x"]}},
            ["rd-sim manifest_check: rd-sim manifest unreadable: x"],
        ),
        (None, None, ["rd-sim record worker-rdsim.json is missing; the run was not checked"]),
        ({"run_id": "r"}, None, ["rd-sim record worker-rdsim.json has no manifest_check_at_start"]),
    ],
)
def test_episode_evidence_requires_the_rdsim_start_check(tmp_path, start, final, errors):
    """In rd-sim launch mode a missing record or check is an error, not a silent pass."""
    from types import SimpleNamespace

    from alphaapollo.domains.robotics.runtime.backends.robodojo.session import (
        ManagedRoboDojoBackend,
    )

    output = tmp_path / "worker"
    for suffix, record in (("-rdsim.json", start), ("-rdsim-final.json", final)):
        if record is not None:
            Path(f"{output}{suffix}").write_text(json.dumps(record))
    backend = ManagedRoboDojoBackend.__new__(ManagedRoboDojoBackend)
    backend.policy = SimpleNamespace(
        metadata={}, options={"reuse_for_task": True}, close=lambda: None
    )
    backend._backend = backend._fatal_error = backend._worker_process = None
    backend._broken = False
    backend._episode_root = tmp_path
    backend._rdsim_output = output
    evidence = backend.finish_episode()
    assert evidence["cleanup_errors"] == errors
    assert ("rdsim.json" in evidence["files"]) == (start is not None)
    assert ("rdsim-final.json" in evidence["files"]) == (final is not None)
    assert backend._rdsim_output is None  # the worker is gone: its records are not reused


def test_native_worker_episodes_carry_no_rdsim_records(tmp_path):
    from types import SimpleNamespace

    from alphaapollo.domains.robotics.runtime.backends.robodojo.session import (
        ManagedRoboDojoBackend,
    )

    backend = ManagedRoboDojoBackend.__new__(ManagedRoboDojoBackend)
    backend.policy = SimpleNamespace(
        metadata={}, options={"reuse_for_task": True}, close=lambda: None
    )
    backend._backend = backend._fatal_error = backend._worker_process = None
    backend._broken = False
    backend._episode_root = tmp_path
    backend._rdsim_output = None
    evidence = backend.finish_episode()
    assert evidence["cleanup_errors"] == [] and "rdsim.json" not in evidence["files"]


def test_harness_death_during_setup_starts_no_rd_sim(tmp_path, monkeypatch):
    """The parent pid is read before the selftest; a change during setup means the harness died."""
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"teardown_grace_s": 1}))
    monkeypatch.setenv("RDSIM_LAUNCH_CONFIG", str(cfg))
    monkeypatch.setattr(launch, "_check_host_support", lambda: None)
    parents = iter([4242, 1])
    monkeypatch.setattr(launch.os, "getppid", lambda: next(parents, 1))
    attest = tmp_path / "attest.json"
    monkeypatch.setattr(
        launch, "build", lambda cfg, args, environ: (["true"], {}, "rid", {}, str(attest))
    )

    def no_popen(*args, **kwargs):
        raise AssertionError("rd-sim must not start")

    monkeypatch.setattr(launch.subprocess, "Popen", no_popen)
    assert launch.main(["-m", WORKER]) == 2
    assert not attest.exists()


def test_rd_sim_mode_has_no_default_gpu(layout, no_selftest, monkeypatch):
    """Without ROBODOJO_GPU or gpu the launcher refuses instead of using GPU 0."""
    monkeypatch.setattr(launch, "SITE_DIR", str(layout["root"] / "site"))
    cfg = dict(layout["cfg"])
    del cfg["gpu"]
    with pytest.raises(launch.LaunchError, match="explicit GPU"):
        launch.build(cfg, _args(layout["case"]), {})
    assert launch.build(cfg, _args(layout["case"]), {"ROBODOJO_GPU": "2"})[0][2] == "2"
    assert launch.build(dict(cfg, gpu=0), _args(layout["case"]), {})[0][2] == "0"


def test_rd_sim_mode_backend_refuses_a_missing_gpu_at_config_load(tmp_path, monkeypatch):
    """ManagedRoboDojoBackend fails at config load, before any worker starts."""
    from types import SimpleNamespace

    from alphaapollo.domains.robotics.runtime.backends.robodojo import session

    monkeypatch.setattr(session, "preflight", lambda command: None)
    monkeypatch.delenv("ROBODOJO_GPU", raising=False)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"root": str(tmp_path)}))
    monkeypatch.setenv("RDSIM_LAUNCH_CONFIG", str(cfg))
    worker = {"worker_command": ["python3", str(BACKEND / "rdsim_launch.py"), "-m", WORKER]}
    policy = SimpleNamespace(options={"shutdown_timeout_s": 30})
    with pytest.raises(ValueError, match="explicit GPU"):
        session.ManagedRoboDojoBackend(
            worker=worker, policy=policy, root=tmp_path, artifact_root=tmp_path, eval_seed=0
        )
