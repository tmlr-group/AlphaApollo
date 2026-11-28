#!/usr/bin/env python3
"""Start the RoboDojo harness worker inside the verified ``rd-sim`` environment.

Opt-in replacement for a native ``worker_command``. A batch sets::

    worker_command: [python3, <this file>, -m,
                     alphaapollo.domains.robotics.runtime.backends.robodojo.worker]

and the session appends the usual worker arguments. The worker module, its arguments and the
harness code are unchanged; only the process runs in the ``rd-sim`` image (fixed Isaac Sim,
RoboDojo, assets and run settings, GPU isolation, a manifest per run) instead of a host or
Isaac6 enroot runtime.

The image holds no Git checkout and no Git binary, but the harness verifies its sources through
Git. This launcher therefore runs those checks on the host, writes an attestation, and the
in-container ``rdsim_site/sitecustomize.py`` answers the same queries from it:

- ``vla-evaluation-harness``: the host checkout must be clean at the pinned revision; the
  container re-hashes the bound ``src/vla_eval`` tree before reporting it clean.
- RoboDojo: the image's checkout at ``/workspace/RoboDojo``; its revision is read from
  ``rd-sim selftest`` and must equal the configured ``robodojo_revision``. The harness pin
  ``VERSIONS["robodojo"]`` is set to that revision inside the container only, and the frozen
  evaluation panel must have been generated for it.

``rd-sim shell`` binds only ``RD_OUT`` (read-write, at the same path), so the harness source,
dependency directory, vla_eval checkout and every path argument must lie under ``root``. Path
arguments are made absolute on the host: the container starts in ``/workspace/RoboDojo``.

The worker builds one env and verifies its frozen panel against the image's RoboDojo sources, so
the launcher passes ``RD_NUM_ENVS=1`` and ``RD_EVAL_PATCHES=0``: rd-sim's seedpad eval patch only
matters for multi-env batches and would replace a source file the panel digests.

Requires rd-sim rc1.3.2 or later (rd-sim sha256 ``b67d5837…``): its run manifest records the
``RD_NUM_ENVS`` this launcher passes (the worker builds one env); rc1.3.1 records 10 for every run.
The launcher requires a Linux host with process groups, waitid/WNOWAIT and kernel parent-death
signals. Unsupported hosts are rejected before setup or process startup.

Configuration: ``RDSIM_LAUNCH_CONFIG`` names a JSON file::

    {"rd_sim": "/release/tools/install/robotics-robodojo/rd-sim",
     "rd_config": "/home/u/.config/rd-sim/env",          # optional
     "root": "/home/u/rdh",                              # RD_OUT, bound into the container
     "cache_base": "/home/u/rdh-cache",                  # per GPU/port RD_CACHE below it
     "source": "/home/u/rdh/batches/b1/source",          # contains alphaapollo/
     "deps": "/home/u/rdh/deps",                         # alphacore, alphadiana
     "vla_eval": "/home/u/rdh/vla-evaluation-harness",   # Git checkout
     "robodojo_revision": "<full commit of the image's RoboDojo>",
     "image_sha256": "<sha256 of the released image>",   # rd-sim must resolve exactly this image
     "gpu": 0,                                           # unless ROBODOJO_GPU is set
     "teardown_grace_s": 10}                             # optional, see below

``num_envs`` may be given only as 1. On SIGTERM/SIGINT the launcher forwards the signal to
rd-sim's session (rd-sim tears its container down, killing stragglers after
``RD_TEARDOWN_GRACE`` = ``teardown_grace_s``), waits until that session is empty and kills it
after ``teardown_grace_s + 5`` seconds. If rd-sim exits with processes left in its session, the
launcher terminates them and waits up to 5 more seconds. The harness ``shutdown_timeout_s`` must
exceed the whole bound, ``teardown_grace_s + 10`` (``ManagedRoboDojoBackend`` checks it at config
load).
If the launcher itself is killed, rd-sim receives SIGTERM from the kernel (parent-death signal)
and tears down on its own.

``ROBODOJO_GPU`` (host GPU index, set by the runner) overrides ``gpu``. One of them is required:
there is no default GPU, so concurrent workers cannot all land on GPU 0 unnoticed. Python 3.6
compatible.
"""

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time

CONTAINER_ROBODOJO = "/workspace/RoboDojo"
ATTEST_SCHEMA = "rdsim-attest/v1"
SITE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rdsim_site")
PATH_ARGS = ("--output", "--eval-manifest", "--case-file")
# After a forwarded TERM/INT, rd-sim's session is killed this long after teardown_grace_s ...
KILL_AFTER_S = 5
# ... and processes left in the session after rd-sim exits get this long after their TERM.
STRAGGLER_WAIT_S = 5
# Caller variables rd-sim reads that only say where things are or how GPUs are isolated. Every
# other RD_* variable (run settings such as RD_PHYSX_THREADS, RD_NONRTX, RD_XLA_FLAGS,
# RD_EVAL_PATCHES, and RD_CONFIG) is dropped: the caller's shell cannot change a run unrecorded.
PASS_RD = (
    "RD_SIF",
    "RD_DATA",
    "RD_MANIFEST",
    "RD_VERIFY_DATA",
    "RD_APPTAINER",
    "RD_BASE",
    "RD_RELEASE_ROOT",
    "RD_OV_SEED",
    "RD_POLICY_SEED",
    "RD_GPU_ISOLATION",
    "RD_JAIL_UIDMAP",
    "RD_DRIVER_LIBDIR",
)
INNER = (
    'export PYTHONPATH="$1" ALPHACORE_ROBOTICS_SOURCES="$2" RDSIM_ATTEST="$3" '
    'PYTHONDONTWRITEBYTECODE=1; shift 3; exec python "$@"'
)


class LaunchError(RuntimeError):
    pass


def _check_host_support():
    """Reject hosts that cannot provide the launcher's Linux cleanup guarantees."""
    if not sys.platform.startswith("linux"):
        raise LaunchError("rd-sim worker launcher requires Linux parent-death signals")
    missing = [name for name in ("waitid", "killpg") if not callable(getattr(os, name, None))]
    missing += [
        name for name in ("P_PID", "WEXITED", "WNOHANG", "WNOWAIT") if not hasattr(os, name)
    ]
    if missing:
        raise LaunchError("rd-sim launcher lacks process supervision: " + ", ".join(missing))


def tree_sha256(package):
    """Digest of every file under ``package`` (relative path and content), bytecode excluded.

    ``rdsim_site/sitecustomize.py`` computes the same digest inside the container.
    """
    entries = []
    for base, dirs, files in os.walk(package):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            if name.endswith((".pyc", ".pyo")):
                continue
            path = os.path.join(base, name)
            with open(path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            entries.append([os.path.relpath(path, package).replace(os.sep, "/"), digest])
    entries.sort()
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def _git(checkout, *args):
    try:
        out = subprocess.check_output(
            ("git", "-C", checkout) + args, stderr=subprocess.STDOUT, universal_newlines=True
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise LaunchError(
            "git {} failed in {}: {}".format(" ".join(args), checkout, error)
        ) from error
    return out.strip()


def pinned_versions(deps):
    path = os.path.join(deps, "alphacore", "environments", "robotics", "versions.json")
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError) as error:
        raise LaunchError(f"cannot read the harness source pins at {path}: {error}") from error


def attest_vla_eval(checkout, revision):
    """Check the host checkout as ``harness.resolve`` would, and digest its package tree."""
    checkout = os.path.realpath(checkout)
    measured = _git(checkout, "rev-parse", "HEAD")
    if measured != revision:
        raise LaunchError(f"vla-evaluation-harness is at {measured}, the harness pins {revision}")
    if _git(checkout, "status", "--porcelain", "--untracked-files=normal"):
        raise LaunchError(f"vla-evaluation-harness checkout {checkout} is locally modified")
    package = os.path.join(checkout, "src", "vla_eval")
    if not os.path.isfile(os.path.join(package, "__init__.py")):
        raise LaunchError(f"no vla_eval package under {checkout}")
    return {
        "root": checkout,
        "revision": revision,
        "package": "src/vla_eval",
        "tree_sha256": tree_sha256(package),
    }


def under(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def option(args, name):
    for i, arg in enumerate(args[:-1]):
        if arg == name:
            return args[i + 1]
    return None


def rewrite_args(args):
    """Point ``--native-checkout`` at the image's RoboDojo; everything else passes unchanged."""
    out = list(args)
    for i, arg in enumerate(out[:-1]):
        if arg == "--native-checkout":
            out[i + 1] = CONTAINER_ROBODOJO
        elif arg in PATH_ARGS:
            out[i + 1] = os.path.abspath(out[i + 1])  # the container cwd is /workspace/RoboDojo
    return out


def check_paths(cfg, args):
    root = cfg["root"]
    named = [
        ("source", cfg["source"]),
        ("deps", cfg["deps"]),
        ("vla_eval", cfg["vla_eval"]),
        ("rdsim_site", SITE_DIR),
    ]
    named += [(name, option(args, name)) for name in PATH_ARGS if option(args, name)]
    outside = [f"{name}={path}" for name, path in named if not under(path, root)]
    if outside:
        raise LaunchError("rd-sim binds only {}; outside it: {}".format(root, ", ".join(outside)))


def selftest(cfg, env):
    """``rd-sim selftest --json`` with the worker's own env, run for every worker start.

    Not cached: the image rd-sim resolves can change with its config while the launcher stays
    the same, and rd-sim already caches the image digest in ``RD_CACHE``.
    """
    rd_sim = cfg["rd_sim"]
    with open(rd_sim, "rb") as f:
        launcher_sha = hashlib.sha256(f.read()).hexdigest()
    out = subprocess.check_output([rd_sim, "selftest", "--json"], env=env, universal_newlines=True)
    data = json.loads(out[out.index("{") :])
    data.setdefault("launcher", {})["sha256"] = launcher_sha
    return data


def attest_robodojo(cfg, probe):
    want = cfg["robodojo_revision"]
    have = (probe.get("container") or {}).get("robodojo_commit") or ""
    if len(want) != 40 or len(have) < 7 or not want.startswith(have):
        raise LaunchError(
            f"rd-sim image RoboDojo is {have!r}; configured robodojo_revision {want!r}"
        )
    # another image built from the same RoboDojo commit is not the released simulator
    want_image = str(cfg.get("image_sha256") or "")
    image = (probe.get("image") or {}).get("sha256")
    if not re.fullmatch(r"[0-9a-f]{64}", want_image):
        raise LaunchError("RDSIM_LAUNCH_CONFIG image_sha256 must be the image's 64-hex sha256")
    if image != want_image:
        raise LaunchError(
            f"rd-sim resolves image {image!r}; configured image_sha256 {want_image!r}"
        )
    return {
        "root": CONTAINER_ROBODOJO,
        "revision": want,
        "image_sha256": (probe.get("image") or {}).get("sha256"),
        "launcher_sha256": (probe.get("launcher") or {}).get("sha256"),
    }


def launch_gpu(cfg, environ):
    """``ROBODOJO_GPU``, else the config's ``gpu``; no default, a missing GPU is an error."""
    gpu = environ.get("ROBODOJO_GPU")
    if gpu is None or not str(gpu).strip():
        gpu = cfg.get("gpu")
        if gpu is None or type(gpu) is bool or (isinstance(gpu, str) and not gpu.strip()):
            raise LaunchError(
                "rd-sim launch mode needs an explicit GPU: set ROBODOJO_GPU or the launch "
                "config's gpu (there is no default GPU 0)"
            )
    return str(gpu).strip()


def run_id(args):
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S", time.gmtime())
    output = option(args, "--output")
    tag = os.path.basename(os.path.normpath(output)) if output else "worker"
    return f"{stamp}_rdh-{tag}-{os.getpid()}"


def teardown_grace(cfg):
    grace = cfg.get("teardown_grace_s", 10)
    if type(grace) is not int or grace < 1:
        raise LaunchError(f"teardown_grace_s must be a positive integer, got {grace!r}")
    return grace


def build(cfg, args, environ):
    """Return (argv, env, run id, attestation) for one worker; raises LaunchError."""
    if len(args) < 2 or args[0] != "-m":
        raise LaunchError("usage: rdsim_launch.py -m MODULE [ARGS...]")
    for key in ("rd_sim", "root", "cache_base", "source", "deps", "vla_eval", "robodojo_revision"):
        if not cfg.get(key):
            raise LaunchError(f"RDSIM_LAUNCH_CONFIG lacks {key!r}")
    num_envs = cfg.get("num_envs", 1)
    if type(num_envs) is not int or num_envs != 1:
        raise LaunchError(f"the worker builds one env; num_envs must be 1, not {num_envs!r}")
    check_paths(cfg, args)
    gpu = launch_gpu(cfg, environ)
    rid = run_id(args)
    port = option(args, "--port") or "x"
    env = {k: v for k, v in environ.items() if not k.startswith("RD_") or k in PASS_RD}
    env.update(
        RD_OUT=cfg["root"],
        RD_CACHE=os.path.join(cfg["cache_base"], f"gpu{gpu}-port{port}"),
        ROBODOJO_RUN_ID=rid,
        RD_NUM_ENVS="1",  # recorded in the rd-sim manifest
        RD_EVAL_PATCHES="0",  # keep the image's RoboDojo sources, which the frozen panel digests
        RD_TEARDOWN_GRACE=str(teardown_grace(cfg)),
        LC_ALL="C",
    )
    # rd-sim sources RD_CONFIG (default ~/.config/rd-sim/env): only the configured file, else none
    env["RD_CONFIG"] = cfg.get("rd_config") or os.devnull
    pins = pinned_versions(cfg["deps"])
    attestation = {
        "schema": ATTEST_SCHEMA,
        "run_id": rid,
        "vla_eval": attest_vla_eval(cfg["vla_eval"], pins["vla-evaluation-harness"]),
        "robodojo": attest_robodojo(cfg, selftest(cfg, env)),
        "harness_pins": {"robodojo": pins.get("robodojo")},
    }
    pythonpath = os.pathsep.join(
        [SITE_DIR, cfg["deps"], cfg["source"], os.path.join(attestation["vla_eval"]["root"], "src")]
    )
    sources = os.path.dirname(attestation["vla_eval"]["root"])
    attest_path = os.path.join(cfg["root"], "rdh-attest", rid + ".json")
    argv = [
        cfg["rd_sim"],
        "--gpus",
        gpu,
        "--run-id",
        rid,
        "shell",
        "--",
        "bash",
        "-c",
        INNER,
        "rdh",
        pythonpath,
        sources,
        attest_path,
    ] + rewrite_args(args)
    return argv, env, rid, attestation, attest_path


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def _kill_group(pgid, signum):
    try:
        os.killpg(pgid, signum)
    except ProcessLookupError:
        pass


def _group_members(pgid, proc="/proc"):
    """Live (not zombie) processes of process group ``pgid``; None when /proc is unreadable.

    rd-sim itself stays an unreaped zombie in its group until ``child.wait()``, so ``killpg(pgid,
    0)`` alone would report the group alive after every member has gone.
    """
    try:
        names = os.listdir(proc)
    except OSError:
        return None
    live = []
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(os.path.join(proc, name, "stat")) as f:
                stat = f.read()
        except OSError:
            continue
        fields = stat[stat.rfind(")") + 2 :].split()  # state, ppid, pgrp, ...
        if len(fields) > 2 and fields[2] == str(pgid) and fields[0] != "Z":
            live.append(int(name))
    return live


def _group_alive(pgid):
    members = _group_members(pgid)
    if members is not None:
        return bool(members)
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _exited(pid):
    """True once ``pid`` has exited. It stays unreaped, so its pid (rd-sim's pgid) is not reused."""
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def _parent_death_signal():
    """``preexec_fn``: rd-sim gets SIGTERM (and tears down) if the launcher dies, even killed."""
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        prctl = libc.prctl
    except (OSError, AttributeError):  # not Linux
        return None
    launcher = os.getpid()

    def arm():
        prctl(1, int(signal.SIGTERM), 0, 0, 0)  # PR_SET_PDEATHSIG
        if os.getppid() != launcher:  # the launcher died before the signal was armed
            os.kill(os.getpid(), signal.SIGTERM)

    return arm


def supervise(child, grace_s, state):
    """Wait for rd-sim and leave no process of its session behind.

    After a forwarded TERM/INT, rd-sim gets ``grace_s + KILL_AFTER_S`` seconds to tear down before
    its session is killed. Processes left in the session after rd-sim exits are terminated too,
    with ``STRAGGLER_WAIT_S`` before the KILL.
    """
    pgid = child.pid
    while not _exited(child.pid):
        _check_started_run(state)
        parent = state.get("parent")
        if parent and os.getppid() != parent and not state.get("orphaned"):
            # the harness died (even by SIGKILL): tear rd-sim down instead of leaving a worker
            # that waits in accept() on the GPU forever
            state["orphaned"] = True
            state["forward"](signal.SIGTERM, None)
        deadline = state.get("deadline")
        if deadline is not None and time.monotonic() >= deadline:
            _kill_group(pgid, signal.SIGKILL)
            state["deadline"] = None
        time.sleep(0.1)
    if _group_alive(pgid):
        _kill_group(pgid, signal.SIGTERM)
        end = time.monotonic() + STRAGGLER_WAIT_S
        while _group_alive(pgid) and time.monotonic() < end:
            time.sleep(0.1)
        _kill_group(pgid, signal.SIGKILL)
    return child.wait()


def _check_started_run(state):
    """Once rd-sim has written the run manifest (before its container starts), check it against
    the attestation and stop the run on a mismatch, before the worker serves any episode."""
    path = state.get("manifest")
    if not path or "start_check" in state or not os.path.isfile(path):
        return
    try:
        with open(path) as f:
            json.load(f)
    except (OSError, ValueError):
        return  # rd-sim is still writing it
    check = check_manifest(path, state["attestation"])
    state["start_check"] = check
    if state.get("on_start_check"):
        state["on_start_check"](check)
    if check["problems"]:
        state["forward"](signal.SIGTERM, None)


def main(argv=None):
    # Read before build(): its selftest takes a while, and a harness that dies meanwhile would
    # otherwise leave this launcher with the adopting process as its "parent".
    parent = os.getppid()
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--"]:
        args = args[1:]
    try:
        with open(os.environ["RDSIM_LAUNCH_CONFIG"]) as f:
            cfg = json.load(f)
        _check_host_support()
        command, env, rid, attestation, attest_path = build(cfg, args, os.environ)
        grace = teardown_grace(cfg)
    except (KeyError, OSError, ValueError, LaunchError, subprocess.CalledProcessError) as error:
        sys.stderr.write(f"rdsim_launch: {error}\n")
        return 2
    if os.getppid() != parent:
        sys.stderr.write("rdsim_launch: the harness exited during setup; rd-sim not started\n")
        return 2
    _write(attest_path, attestation)
    manifest = os.path.join(cfg["root"], "manifests", rid + ".json")
    state = {
        "child": None,
        "deadline": None,
        "parent": parent,
        "manifest": manifest,
        "attestation": attestation,
    }

    def forward(signum, frame):  # rd-sim tears its container down on TERM/INT
        if state["deadline"] is None:
            state["deadline"] = time.monotonic() + grace + KILL_AFTER_S
        if state["child"] is not None:
            _kill_group(state["child"].pid, signum)

    state["forward"] = forward
    # Installed before rd-sim starts, so a signal in between is forwarded rather than lost.
    previous = {sig: signal.signal(sig, forward) for sig in (signal.SIGTERM, signal.SIGINT)}
    # rd-sim and its container processes run in their own session: the harness audits its worker's
    # process group and rejects processes it does not own (the podman launcher does the same).
    # Keep start_new_session: the launcher must killpg the whole rd-sim tree without signalling
    # itself, which a shared process group would do (043d013b).
    # This launcher stays responsible for that session until it is empty.
    child = subprocess.Popen(
        command, env=env, start_new_session=True, preexec_fn=_parent_death_signal()
    )
    state["child"] = child
    if state["deadline"] is not None:
        _kill_group(child.pid, signal.SIGTERM)
    output = option(args, "--output")
    evidence_path = os.path.normpath(os.path.abspath(output)) + "-rdsim.json" if output else None
    evidence = {
        "run_id": rid,
        "attestation": attest_path,
        "gpu": command[command.index("--gpus") + 1],
        # A runner may os.killpg it if the launcher is killed. Check that the process still exists
        # and started no later than this record first: the pid can be reused once rd-sim is gone.
        "session_pid": child.pid,
        "manifest": manifest,
        "log": os.path.join(cfg["root"], "logs", rid + ".log"),
        "rd_config": env["RD_CONFIG"],
        "rd_env_dropped": sorted(k for k in os.environ if k.startswith("RD_") and k not in env),
    }

    def on_start_check(check):
        # ManagedRoboDojoBackend reads this file into every episode's evidence; it is not
        # rewritten afterwards, so its sha256 stays valid for every episode of a reused worker
        evidence["manifest_check_at_start"] = check
        if evidence_path:
            _write(evidence_path, evidence)

    state["on_start_check"] = on_start_check
    try:
        if evidence_path:
            _write(evidence_path, evidence)
    except BaseException:
        forward(signal.SIGTERM, None)
        supervise(child, grace, state)
        raise
    try:
        rc = supervise(child, grace, state)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    check = check_manifest(manifest, attestation)
    if evidence_path:
        final_path = evidence_path[: -len(".json")] + "-final.json"
        _write(final_path, {"run_id": rid, "manifest_check": check})
    start_problems = (state.get("start_check") or {}).get("problems")
    if start_problems:
        sys.stderr.write("rdsim_launch: stopped the run: {}\n".format("; ".join(start_problems)))
        return 2
    if rc == 0 and check.get("problems"):
        sys.stderr.write("rdsim_launch: {}\n".format("; ".join(check["problems"])))
        return 2
    return rc


def check_manifest(path, attestation):
    """The rd-sim run manifest must name the image and launcher the selftest attested."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
        man = json.loads(raw.decode())
    except (OSError, ValueError) as error:
        return {"problems": [f"rd-sim manifest unreadable: {error}"]}
    want = attestation.get("robodojo") or {}
    problems = []
    image = (man.get("image") or {}).get("sha256")
    if image != want.get("image_sha256"):
        problems.append(f"run image {image} != attested {want.get('image_sha256')}")
    launcher = (man.get("launcher") or {}).get("sha256")
    if launcher != want.get("launcher_sha256"):
        problems.append(f"run launcher {launcher} != attested {want.get('launcher_sha256')}")
    return {
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "image_sha256": image,
        "settings": man.get("settings"),
        "exit_code": man.get("exit_code"),
        "problems": problems,
    }


if __name__ == "__main__":
    sys.exit(main())
