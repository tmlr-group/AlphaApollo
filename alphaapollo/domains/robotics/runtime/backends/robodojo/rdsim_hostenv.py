#!/usr/bin/env python3
"""Build and check the harness host env for rd-sim runs on machines without one.

The harness host process and the helpers it starts must import alphacore, alphadiana,
alphacore_cli, mcp and the rest from the interpreter itself: the pi extension starts the
alphaapollo bridge with ``sys.executable`` and ``PYTHONPATH`` set to the source tree only
(``reasoning/agents/external/bridge/mcp_config.py``), so packages supplied through
``PYTHONPATH`` are invisible to it and the episode fails mid-run.

    rdsim_hostenv.py build --base PY --out DIR [--site-dir DIR ...] [--pip PY] [--source SRC]
    rdsim_hostenv.py check --python PY --source SRC

``build`` creates a venv over a base Python 3.11 env (for example the Pi_05 OpenPI venv under
RoboDojo's ``XPolicyLab``), installs the pinned ``rdsim_hostenv.requirements.txt`` into
``DIR/deps-pip`` and writes
one ``.pth`` that adds the ``--site-dir`` directories (alphacore, alphadiana, alphacore_cli),
``deps-pip`` and the base env's site-packages. ``--pip`` names another Python to run pip with
when the base env has none; it then installs Python 3.11 wheels (sdists only if none exist).
``check`` imports every required module the way the bridge does and exits 2 listing what is
missing, so a runner can fail before any episode. ``ManagedRoboDojoBackend`` runs the same
probe (``preflight``) on ``sys.executable`` whenever its worker command uses ``rdsim_launch.py``.
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REQUIREMENTS = os.path.join(HERE, "rdsim_hostenv.requirements.txt")
SOURCE_ROOT = os.path.abspath(os.path.join(HERE, *[os.pardir] * 6))  # contains alphaapollo/
REQUIRED = (
    "alphacore",
    "alphadiana",
    "alphacore_cli",
    "mcp",
    "openai",
    "omegaconf",
    "hydra",
    "uvicorn",
    "starlette",
    "jsonschema",
    "pydantic",
    "yaml",
    "numpy",
    "pandas",
    "pyarrow",
    "httpx",
    "PIL.Image",  # observation conversion on the host
)
PTH = "zz_rdsim_hostenv.pth"
LAUNCHER = "rdsim_launch.py"
PROBE_TIMEOUT_S = 300
# rdsim_launch.KILL_AFTER_S + rdsim_launch.STRAGGLER_WAIT_S: the launcher's own teardown beyond
# teardown_grace_s. Not imported: this file also runs as a script without the package.
LAUNCHER_TEARDOWN_S = 10
PROBE = (
    "import importlib, json, sys\n"
    "missing = []\n"
    "for name in sys.argv[1:]:\n"
    "    try:\n"
    "        importlib.import_module(name)\n"
    "    except Exception as error:\n"
    "        missing.append([name, type(error).__name__ + ': ' + str(error)])\n"
    "print(json.dumps(missing))\n"
)


def missing_modules(python, source, modules=REQUIRED, timeout_s=PROBE_TIMEOUT_S):
    """Modules ``python`` cannot import with only ``source`` on PYTHONPATH (as the bridge runs)."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["PYTHONPATH"] = source
    env["PYTHONNOUSERSITE"] = "1"
    try:
        out = subprocess.run(
            [python, "-c", PROBE, *modules],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return [["<interpreter>", f"import probe did not finish within {timeout_s} s"]]
    if out.returncode != 0:
        return [["<interpreter>", out.stderr.strip()[-500:]]]
    return json.loads(out.stdout)


def uses_launcher(worker_command):
    """The worker command runs ``rdsim_launch.py``, as a file or with ``-m ...rdsim_launch``."""
    parts = [str(part) for part in worker_command]
    if any(os.path.basename(part) == LAUNCHER for part in parts):
        return True
    module = LAUNCHER[: -len(".py")]
    return any(
        a == "-m" and b.rsplit(".", 1)[-1] == module for a, b in zip(parts, parts[1:], strict=False)
    )


def _launch_config(environ):
    path = environ.get("RDSIM_LAUNCH_CONFIG")
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read RDSIM_LAUNCH_CONFIG {path}: {exc}") from exc


def check_launch_root(worker_command, native_root, environ=None):
    """In rd-sim launch mode every worker file lies under ``native_root``; rd-sim binds only the
    launch config's ``root``, so check that at config load instead of in the first worker."""
    if not uses_launcher(worker_command):
        return
    root = _launch_config(os.environ if environ is None else environ).get("root")
    if not root:
        return  # the launcher itself reports the missing key
    native, bound = os.path.realpath(native_root), os.path.realpath(root)
    if not (native == bound or native.startswith(bound.rstrip(os.sep) + os.sep)):
        raise ValueError(
            f"rd-sim binds only {bound}, but the worker files would go to {native}; "
            "put the run's artifact root under the launch config root"
        )


def _teardown_bound(environ):
    grace = _launch_config(environ).get("teardown_grace_s", 10)
    if type(grace) is not int or grace < 1:
        raise ValueError(f"teardown_grace_s must be a positive integer, got {grace!r}")
    return grace + LAUNCHER_TEARDOWN_S


def check_shutdown_timeout(worker_command, shutdown_timeout_s, environ=None):
    """In rd-sim launch mode, ``shutdown_timeout_s`` must exceed the launcher's own teardown bound
    (``teardown_grace_s + 10``; teardown_grace_s from ``RDSIM_LAUNCH_CONFIG``, default 10), or the
    harness kills the launcher before it has emptied rd-sim's session."""
    if not uses_launcher(worker_command):
        return
    bound = _teardown_bound(os.environ if environ is None else environ)
    if not shutdown_timeout_s > bound:
        raise ValueError(
            f"shutdown_timeout_s ({shutdown_timeout_s}) must exceed teardown_grace_s + "
            f"{LAUNCHER_TEARDOWN_S} ({bound}) in rd-sim launch mode"
        )


def worker_shutdown_timeout(worker_command, declared, environ=None):
    """The worker's shutdown budget: the policy's ``shutdown_timeout_s`` when it declares one
    (checked against the rd-sim teardown bound), else a default. An external shared policy
    declares none; then a native worker keeps 20 s and an rd-sim launched worker gets its
    teardown bound plus 10 s, so the harness never kills the launcher mid-teardown."""
    if declared is not None:
        check_shutdown_timeout(worker_command, declared, environ)
        return declared
    if not uses_launcher(worker_command):
        return 20.0
    return float(_teardown_bound(os.environ if environ is None else environ) + 10)


def check_gpu(worker_command, environ=None):
    """In rd-sim launch mode the GPU must be explicit, ``ROBODOJO_GPU`` or the launch config's
    ``gpu``: the launcher has no default, so concurrent workers cannot all land on GPU 0."""
    if not uses_launcher(worker_command):
        return
    environ = os.environ if environ is None else environ
    if str(environ.get("ROBODOJO_GPU") or "").strip():
        return
    gpu = _launch_config(environ).get("gpu")
    if gpu is None or type(gpu) is bool or (isinstance(gpu, str) and not gpu.strip()):
        raise ValueError(
            "rd-sim launch mode needs an explicit GPU: set ROBODOJO_GPU or the gpu field of "
            "RDSIM_LAUNCH_CONFIG (there is no default GPU 0)"
        )


# Directories (and suffixes) alphadiana's ``native_panel`` digests in the RoboDojo checkout.
PANEL_SOURCE_DIRS = ("env", "env_cfg", "task/RoboDojo", "utils", "src/eval_client")
PANEL_SOURCE_SUFFIXES = (".py", ".yml", ".yaml")
GIT_TIMEOUT_S = 60


def _panel_files(panel):
    """Every checkout-relative path the frozen panel digests: sources, layouts, trajectories."""
    paths = {r["path"] for r in panel.get("native_source_files") or ()}
    for rows in (panel.get("layout_candidates") or {}).values():
        for row in rows:
            paths.add(row["layout"]["path"])
            paths.update(t["path"] for t in row.get("native_support_trajectories") or ())
    return paths


def _dirty_paths(checkout):
    """Paths ``git status`` reports (tracked changes and untracked files), renames both ways."""
    out = subprocess.run(
        ["git", "-C", str(checkout), "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        capture_output=True,
        timeout=GIT_TIMEOUT_S,
        check=True,
    ).stdout.decode()
    tokens, paths = out.split("\0"), []
    i = 0
    while i < len(tokens):
        entry = tokens[i]
        i += 1
        if len(entry) < 4:
            continue
        paths.append(entry[3:])
        if entry[0] in "RC" and i < len(tokens):  # the rename/copy source follows
            paths.append(tokens[i])
            i += 1
    return paths


def check_native_checkout(worker_command, checkout, panel):
    """In rd-sim launch mode the host RoboDojo checkout must be clean where the panel looks.

    The container verifies the frozen panel against the image's unpatched RoboDojo. A panel
    built from a locally modified checkout passes the host check (it digests the same patched
    files) and fails only inside the container, after the simulator has started. Refuse it at
    config load: no modified, deleted or untracked file under the panel's source directories or
    among the layouts and trajectories it digests.
    """
    if not uses_launcher(worker_command):
        return
    try:
        dirty = _dirty_paths(checkout)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(
            f"cannot check RoboDojo checkout {checkout} for local changes: {exc}"
        ) from exc
    digested = _panel_files(panel)
    hits = sorted(
        path
        for path in set(dirty)
        if path in digested
        or (
            path.endswith(PANEL_SOURCE_SUFFIXES)
            and any(path.startswith(d + "/") for d in PANEL_SOURCE_DIRS)
        )
    )
    if hits:
        shown = ", ".join(hits[:10]) + (f" (+{len(hits) - 10} more)" if len(hits) > 10 else "")
        raise ValueError(
            f"RoboDojo checkout {checkout} has local changes in files the evaluation panel "
            f"digests: {shown}. rd-sim runs the image's unmodified RoboDojo, so this panel would "
            "fail inside the container; restore the checkout and regenerate the panel from it"
        )


def preflight(worker_command, python=None, source=SOURCE_ROOT):
    """Raise before any worker starts when an rd-sim host env cannot run the agent bridge.

    A no-op unless ``worker_command`` uses ``rdsim_launch.py``. ``python`` defaults to
    ``sys.executable``, the interpreter the pi extension starts the bridge with.
    """
    if not uses_launcher(worker_command):
        return
    python = python or sys.executable
    missing = missing_modules(python, source)
    if missing:
        names = ", ".join(name for name, _ in missing)
        raise RuntimeError(
            f"rd-sim host env {python} cannot import {names} with only the harness source on "
            "PYTHONPATH (how the agent bridge starts); build one with "
            "`rdsim_hostenv.py build --base PY --out DIR [--site-dir DIR ...]` and verify it "
            "with `rdsim_hostenv.py check --python PY --source SRC`"
        )


def check(python, source):
    missing = missing_modules(python, source)
    if missing:
        lines = "\n".join(f"  {name}: {why}" for name, why in missing)
        sys.stderr.write(
            f"rdsim_hostenv: {python} cannot import the harness modules with only the source "
            f"on PYTHONPATH (how the pi bridge starts):\n{lines}\n"
            f"Build a host env with: {os.path.basename(__file__)} build --base <py3.11> "
            "--out <dir> --site-dir <dir with alphacore, alphadiana, alphacore_cli>\n"
        )
        return 2
    print(f"rdsim_hostenv: {python} imports every harness module")
    return 0


def _purelib(python):
    code = "import sysconfig; print(sysconfig.get_paths()['purelib'])"
    return subprocess.check_output([python, "-c", code], text=True).strip()


def build(base, out, site_dirs, requirements=REQUIREMENTS, pip=None):
    """Create ``out`` (a venv over ``base``) and return its interpreter path."""
    out = os.path.abspath(out)
    subprocess.check_call([base, "-m", "venv", "--without-pip", out])
    python = os.path.join(out, "bin", "python")
    deps = os.path.join(out, "deps-pip")
    with open(requirements) as f:
        pinned = [line for line in f if line.strip() and not line.lstrip().startswith("#")]
    if pinned:
        command = [pip or base, "-m", "pip", "install", "--no-deps", "--target", deps]
        if pip and pip != base:
            command += ["--python-version", "3.11", "--prefer-binary"]
        subprocess.check_call(command + ["-r", requirements])
    dirs = [os.path.abspath(d) for d in site_dirs] + [deps, _purelib(base)]
    line = "import site; " + "; ".join(f"site.addsitedir({d!r})" for d in dirs)
    with open(os.path.join(_purelib(python), PTH), "w") as f:
        f.write(line + "\n")
    return python


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="create the host env")
    b.add_argument("--base", required=True, help="base Python 3.11 (e.g. the openpi venv)")
    b.add_argument("--out", required=True)
    b.add_argument("--site-dir", action="append", default=[], help="dir with private packages")
    b.add_argument("--requirements", default=REQUIREMENTS)
    b.add_argument("--pip", help="Python whose pip installs the pins (default: --base)")
    b.add_argument("--source", help="harness source to check the result against")
    c = sub.add_parser("check", help="fail fast if the harness modules are not importable")
    c.add_argument("--python", default=sys.executable)
    c.add_argument("--source", default=SOURCE_ROOT, help="harness source (contains alphaapollo/)")
    args = parser.parse_args(argv)
    if args.command == "check":
        return check(args.python, args.source)
    python = build(args.base, args.out, args.site_dir, args.requirements, args.pip)
    print(f"rdsim_hostenv: built {python}")
    return check(python, args.source) if args.source else 0


if __name__ == "__main__":
    sys.exit(main())
