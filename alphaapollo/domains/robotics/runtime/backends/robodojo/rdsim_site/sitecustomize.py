"""In-container source attestation for harness workers started by ``rdsim_launch.py``.

Active only when ``RDSIM_ATTEST`` names the attestation written by the launcher. It changes two
things in ``alphacore.environments.robotics.sources`` before any harness module imports them:

- ``VERSIONS["robodojo"]`` becomes the image's RoboDojo revision, so the harness accepts the
  ``rd-sim`` checkout. A frozen panel built for another revision still fails closed.
- ``git_output`` answers the Git queries the harness makes on the two attested checkouts, which
  the image cannot run (no Git, no ``.git`` for RoboDojo). The vla_eval tree is re-hashed here
  and reported dirty unless it matches the host-verified digest. Any other query on an attested
  checkout raises; queries elsewhere go to the original function.

A malformed attestation stops the interpreter instead of running unverified.

On the host, ``RDSIM_HOST_ROBODOJO`` (a full commit, without ``RDSIM_ATTEST``) moves only the
RoboDojo pin, so the harness host process accepts a host mirror of the image's RoboDojo tree.
"""

import hashlib
import json
import os
from pathlib import Path


def tree_sha256(package):
    """Same digest as ``rdsim_launch.tree_sha256``."""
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


def _within(path, root):
    return path == root or root in path.parents


def install(attestation, sources):
    vla, robodojo = attestation["vla_eval"], attestation["robodojo"]
    vla_root, rd_root = Path(vla["root"]).resolve(), Path(robodojo["root"]).resolve()
    original = sources.git_output
    verdict = {}

    def vla_clean():
        if "clean" not in verdict:
            verdict["clean"] = tree_sha256(str(vla_root / vla["package"])) == vla["tree_sha256"]
        return verdict["clean"]

    def git_output(checkout, *arguments):
        path = Path(checkout).resolve()
        if _within(path, vla_root):
            if arguments == ("rev-parse", "--show-toplevel"):
                return str(vla_root)
            if arguments == ("rev-parse", "HEAD"):
                return vla["revision"]
            if arguments[:2] == ("status", "--porcelain"):
                return (
                    "" if vla_clean() else " M {} (attested digest mismatch)".format(vla["package"])
                )
        elif _within(path, rd_root):
            if arguments == ("rev-parse", "HEAD"):
                return robodojo["revision"]
        else:
            return original(checkout, *arguments)
        raise RuntimeError(
            "rd-sim attestation does not cover: git {} in {}".format(" ".join(arguments), path)
        )

    sources.git_output = git_output
    sources.VERSIONS["robodojo"] = robodojo["revision"]
    return git_output


def pin_host(revision, sources):
    """Host side of an rd-sim run: only the RoboDojo pin moves; Git checks stay real.

    The harness host process verifies the same frozen panel against a host mirror of the
    image's RoboDojo tree, which must be a Git checkout at ``revision``.
    """
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError(f"RDSIM_HOST_ROBODOJO must be a full commit, got {revision!r}")
    sources.VERSIONS["robodojo"] = revision


def _activate():
    path = os.environ.get("RDSIM_ATTEST")
    host = os.environ.get("RDSIM_HOST_ROBODOJO")
    if host and not path:
        # Only the harness process reads the pin; an interpreter that cannot import alphacore
        # (the launcher on the system Python, even with alphacore but not its deps on the path)
        # is not the harness, so the pin is not needed there.
        try:
            from alphacore.environments.robotics import sources
        except ImportError:
            return
        try:
            pin_host(host, sources)
        except Exception as error:
            raise SystemExit(f"rdsim host pin failed: {error}") from error
        return
    if not path:
        return
    try:
        with open(path) as f:
            attestation = json.load(f)
        if attestation.get("schema") != "rdsim-attest/v1":
            raise ValueError("unknown attestation schema {!r}".format(attestation.get("schema")))
        from alphacore.environments.robotics import sources

        install(attestation, sources)
    except Exception as error:  # fail closed: never run the worker unattested
        raise SystemExit(f"rdsim attestation failed: {error}") from error


_activate()
