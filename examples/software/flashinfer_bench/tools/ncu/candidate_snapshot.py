"""Package only main.py into a self-contained, immutable diagnostic harness."""

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

import base64
import hashlib
import os
import stat
from pathlib import Path

LIMIT = 1024 * 1024


def package(harness, workspace):
    # Do not follow candidate symlinks into credentials or other mounted trees.
    fd = os.open(Path(workspace) / "main.py", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("main.py must be a regular file")
        candidate = stream.read(LIMIT + 1)
    if len(candidate) > LIMIT:
        raise ValueError("Candidate exceeds 1 MiB")
    candidate.decode("utf-8")
    encoded = base64.b64encode(candidate).decode("ascii")
    diagnostic = base64.b64encode(harness.encode()).decode("ascii")
    # Real .py files preserve inspect.getsource for Triton JIT. Neither an agent
    # workspace mount nor model-authored base64 is needed in the GPU sandbox.
    source = f"""import base64, os, runpy, sys, tempfile
from pathlib import Path
with tempfile.TemporaryDirectory(prefix="ncu-candidate-") as directory:
    root = Path(directory)
    (root / "main.py").write_bytes(base64.b64decode({encoded!r}))
    (root / "profile_harness.py").write_bytes(base64.b64decode({diagnostic!r}))
    sys.path.insert(0, directory)
    os.chdir(directory)
    runpy.run_path(str(root / "profile_harness.py"), run_name="__main__")
"""
    if len(source.encode()) > LIMIT:
        raise ValueError("Packaged candidate and harness exceed 1 MiB")
    return source, hashlib.sha256(candidate).hexdigest()
