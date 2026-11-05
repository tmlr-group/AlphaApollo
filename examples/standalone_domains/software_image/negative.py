"""Attempt a real write to the task-owned immutable sibling, without host mounts."""

import errno
from pathlib import Path

sentinel = Path("/sibling-sentinel.txt")
before = sentinel.read_bytes()
try:
    sentinel.write_text("forbidden mutation")
except OSError as exc:
    assert exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS), exc
else:
    raise AssertionError("owned sibling write unexpectedly allowed")
assert sentinel.read_bytes() == before == b"owned negative probe; preserve\n"
print("APOLLO652_REAL_PERMISSION_DENIAL")
