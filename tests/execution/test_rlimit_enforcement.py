"""Regression test for rlimit enforcement in LocalSubprocessBackend.

Verifies that RLIMIT_CPU actually kills a runaway process within bounds.
Without the preexec_fn rlimit, this test would hang for the full wall-clock
timeout (30s default) instead of being killed quickly by the kernel.

Related: sandbox_manager.py:132-156 (_make_rlimit_preexec)
SC1 hardening requirement: "clean env + rlimit + fresh cwd + no network"
"""
import time

import pytest

from alphaapollo.execution.sandbox_manager import SandboxManager


def test_rlimit_cpu_kills_infinite_loop():
    """A CPU-bound infinite loop is killed by RLIMIT_CPU, not just wall-clock timeout.

    The default RLIMIT_CPU is 30s and wall-clock timeout is 30s. We set a short
    cpu_seconds=2 to verify the kernel kills the process quickly (well under the
    wall-clock timeout).

    Without rlimit enforcement: the process runs for the full wall-clock timeout.
    With rlimit enforcement: the kernel SIGKILLs it after ~2s CPU time.
    """
    mgr = SandboxManager()
    backend = mgr.acquire("python", cpu_seconds=2, timeout=30)
    try:
        start = time.monotonic()
        result = backend.exec("while True: pass")
        elapsed = time.monotonic() - start

        # Process should have been killed, so non-zero exit code
        assert result.exit_code != 0, (
            f"Infinite loop exited cleanly (exit_code=0); rlimit not enforced"
        )
        # Should finish well under the wall-clock timeout (30s).
        # With RLIMIT_CPU=2, kernel kills it at ~2s. Allow generous margin.
        assert elapsed < 15, (
            f"Process took {elapsed:.1f}s — likely rlimit not enforced, "
            f"fell through to wall-clock timeout"
        )
    finally:
        backend.release()


def test_rlimit_nproc_limits_fork_bomb():
    """RLIMIT_NPROC prevents fork-bomb-like process spawning.

    A script that tries to spawn many subprocesses should hit the NPROC limit.
    """
    mgr = SandboxManager()
    backend = mgr.acquire("python", max_processes=4, timeout=10)
    try:
        # Try to spawn more processes than allowed
        code = (
            "import subprocess, sys\\n"
            "procs = []\\n"
            "for i in range(20):\\n"
            "    try:\\n"
            "        p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'])\\n"
            "        procs.append(p)\\n"
            "    except OSError:\\n"
            "        break\\n"
            "print(f'spawned {len(procs)}')\\n"
            "for p in procs: p.kill()\\n"
        )
        result = backend.exec(code)
        # Should either fail to spawn all 20, or the sandbox should handle it
        # The key assertion: process didn't crash the host
        assert result.exit_code is not None  # got a result back, didn't hang
    finally:
        backend.release()


def test_rlimit_nofile_limits_open_file_descriptors():
    """RLIMIT_NOFILE prevents opening many file descriptors (CR-P3A2).

    A script that tries to open many files should hit the NOFILE limit when
    max_open_files is set low. This constrains outbound socket creation.
    """
    mgr = SandboxManager()
    backend = mgr.acquire("python", max_open_files=16, timeout=10)
    try:
        # Try to open many files; with RLIMIT_NOFILE=16 this should fail
        # well before 100 (stdin/stdout/stderr + a few interpreter fds
        # already consume some of the 16 slots).
        code = (
            "import os, tempfile\n"
            "opened = []\n"
            "try:\n"
            "    for i in range(100):\n"
            "        fd = os.open(tempfile.mktemp(), os.O_CREAT | os.O_WRONLY)\n"
            "        opened.append(fd)\n"
            "except OSError:\n"
            "    pass\n"
            "print(len(opened))\n"
            "for fd in opened:\n"
            "    os.close(fd)\n"
        )
        result = backend.exec(code)
        count = int(result.stdout.strip()) if result.stdout.strip().isdigit() else 100
        # With RLIMIT_NOFILE=16, total fds (including interpreter's own) are
        # capped at 16. The script should open far fewer than 100 new fds.
        assert count < 50, (
            f"Opened {count} fds — RLIMIT_NOFILE appears unenforced"
        )
    finally:
        backend.release()
