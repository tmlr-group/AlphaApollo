"""Standalone test runner for TerminalBenchEnv.

Starts a TerminalBenchEnv session using a minimal mock task,
runs a preset sequence of commands, prints each result clearly,
then exercises get_state(), check_solved(), and reset().

Prerequisites:
  - pip install terminal-bench
  - Docker daemon running (TerminalBench manages containers internally)
  - pip install -e ".[research]"

Usage:
  python alphaapollo/research/sandbox/run_terminalbench_env.py
"""
from __future__ import annotations

import sys
import tempfile
from types import SimpleNamespace

COMMANDS = [
    "echo 'Hello from TerminalBenchEnv'",
    "ls /",
    "pwd",
    "uname -a",
]


def _check_terminal_bench() -> None:
    """Verify terminal-bench is installed; exit with friendly message if not."""
    try:
        import terminal_bench  # noqa: F401
    except ImportError:
        print("ERROR: terminal-bench is not installed.")
        print("Please install it with: pip install terminal-bench")
        print("Then re-run this script.")
        sys.exit(1)


def _make_mock_task(task_dir: str) -> SimpleNamespace:
    """Create a minimal mock task object accepted by TerminalBenchEnv._start_session()."""
    return SimpleNamespace(
        task_id="smoke-test-tb-001",
        task_dir=task_dir,
        description="Standalone smoke test task",
    )


def main() -> None:
    _check_terminal_bench()

    from alphaapollo.research.sandbox.terminalbench_env import TerminalBenchEnv

    # Use a temporary directory as task_dir so _start_session() doesn't raise
    with tempfile.TemporaryDirectory(prefix="terminalbench_smoke_") as tmpdir:
        mock_task = _make_mock_task(tmpdir)

        print("=" * 60)
        print("TerminalBenchEnv Test Runner")
        print(f"  task_id  : {mock_task.task_id}")
        print(f"  task_dir : {mock_task.task_dir}")
        print(f"  commands : {len(COMMANDS)}")
        print("=" * 60)

        try:
            with TerminalBenchEnv(task=mock_task) as env:
                # --- Run preset command sequence ---
                for i, cmd in enumerate(COMMANDS, 1):
                    print(f"\n[{i}/{len(COMMANDS)}] $ {cmd}")
                    result = env.execute(cmd)
                    print(f"  exit_code : {result.exit_code}")
                    stdout_preview = result.stdout.strip()[:300]
                    if stdout_preview:
                        print(f"  stdout    : {stdout_preview}")
                    if result.stderr.strip():
                        print(f"  stderr    : {result.stderr.strip()[:200]}")

                # --- Exercise get_state() ---
                print("\n--- get_state() ---")
                state = env.get_state()
                print(f"  cwd                  : {state.cwd}")
                print(f"  working_dir_contents :\n{state.working_dir_contents[:400]}")

                # --- Exercise check_solved() ---
                print("\n--- check_solved() ---")
                solved = env.check_solved()
                print(f"  is_solved : {solved}  (expected False for smoke test)")

                # --- Exercise reset() ---
                print("\n--- reset() ---")
                env.reset()
                print("  reset complete")

        except Exception as exc:
            print(f"\nERROR: TerminalBenchEnv failed to start or run: {exc}")
            print("Possible causes:")
            print("  - Docker daemon not running (TerminalBench uses docker-compose internally)")
            print("  - terminal-bench version incompatibility (check: pip show terminal-bench)")
            print("  - terminal_bench.terminal.terminal.Terminal import path changed")
            sys.exit(1)

    print("\n" + "=" * 60)
    print("✓ TerminalBenchEnv test runner PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
