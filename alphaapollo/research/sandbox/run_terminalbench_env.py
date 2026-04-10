"""Standalone test runner for TerminalBenchEnv.

Two modes:

  --check-only (default when no task directory is provided)
      Verifies that terminal-bench is installed and TerminalBenchEnv
      can be imported.  No Docker or task data required.

  --task-dir <path>
      Full end-to-end smoke test against a real TerminalBench task
      directory (must contain docker-compose.yaml).  Runs a preset
      command sequence and exercises get_state(), check_solved(),
      and reset().

Prerequisites:
  - pip install terminal-bench
  - pip install -e ".[research]"
  - Docker daemon running (required for --task-dir mode only)

Usage:
  # Import / install check only
  python alphaapollo/research/sandbox/run_terminalbench_env.py --check-only

  # Full end-to-end test with a real task directory
  python alphaapollo/research/sandbox/run_terminalbench_env.py --task-dir /path/to/tb_task
"""
from __future__ import annotations

import argparse
import sys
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
    """Create a minimal mock task object accepted by TerminalBenchEnv."""
    return SimpleNamespace(
        task_id="smoke-test-tb-001",
        task_dir=task_dir,
        description="Standalone smoke test task",
    )


def run_check_only() -> None:
    """Verify imports only — no Docker or task data required."""
    _check_terminal_bench()

    print("=" * 60)
    print("TerminalBenchEnv — import check")
    print("=" * 60)

    try:
        from alphaapollo.research.sandbox.terminalbench_env import TerminalBenchEnv  # noqa: F401

        print("  terminal-bench installed    : ✓")
        print("  TerminalBenchEnv importable : ✓")
    except Exception as exc:
        print(f"  ERROR: could not import TerminalBenchEnv: {exc}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("✓ TerminalBenchEnv check-only PASSED")
    print("=" * 60)
    print()
    print("To run the full end-to-end test you need a real TerminalBench")
    print("task directory (containing docker-compose.yaml):")
    print()
    print("  python -m terminal_bench.cli download \\")
    print("      --name terminal-bench --version latest")
    print("  python alphaapollo/research/sandbox/run_terminalbench_env.py \\")
    print("      --task-dir /path/to/task_dir")


def run_full(task_dir: str) -> None:
    """Full end-to-end smoke test against a real task directory."""
    _check_terminal_bench()

    from alphaapollo.research.sandbox.terminalbench_env import TerminalBenchEnv

    mock_task = _make_mock_task(task_dir)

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

    except FileNotFoundError as exc:
        print(f"\nERROR: {exc}")
        print()
        print("TerminalBenchEnv requires a real task directory with docker-compose.yaml.")
        print("Download a TerminalBench dataset first:")
        print()
        print("  python -m terminal_bench.cli download \\")
        print("      --name terminal-bench --version latest")
        print("  python alphaapollo/research/sandbox/run_terminalbench_env.py \\")
        print("      --task-dir /path/to/task_dir")
        sys.exit(1)
    except Exception as exc:
        print(f"\nERROR: TerminalBenchEnv failed to start or run: {exc}")
        print("Possible causes:")
        print("  - Docker daemon not running (TerminalBench uses docker-compose internally)")
        print("  - terminal-bench version incompatibility (check: pip show terminal-bench)")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("✓ TerminalBenchEnv test runner PASSED")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone test runner for TerminalBenchEnv")
    parser.add_argument("--check-only", action="store_true", help="Only verify imports, no Docker or task data needed")
    parser.add_argument("--task-dir", metavar="PATH", help="Path to a real TerminalBench task directory (must contain docker-compose.yaml)")
    args = parser.parse_args()

    if args.check_only or args.task_dir is None:
        run_check_only()
    else:
        run_full(args.task_dir)


if __name__ == "__main__":
    main()
