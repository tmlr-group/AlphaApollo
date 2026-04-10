"""Standalone test runner for PinchBenchEnv.

Two modes:

  --check-only (default when no --task-id is provided)
      Verifies that PinchBenchEnv and PinchBenchLoader can be imported.
      No PinchBench installation or network required.

  --task-id <id>
      Full end-to-end test for a specific PinchBench task.
      Requires: cloned PinchBench repository (--pinchbench-dir).

Prerequisites:
  - pip install -e ".[research]"
  - git clone https://github.com/pinchbench/skill (for --task-id mode only)

Usage:
  # Import check only
  python alphaapollo/research/sandbox/run_pinchbench_env.py --check-only

  # Full end-to-end test with a specific task
  python alphaapollo/research/sandbox/run_pinchbench_env.py \\
      --task-id task_01_calendar \\
      --pinchbench-dir /path/to/pinchbench/skill \\
      --model openrouter/anthropic/claude-sonnet-4
"""
from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace

COMMANDS = [
    "echo 'Hello from PinchBenchEnv'",
    "ls /",
    "pwd",
    "uname -a",
]


def run_check_only() -> None:
    """Verify imports only — no PinchBench installation required."""
    print("=" * 60)
    print("PinchBenchEnv — import check")
    print("=" * 60)

    try:
        from alphaapollo.research.sandbox.pinchbench_env import PinchBenchEnv  # noqa: F401

        print("  PinchBenchEnv importable      : \u2713")
    except Exception as exc:
        print(f"  ERROR: could not import PinchBenchEnv: {exc}")
        sys.exit(1)

    try:
        from alphaapollo.research.sandbox.benchmarks.pinchbench import PinchBenchLoader  # noqa: F401

        print("  PinchBenchLoader importable   : \u2713")
    except Exception as exc:
        print(f"  ERROR: could not import PinchBenchLoader: {exc}")
        sys.exit(1)

    try:
        from alphaapollo.research.sandbox.benchmarks.pinchbench import PINCHBENCH_TASKS, PinchBenchLoader

        loader = PinchBenchLoader()
        instances = loader.load()
        print(f"  Task catalog loaded           : \u2713 ({len(instances)} tasks)")
        assert len(instances) == len(PINCHBENCH_TASKS), f"Expected {len(PINCHBENCH_TASKS)} tasks, got {len(instances)}"
    except Exception as exc:
        print(f"  ERROR: could not load task catalog: {exc}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("\u2713 PinchBenchEnv check-only PASSED")
    print("=" * 60)
    print()
    print("To run the full end-to-end test you need a cloned PinchBench repo:")
    print()
    print("  git clone https://github.com/pinchbench/skill /tmp/pinchbench")
    print("  python alphaapollo/research/sandbox/run_pinchbench_env.py \\")
    print("      --task-id task_01_calendar \\")
    print("      --pinchbench-dir /tmp/pinchbench \\")
    print("      --model openrouter/anthropic/claude-sonnet-4")


def run_full(task_id: str, pinchbench_dir: str, model: str | None) -> None:
    """Full end-to-end smoke test for a specific PinchBench task."""
    from alphaapollo.research.sandbox.pinchbench_env import PinchBenchEnv

    mock_task = SimpleNamespace(
        task_id=task_id,
        description=f"PinchBench task: {task_id}",
    )

    print("=" * 60)
    print("PinchBenchEnv Test Runner")
    print(f"  task_id       : {task_id}")
    print(f"  pinchbench_dir: {pinchbench_dir}")
    print(f"  model         : {model or '(none)'}")
    print(f"  commands      : {len(COMMANDS)}")
    print("=" * 60)

    try:
        with PinchBenchEnv(task=mock_task, pinchbench_dir=pinchbench_dir, model=model) as env:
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
            print(f"  is_solved : {solved}  (expected False for smoke test without agent)")

            # --- Exercise reset() ---
            print("\n--- reset() ---")
            env.reset()
            print("  reset complete")

    except FileNotFoundError as exc:
        print(f"\nERROR: {exc}")
        print()
        print("PinchBenchEnv requires the PinchBench repository.")
        print("Clone it first:")
        print()
        print("  git clone https://github.com/pinchbench/skill /tmp/pinchbench")
        print("  python alphaapollo/research/sandbox/run_pinchbench_env.py \\")
        print("      --task-id task_01_calendar \\")
        print("      --pinchbench-dir /tmp/pinchbench")
        sys.exit(1)
    except Exception as exc:
        print(f"\nERROR: PinchBenchEnv failed: {exc}")
        print("Possible causes:")
        print("  - PinchBench repo missing or incomplete")
        print("  - scripts/run.sh not found or not executable")
        print("  - Python 3.10+ and uv required for PinchBench execution")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("\u2713 PinchBenchEnv test runner PASSED")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone test runner for PinchBenchEnv")
    parser.add_argument("--check-only", action="store_true", help="Only verify imports, no PinchBench installation needed")
    parser.add_argument("--task-id", metavar="ID", help="PinchBench task ID to run (e.g., task_01_calendar)")
    parser.add_argument("--pinchbench-dir", metavar="PATH", help="Path to cloned PinchBench repo (pinchbench/skill)")
    parser.add_argument("--model", metavar="MODEL", help="Model identifier for run.sh (e.g., openrouter/anthropic/claude-sonnet-4)")
    args = parser.parse_args()

    if args.check_only or args.task_id is None:
        run_check_only()
    else:
        if args.pinchbench_dir is None:
            print("ERROR: --pinchbench-dir is required for full mode.")
            print("Usage: python run_pinchbench_env.py --task-id <id> --pinchbench-dir <path>")
            sys.exit(1)
        run_full(args.task_id, args.pinchbench_dir, args.model)


if __name__ == "__main__":
    main()
