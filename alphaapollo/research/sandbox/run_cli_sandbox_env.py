"""Standalone test runner for CLISandboxEnv.

Starts a real Docker container, runs a preset sequence of commands,
prints each result in a clear format, then exercises get_state() and reset().

CLISandboxEnv is a general-purpose Docker bash sandbox — you can swap
IMAGE_NAME for any Docker image to test different environments:

  IMAGE_NAME = "ubuntu:22.04"          # bare Ubuntu shell
  IMAGE_NAME = "node:20-slim"          # Node.js environment
  IMAGE_NAME = "golang:1.22-bookworm"  # Go toolchain
  IMAGE_NAME = "my-custom-bench:latest" # any custom benchmark image

Similarly, COMMANDS can be replaced with whatever sequence your benchmark
requires. After the command sequence you can add a check_cmd-based
evaluation (see comment block below main()).

Prerequisites:
  - Docker daemon running (verify with: docker info)
  - pip install docker
  - docker pull python:3.11-slim
  - pip install -e ".[research]"

Usage:
  python alphaapollo/research/sandbox/run_cli_sandbox_env.py
"""
from __future__ import annotations

import sys

# IMAGE_NAME: swap for any Docker image to test a different environment.
# Examples:
#   "ubuntu:22.04"           — bare Ubuntu shell
#   "node:20-slim"           — Node.js environment
#   "golang:1.22-bookworm"   — Go toolchain
#   "my-custom-bench:latest" — a custom benchmark image
IMAGE_NAME = "python:3.11-slim"
INSTANCE_ID = "smoke-test-001"

# COMMANDS: replace with the command sequence your benchmark requires.
# Each entry is a bash string executed inside the container.
COMMANDS = [
    "echo 'Hello from CLISandboxEnv'",
    "ls /",
    "pwd",
    "python3 --version",
    "cat /etc/os-release | head -3",
]

# CHECK_CMD: optional shell command to evaluate task success after the
# command sequence. The command should exit 0 on success, non-zero on failure.
# Example (check that a file was created):
#   CHECK_CMD = "[ -f /workspace/output.txt ] && grep -q 'DONE' /workspace/output.txt"
# Set to None to skip the check step.
CHECK_CMD = None  # type: ignore[assignment]


def main() -> None:
    # Check Docker daemon is reachable
    try:
        import docker as docker_lib
        docker_lib.from_env().ping()
    except Exception as exc:
        print(f"ERROR: Docker daemon not running or not reachable: {exc}")
        print("Please start Docker Desktop (or Docker daemon) and try again.")
        sys.exit(1)

    from alphaapollo.research.sandbox.cli_sandbox_env import CLISandboxEnv

    print("=" * 60)
    print("CLISandboxEnv Test Runner")
    print(f"  image:       {IMAGE_NAME}")
    print(f"  instance_id: {INSTANCE_ID}")
    print(f"  commands:    {len(COMMANDS)}")
    print("=" * 60)

    with CLISandboxEnv(image_name=IMAGE_NAME, instance_id=INSTANCE_ID) as env:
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
            print(f"  fs_diff   : created={result.fs_diff.created}, deleted={result.fs_diff.deleted}, modified_files={list(result.fs_diff.modified.keys())}")

        # --- Exercise get_state() ---
        print("\n--- get_state() ---")
        state = env.get_state()
        print(f"  cwd                  : {state.cwd}")
        print(f"  working_dir_contents :\n{state.working_dir_contents[:400]}")

        # --- Exercise reset() ---
        print("\n--- reset() ---")
        env.reset()
        print("  reset complete (cwd reset to /)")

        # --- Optional check_cmd evaluation ---
        # If CHECK_CMD is set, run it to evaluate task success.
        # Exit code 0 means solved; anything else means unsolved.
        if CHECK_CMD is not None:
            print("\n--- check_cmd evaluation ---")
            check_result = env.execute(CHECK_CMD)
            solved = check_result.exit_code == 0
            print(f"  check_cmd : {CHECK_CMD}")
            print(f"  exit_code : {check_result.exit_code}")
            print(f"  solved    : {solved}")

    print("\n" + "=" * 60)
    print("✓ CLISandboxEnv test runner PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
