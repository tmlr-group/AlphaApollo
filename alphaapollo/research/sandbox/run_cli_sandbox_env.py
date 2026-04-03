"""Standalone test runner for CLISandboxEnv.

Starts a real Docker container, runs a preset sequence of commands,
prints each result in a clear format, then exercises get_state() and reset().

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

IMAGE_NAME = "python:3.11-slim"
INSTANCE_ID = "smoke-test-001"
COMMANDS = [
    "echo 'Hello from CLISandboxEnv'",
    "ls /",
    "pwd",
    "python3 --version",
    "cat /etc/os-release | head -3",
]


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

    print("\n" + "=" * 60)
    print("✓ CLISandboxEnv test runner PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
