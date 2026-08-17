"""Run the configured LIBERO robotics demo through the normal Workflow CLI."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("configs") / "libero_demo.yaml",
    )
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    command = [
        sys.executable,
        "-m",
        "alphaapollo.workflows.main",
        "--config",
        str(args.config.resolve()),
    ]
    if args.no_resume:
        command.append("--no-resume")
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
