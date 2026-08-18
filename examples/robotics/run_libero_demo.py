"""Run a packaged robotics demo config through the normal Workflow CLI.

The only thing added here is resolving the demo config path relative to this
file, so the demo can be started from any directory. Every other argument is
forwarded unchanged to ``python -m alphaapollo.workflows.main``, which owns the
run CLI (``--set``, ``--workdir``, ``--no-resume``, ``--quiet``, ``--shard``,
``--reverse``). Pass ``--config`` to run the RoboCasa demo instead.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("configs") / "libero_demo.yaml",
        help="demo config to run (default: the LIBERO demo)",
    )
    args, forwarded = parser.parse_known_args(argv)
    command = [
        sys.executable,
        "-m",
        "alphaapollo.workflows.main",
        "--config",
        str(args.config.resolve()),
        *forwarded,
    ]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
