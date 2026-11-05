"""Launch the shared AlphaApollo Workbench against Apollo-Bio runs.

    python examples/bio/run_ui.py --runs runs/bio \
        --vla-bundle /path/to/robotics/viewer \
        --math-data /path/to/run-data.js

It shows the runs already on disk; it does not start one. Point it at whatever
directory ``run_gene_discovery.py --out`` wrote to, including a scratch tree of
several runs -- every ``demo_run.json`` underneath is found.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.basic.replay.ui.app import serve  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/bio"))
    parser.add_argument(
        "--math-data",
        type=Path,
        help="recorded AlphaApollo-Math window.* replay assignment to show after VLA",
    )
    parser.add_argument(
        "--vla-bundle",
        type=Path,
        help="normalized robotics comparison viewer directory containing manifest.json",
    )
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="loopback by default; the pages carry local data and checkpoint paths",
    )
    args = parser.parse_args()

    if not args.runs.is_dir():
        raise SystemExit(f"no runs directory at {args.runs}")
    if args.math_data is not None and not args.math_data.is_file():
        raise SystemExit(f"no Math replay data at {args.math_data}")
    if args.vla_bundle is not None and not (args.vla_bundle / "manifest.json").is_file():
        raise SystemExit(f"no VLA viewer manifest at {args.vla_bundle}")
    serve(
        args.runs,
        port=args.port,
        host=args.host,
        math_data=args.math_data,
        vla_bundle=args.vla_bundle,
    )


if __name__ == "__main__":
    main()
