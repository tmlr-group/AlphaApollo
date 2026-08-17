"""Launch the Apollo-Bio Workbench against a runs directory.

    python scripts/run_bio_ui.py --runs runs/bio

It shows the runs already on disk; it does not start one. Point it at whatever
directory ``run_bio_loop.py --out`` or ``run_bio_gene_demo.py --out`` wrote to,
including a scratch tree of several runs -- every ``summary.json`` or
``demo_run.json`` underneath is found.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaapollo.workflows.bio.ui.app import serve  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/bio"))
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="loopback by default; the pages carry local data and checkpoint paths",
    )
    args = parser.parse_args()

    if not args.runs.is_dir():
        raise SystemExit(f"no runs directory at {args.runs}")
    serve(args.runs, port=args.port, host=args.host)


if __name__ == "__main__":
    main()
