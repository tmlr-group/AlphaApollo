"""Serve the bundled AlphaApollo BIO, VLA, and MATH demos.

Run from the repository root with ``python demo/serve.py``. Optional paths let
reviewers substitute newer recorded bundles without changing the UI.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from demo.ui.app import serve  # noqa: E402

DEMO_ROOT = Path(__file__).resolve().parent
BUNDLES = DEMO_ROOT / "bundles"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bio-runs", type=Path, default=BUNDLES / "bio")
    parser.add_argument("--vla-bundle", type=Path, default=BUNDLES / "vla" / "exp002")
    parser.add_argument(
        "--math-data", type=Path, default=BUNDLES / "math" / "steiner-scale" / "run-data.js"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    args = parser.parse_args()

    if not args.bio_runs.is_dir():
        raise SystemExit(f"no BIO demo runs at {args.bio_runs}")
    if not (args.vla_bundle / "manifest.json").is_file():
        raise SystemExit(f"no VLA demo manifest at {args.vla_bundle}")
    if not args.math_data.is_file():
        raise SystemExit(f"no MATH replay at {args.math_data}")
    serve(
        args.bio_runs,
        host=args.host,
        port=args.port,
        vla_bundle=args.vla_bundle,
        math_data=args.math_data,
    )


if __name__ == "__main__":
    main()
