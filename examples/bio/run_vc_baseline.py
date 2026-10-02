#!/usr/bin/env python3
"""Run the deterministic VC-Ridge Apollo-Bio gene-discovery baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphaapollo.data_preprocess.bio import GeneDiscoveryInputs  # noqa: E402
from examples.bio.vc_baseline import run_vc_baseline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-model-dir", type=Path, required=True)
    parser.add_argument("--perturbhd-parquet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--state-cli",
        type=Path,
        default=Path("state"),
        help="compatibility identity; STATE executes from the pinned sandbox image",
    )
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    result = run_vc_baseline(
        GeneDiscoveryInputs(
            state_model_dir=args.state_model_dir,
            perturbhd_parquet=args.perturbhd_parquet,
            run_dir=args.out,
            state_cli=args.state_cli,
            gpu=args.gpu,
        )
    )
    print(result)


if __name__ == "__main__":
    main()
