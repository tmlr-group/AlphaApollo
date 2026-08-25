#!/usr/bin/env python3
"""Run the real five-round STATE-only Apollo-Bio gene-discovery demo."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphaapollo.data_preprocess.bio import GeneDiscoveryInputs
from examples.bio.gene_discovery import (
    DEFAULT_MODEL,
    DEFAULT_ROUNDS,
    DEFAULT_THINKING,
    run_gene_discovery,
)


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
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--thinking", default=DEFAULT_THINKING)
    args = parser.parse_args()
    result = run_gene_discovery(
        GeneDiscoveryInputs(
            state_model_dir=args.state_model_dir,
            perturbhd_parquet=args.perturbhd_parquet,
            run_dir=args.out,
            state_cli=args.state_cli,
            gpu=args.gpu,
        ),
        rounds=args.rounds,
        model=args.model,
        thinking=args.thinking,
    )
    print(result)


if __name__ == "__main__":
    main()
