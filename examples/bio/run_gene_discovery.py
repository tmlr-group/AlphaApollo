#!/usr/bin/env python3
"""Run the real five-round STATE-only Apollo-Bio gene-discovery demo."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphaapollo.data_preprocess.bio import GeneDiscoveryInputs
from alphaapollo.workflows.bio.gene_discovery import run_gene_discovery


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-model-dir", type=Path, required=True)
    parser.add_argument("--perturbhd-parquet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--state-cli", type=Path, default=Path("state"))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--model", default="gpt-5.4")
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
    )
    print(result)


if __name__ == "__main__":
    main()
