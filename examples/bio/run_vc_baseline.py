#!/usr/bin/env python3
"""Run the deterministic VC-Ridge Apollo-Bio gene-discovery baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphaapollo.data_preprocess.bio import (  # noqa: E402
    DATASET_ID,
    DEFAULT_STATE_MODEL_BINDING,
    GeneDiscoveryInputs,
)
from examples.bio.vc_baseline import run_vc_baseline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-model-dir", type=Path, required=True)
    parser.add_argument("--state-model-binding", type=Path, default=DEFAULT_STATE_MODEL_BINDING)
    parser.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument("--perturbhd-parquet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--state-cli",
        type=Path,
        default=Path("state"),
        help="compatibility identity; STATE executes from the pinned sandbox image",
    )
    parser.add_argument("--candidate-scope", choices=["model_test", "all_supported"], default=None)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    result = run_vc_baseline(
        GeneDiscoveryInputs(
            state_model_dir=args.state_model_dir,
            perturbhd_parquet=args.perturbhd_parquet,
            run_dir=args.out,
            dataset_id=args.dataset_id,
            state_model_binding=args.state_model_binding,
            state_cli=args.state_cli,
            candidate_scope=args.candidate_scope or "model_test",
            gpu=args.gpu,
        )
    )
    print(result)


if __name__ == "__main__":
    main()
