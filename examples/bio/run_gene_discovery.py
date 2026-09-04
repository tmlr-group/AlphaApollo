#!/usr/bin/env python3
"""Run the real five-round STATE-only Apollo-Bio gene-discovery demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphaapollo.data_preprocess.bio import (
    DATASET_ID,
    DEFAULT_STATE_MODEL_BINDING,
    GeneDiscoveryInputs,
)
from alphaapollo.evolving.memory import MemoryMode
from alphaapollo.evolving.memory_profile import NAMED_PROFILES
from examples.bio.gene_discovery import (
    DEFAULT_MODEL,
    DEFAULT_ROUNDS,
    DEFAULT_THINKING,
    run_gene_discovery,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-model-dir", type=Path, required=True)
    parser.add_argument("--state-model-binding", type=Path, default=DEFAULT_STATE_MODEL_BINDING)
    parser.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument("--perturbhd-parquet", type=Path, required=True)
    parser.add_argument(
        "--precomputed-state-output",
        type=Path,
        help="reuse a real, previously generated STATE output after compatibility validation",
    )
    parser.add_argument(
        "--precomputed-state-evidence",
        type=Path,
        help="reuse a provenance-bound state-tool.json from a completed real STATE run",
    )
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
    parser.add_argument(
        "--memory-mode",
        choices=tuple(mode.value for mode in MemoryMode),
        default=MemoryMode.OFF.value,
    )
    parser.add_argument(
        "--memory-profile",
        choices=tuple(name for name in NAMED_PROFILES if name != "off"),
        default="semantic",
    )
    parser.add_argument(
        "--memory-cross-run",
        action="store_true",
        help="persist verified outcomes across runs; requires --memory-mode persistent",
    )
    parser.add_argument("--memory-backend")
    parser.add_argument(
        "--memory-backend-config",
        type=Path,
        help="provider-specific JSON; required for persistent mode",
    )
    args = parser.parse_args()
    result = run_gene_discovery(
        GeneDiscoveryInputs(
            state_model_dir=args.state_model_dir,
            perturbhd_parquet=args.perturbhd_parquet,
            run_dir=args.out,
            dataset_id=args.dataset_id,
            state_model_binding=args.state_model_binding,
            state_cli=args.state_cli,
            gpu=args.gpu,
        ),
        rounds=args.rounds,
        model=args.model,
        thinking=args.thinking,
        memory_mode=args.memory_mode,
        memory_profile=args.memory_profile,
        memory_cross_run=args.memory_cross_run,
        memory_backend=args.memory_backend,
        memory_backend_config=(
            json.loads(args.memory_backend_config.read_text(encoding="utf-8"))
            if args.memory_backend_config
            else None
        ),
        precomputed_state_output=args.precomputed_state_output,
        precomputed_state_evidence=args.precomputed_state_evidence,
    )
    print(result)


if __name__ == "__main__":
    main()
