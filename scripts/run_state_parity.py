"""Run one receipt-backed STATE native/Apollo parity case (#395)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alphaapollo.common.execution import ArtifactStore, ExecutionContext
from alphaapollo.common.execution.bio.state_binding import load_state_model_binding
from alphaapollo.common.execution.bio.state_parity import run_state_parity


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding", required=True, type=Path)
    parser.add_argument("--source-h5ad", required=True, type=Path)
    parser.add_argument("--frozen-toml", required=True, type=Path)
    parser.add_argument("--config-yaml", required=True, type=Path)
    parser.add_argument(
        "--expected-perturbations",
        required=True,
        type=Path,
        help="JSON array containing the ordered perturbation axis for this parity case",
    )
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    parser.add_argument(
        "--tolerance",
        nargs=2,
        type=float,
        metavar=("RTOL", "ATOL"),
        help="Explicitly permit a documented non-exact comparison; exact is the default.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    tolerance = args.tolerance or (None, None)
    expected_perturbations = json.loads(args.expected_perturbations.read_text(encoding="utf-8"))
    if not isinstance(expected_perturbations, list):
        raise ValueError("--expected-perturbations must contain a JSON array")
    report = run_state_parity(
        binding=load_state_model_binding(args.binding),
        source_h5ad=args.source_h5ad,
        frozen_toml=args.frozen_toml,
        config_yaml=args.config_yaml,
        gpus=(args.gpu,),
        output_dir=output_dir,
        artifact_store=ArtifactStore(output_dir / "artifacts"),
        context=ExecutionContext(session_id="state-parity", timeout_s=args.timeout_s),
        expected_perturbations=tuple(expected_perturbations),
        rtol=tolerance[0],
        atol=tolerance[1],
    )
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.disposition == "Pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
