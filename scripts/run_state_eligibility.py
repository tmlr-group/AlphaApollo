"""Generate the formal STATE x PerturbHD eligibility matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from alphadiana.data_preprocess.bio.perturbhd import (
    load_perturbhd_dataset_config,
    load_perturbhd_tasks,
)

from alphaapollo.domains.bio.runtime.state_eligibility import (
    build_state_eligibility_report,
    load_reviewed_state_models,
    write_state_eligibility_report,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_BINDINGS_ROOT = _REPOSITORY_ROOT / "alphaapollo/configs/domains/bio/state/models"
_REPORT_NAME = "state-eligibility-report.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build one complete eight-model x twelve-unit STATE eligibility report. "
            "The command refuses every non-Ready PerturbHD freeze."
        )
    )
    parser.add_argument("--dataset-config", type=Path, required=True)
    parser.add_argument("--bindings-root", type=Path, default=_DEFAULT_BINDINGS_ROOT)
    parser.add_argument("--mapping-root", type=Path)
    parser.add_argument(
        "--review-inventory",
        type=Path,
        help="reviewed phenotype projection and per-artifact license evidence",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def run(args: argparse.Namespace) -> Path:
    config = load_perturbhd_dataset_config(args.dataset_config)
    tasks = load_perturbhd_tasks(config)
    model_kwargs = {"mapping_root": args.mapping_root}
    if args.review_inventory is not None:
        model_kwargs["review_inventory_path"] = args.review_inventory
    models = load_reviewed_state_models(args.bindings_root, **model_kwargs)
    report = build_state_eligibility_report(models, tasks)
    destination = args.output_dir / _REPORT_NAME
    write_state_eligibility_report(report, destination)
    print(
        json.dumps(
            {
                "report": str(destination),
                "report_digest": report.digest,
                "rows": len(report.rows),
                "summary": report.summary.model_dump(mode="json"),
            },
            sort_keys=True,
        )
    )
    return destination


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        run(args)
    except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
        print(f"STATE eligibility generation refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
