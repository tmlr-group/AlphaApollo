"""Launch or grade the frozen K562 ranking workflow."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .evidence import prepare
from .grading import grade, validate_evaluation
from .runtime import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--validate-config", action="store_true", help="check input bindings without running Pi"
    )
    mode.add_argument("--grade-only", action="store_true", help="grade a previously sealed run")
    args = parser.parse_args(argv)
    path = args.config.resolve()
    config = load_config(path)
    output = (path.parent / Path(config.output_directory).expanduser()).resolve()
    if not args.grade_only:
        validate_evaluation(config.evaluation, path.parent)
        splits = prepare(config, path.parent)
        if args.validate_config:
            print("Validated the frozen ranking bindings for all three K562 splits.")
            return 0
        run(config, output, splits)
    report, exported = grade(config, path.parent, output)
    print(report)
    if exported is not None:
        print(exported)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
