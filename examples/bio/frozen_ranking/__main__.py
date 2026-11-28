"""Launch or grade the frozen K562 ranking workflow."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--validate-config", action="store_true", help="check public bindings and the Pi profile"
    )
    mode.add_argument("--predict-only", action="store_true", help="seal predictions (default)")
    mode.add_argument("--grade-only", action="store_true", help="grade a previously sealed run")
    args = parser.parse_args(argv)
    path = args.config.resolve()
    config = load_config(path)
    output = (path.parent / Path(config.output_directory).expanduser()).resolve()
    if args.grade_only:
        from .grading import grade

        report, exported = grade(config, path.parent, output)
        print(report)
        if exported is not None:
            print(exported)
        return 0

    from examples.bio.pi_backend import pi_network_environment
    from examples.bio.pi_profile import load_pi_profile

    from .evidence import prepare

    environment = None if args.validate_config else pi_network_environment()
    profile = load_pi_profile(
        path.parent / Path(config.runtime.pi_settings).expanduser(),
        path.parent / Path(config.runtime.pi_models).expanduser(),
        config.runtime.model,
        environment=environment,
    )
    splits = prepare(config, path.parent)
    if environment is None:
        if config.subset is None:
            print("Validated the frozen ranking bindings for all three K562 splits.")
        else:
            episodes = sum(len(bank.hallmarks) for bank in splits.values())
            print(
                f"Validated the frozen ranking SUBSET bindings: {', '.join(splits)}, "
                f"{episodes} episode(s); this is not the full 150-task benchmark."
            )
        return 0

    from .runtime import run

    print(run(config, output, splits, profile, environment))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
