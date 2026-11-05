"""Evaluate one candidate through the registered Circle Packing Environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alphaapollo.tool_execution.environments import EnvironmentContext, create_environment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--image",
        default="alphaapollo-circle-packing:py311",
        help="prebuilt no-network candidate image",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    program = args.candidate.read_text(encoding="utf-8")
    environment = create_environment(
        "circle_packing",
        sandbox_image=args.image,
        timeout_s=args.timeout,
    )
    try:
        init = environment.init(
            EnvironmentContext(
                session_id="circle-packing-example",
                actor="solver",
                environment_config={"execution_mode": "isolated"},
            )
        )
        print(init.observation)
        transition = environment.step(f"<program>\n{program}\n</program>")
        print(json.dumps(transition.to_legacy_output(), indent=2, sort_keys=True))
    finally:
        environment.close()


if __name__ == "__main__":
    main()
