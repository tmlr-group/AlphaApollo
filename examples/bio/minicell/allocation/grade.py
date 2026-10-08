"""Audit complete Mini_Cell evidence, then invoke the pinned isolated TEST grader."""

import argparse
import json
from pathlib import Path
from typing import Literal

from .config import Strict
from .runtime import bootstrap, verify_scripts
from .yaml_config import bind_environment, load_yaml


class Grading(Strict):
    version: Literal[1]
    checkout: str
    run_root: str
    truth: str
    evaluator: str
    output_root: str


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=("main", "ablation"))
    args = parser.parse_args()
    spec = Grading.model_validate(bind_environment(load_yaml(args.config)))
    bootstrap(spec.checkout)
    from examples.bio.minicell.allocation.config import Config, read
    from examples.bio.minicell.allocation.report import grade
    from examples.bio.minicell.assets import sha

    root = Path(spec.run_root).resolve()
    verify_scripts(read(root / "recipe.lock.json"))
    output = Path(spec.output_root).resolve() / args.stage
    if output.is_relative_to(root) or any(
        Path(p).resolve().is_relative_to(root) for p in (spec.truth, spec.evaluator)
    ):
        raise ValueError(
            "TEST labels and grading outputs must stay outside the controller run root"
        )
    cfg = Config.model_validate(load_yaml(root / "resolved-run.yaml"))
    ready = read(root / "ready.json")
    if (
        cfg.identity() != ready["config_sha256"]
        or sha(root / "resolved-run.yaml") != ready["resolved_yaml_sha256"]
    ):
        raise ValueError("frozen runtime YAML changed")
    collection = root / args.stage / "collection.json"
    result = grade(cfg, collection, spec.evaluator, spec.truth, output)
    print(
        json.dumps(
            {"status": "graded", "output": str(output), "complete_tasks": result["complete_tasks"]}
        )
    )


if __name__ == "__main__":
    main()
