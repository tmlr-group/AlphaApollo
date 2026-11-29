"""Run one FlashInfer chain with Direct, Diana Pi, or Apollo+Pi."""

import argparse
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flashinfer_bench.pipeline import run_chain


def read_config(path):
    from alphaapollo.workflows.config import compose_config_mapping

    config = compose_config_mapping(path)
    if "backend" in config:
        if "agent" in config and config["agent"] != config["backend"]:
            raise ValueError("backend and agent disagree")
        config["agent"] = config.pop("backend")
    if not isinstance(config, dict) or config.get("agent") not in {"direct", "pi", "apollo"}:
        raise ValueError("Choose agent: direct, pi, or apollo")
    if not isinstance(config.get("settings"), dict):
        raise ValueError("settings must contain the native backend configuration")
    return config


def execute(config, task, output):
    if "workflow" in config and config["agent"] != "apollo":
        raise ValueError("Only the Apollo backend accepts an Apollo workflow")
    native = copy.deepcopy(config["settings"])
    if type(native.get("rounds")) is not int or native["rounds"] < 1:
        raise ValueError("rounds must be a positive integer")
    from flashinfer_bench.pipeline.storage import validate_queue_timeout

    # Fail at load time, not after the first generation.
    validate_queue_timeout(native.get("queue_timeout_s"))
    if config["agent"] == "direct":
        from flashinfer_bench.pipeline.direct import DirectAdapter

        adapter = DirectAdapter(native, task)
    elif config["agent"] == "pi":
        from flashinfer_bench.pipeline.pi import PiAdapter

        adapter = PiAdapter(native, SimpleNamespace(**task))
    else:
        from flashinfer_bench.pipeline.apollo import ApolloAdapter

        adapter = ApolloAdapter(native, SimpleNamespace(**task))
    if "workflow" in config:
        from flashinfer_bench.workflow.native import run

        return run(adapter, output, config["workflow"])
    return run_chain(adapter, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--deployment", type=Path, help="JSON native settings overriding the template"
    )
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    if args.deployment:
        config["settings"].update(json.loads(args.deployment.read_text()))
    execute(config, json.loads(args.task.read_text()), args.output)


if __name__ == "__main__":
    main()
