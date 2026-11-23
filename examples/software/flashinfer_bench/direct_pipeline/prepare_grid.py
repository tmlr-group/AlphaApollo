"""Prepare nine independent chains; never start a model or allocate a GPU."""

import argparse
import json
from pathlib import Path

from direct_config import validate

TASKS = ("fused_add_rmsnorm_h2048", "gemm_n128_k2048", "gqa_paged_decode_h32_kv8_d128_ps1")
TIMING = {"warmup_runs": 3, "iterations": 100, "num_trials": 5}


def prepare(config, output, *, custom_gemm=False):
    validate(config)
    if "numerical_protocol" in config:
        raise ValueError("Use custom_gemm to restrict the override to GEMM chains")
    if config["rounds"] != 10 or config["timing_protocol"] != TIMING:
        raise ValueError("This recipe requires ten rounds and explicit 3/100/5 timing")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    chains = []
    for task in TASKS:
        for seed in range(3):
            name = f"{task}-s{seed}"
            folder = output / name
            folder.mkdir()
            path = folder / "config.json"
            chain_config = dict(config, seed=seed)
            if custom_gemm and task == "gemm_n128_k2048":
                chain_config["numerical_protocol"] = {
                    "atol": 0.0625,
                    "rtol": 0.01,
                    "required_matched_ratio": 1.0,
                }
            path.write_text(json.dumps(chain_config, indent=2))
            chains.append(
                {"task_id": task, "seed": seed, "config": str(path), "output": str(folder / "run")}
            )
    (output / "chains.json").write_text(json.dumps(chains, indent=2))
    return chains


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--custom-gemm", action="store_true")
    args = parser.parse_args()
    prepare(json.loads(args.config.read_text()), args.output, custom_gemm=args.custom_gemm)
