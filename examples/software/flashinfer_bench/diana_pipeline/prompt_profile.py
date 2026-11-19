"""Explicit official-baseline prompt adaptation for the A100 experiment."""

import json
from pathlib import Path

PROFILE = "official-baseline-pi-3x100x5-v1"
TIMING = {"warmup_runs": 3, "iterations": 100, "num_trials": 5}


def render(config, task, number, history):
    if config.get("prompt_profile") != PROFILE or config.get("timing_protocol") != TIMING:
        raise ValueError("Official prompt profile requires explicit 3/100/5 timing")
    definition = task.metadata["flashinfer"]["definition"]
    params = {
        "definition": json.dumps(definition, indent=2),
        "target_gpu": "NVIDIA A100 PCIe 40GB (SM80)",
        "gpu_name": "A100 PCIe 40GB",
        "gpu_architecture": "Ampere SM80",
        "dtype_str": ", ".join(sorted({v["dtype"] for v in definition["inputs"].values()})),
        "previous_kernels_and_metrics": "\n".join(history),
    }
    name = "proposer.txt" if number == 1 else "tuner.txt"
    return (Path(__file__).parent / "prompts" / name).read_text().format(**params)
