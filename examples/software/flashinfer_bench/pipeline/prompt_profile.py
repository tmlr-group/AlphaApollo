"""Explicit official-baseline prompt adaptation for the A100 experiment."""

import json

from alphaapollo.prompts import prompt_resource

PROFILE = "official-baseline-pi-3x100x5-v1"
TIMING = {"warmup_runs": 3, "iterations": 100, "num_trials": 5}


def validate_history_window(config, *, fresh_sessions=True):
    """Bounded memory is a new opt-in experiment, not a change to legacy runs."""
    if "history_window" not in config:
        return
    window = config["history_window"]
    if type(window) is not int or window < 1:
        raise ValueError("history_window must be a positive integer")
    if config.get("prompt_profile") != PROFILE or not fresh_sessions:
        raise ValueError("history_window requires the official prompt profile and fresh sessions")


def history_indices(config, records):
    """Keep recent failures for repair and the best correct source as an anchor.

    This selects prompt context only. Every attempt is still generated, scored
    and retained, including unchanged source. It never reuses a measurement.
    """
    window = config.get("history_window")
    if window is None:
        return list(range(len(records)))
    indices = set(range(max(0, len(records) - window), len(records)))
    correct = [
        i
        for i, r in enumerate(records)
        if r["official_valid"] is True and r["feedback"]["all_workloads_correct"] is True
    ]
    if correct:
        # max retains the earliest correct candidate on a tie, as selection does.
        indices.add(max(correct, key=lambda i: records[i]["search_reward"]))
    return sorted(indices)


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
    name = "proposer" if number == 1 else "tuner"
    resource = prompt_resource(f"domains.software.flashinfer_bench.official.{name}", suffix=".txt")
    return resource.read_text(encoding="utf-8").format(**params)
