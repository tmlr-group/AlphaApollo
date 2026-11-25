"""Experiment-local allocator hygiene at workload/process boundaries only.

Reference/candidate code, official timing, inputs, trials, tolerances and statuses
are unchanged. Never call this inside a timed kernel invocation.
"""

import gc
import json
import time
from pathlib import Path

import torch
from flashinfer_bench.bench.runner.isolated_runner import SubprocessWorker


def release_cache(worker, stage):
    torch.cuda.synchronize(worker._device)
    before = {
        "allocated": torch.cuda.memory_allocated(worker._device),
        "reserved": torch.cuda.memory_reserved(worker._device),
    }
    gc.collect()
    with torch.cuda.device(worker._device):
        torch.cuda.empty_cache()
    after = {
        "allocated": torch.cuda.memory_allocated(worker._device),
        "reserved": torch.cuda.memory_reserved(worker._device),
    }
    with Path("/output/allocator-boundaries.jsonl").open("a") as f:
        f.write(
            json.dumps({"time": time.time(), "stage": stage, "before": before, "after": after})
            + "\n"
        )


def install():
    if getattr(SubprocessWorker, "_allocator_hygiene_installed", False):
        return
    original_ref = SubprocessWorker.run_ref
    original_release = SubprocessWorker.release

    def run_ref(self, *a, **k):
        handle = original_ref(self, *a, **k)
        release_cache(self, "baseline_ready_before_candidate_spawn")
        return handle

    def release(self, *a, **k):
        result = original_release(self, *a, **k)
        release_cache(self, "after_workload_release")
        return result

    SubprocessWorker.run_ref = run_ref
    SubprocessWorker.release = release
    SubprocessWorker._allocator_hygiene_installed = True
