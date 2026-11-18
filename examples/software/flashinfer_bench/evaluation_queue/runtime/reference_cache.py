"""Latency-only cache; writable only in the reference-only preparation sandbox."""

import hashlib
import json
import math
import os
import time
from pathlib import Path

SCHEMA = 1


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def tree_digest(root):
    root = Path(root)
    records = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or ".git" in path.parts:
            continue
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        records.append((str(path.relative_to(root)), h.hexdigest()))
    return digest(records)


def environment():
    import importlib.metadata
    import subprocess

    import torch

    props = torch.cuda.get_device_properties(0)
    if props.name != "NVIDIA A100-PCIE-40GB" or not 39e9 < props.total_memory < 43e9:
        raise RuntimeError("Reference cache requires a full A100 PCIe 40GB")
    return {
        "schema": SCHEMA,
        "gpu": props.name,
        "memory": props.total_memory,
        "capability": list(torch.cuda.get_device_capability(0)),
        # Conservative: timing is reused only on the same physical card.
        "uuid": os.environ["CUDA_VISIBLE_DEVICES"],
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "packages": {
            p: importlib.metadata.version(p)
            for p in ("flashinfer-bench", "flashinfer-python", "triton")
        },
        "official_sha256": tree_digest("/opt/official/flashinfer_bench"),
        "dataset_sha256": tree_digest("/dataset"),
        "seed": 0,
    }


def identity(env, definition, workload, cfg):
    return {
        "environment": env,
        "definition": definition.model_dump(mode="json"),
        "workload": workload.model_dump(mode="json"),
        "config": cfg.model_dump(mode="json"),
    }


def read_entry(root, key):
    path = Path(root) / (digest(key) + ".json")
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    latency = value.get("latency_ms")
    if (
        value.get("identity") != key
        or isinstance(latency, bool)
        or not isinstance(latency, (int, float))
        or not math.isfinite(latency)
        or latency <= 0
    ):
        raise RuntimeError(f"Invalid reference latency cache: {path.name}")
    return value


def write_entry(root, key, latency):
    if not math.isfinite(latency) or latency <= 0:
        raise RuntimeError("Invalid measured reference latency")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    value = {"identity": key, "latency_ms": latency, "measured_at": time.time()}
    path = root / (digest(key) + ".json")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(value, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    return value


def install(env, *, prepare=False):
    from flashinfer_bench.bench.runner.isolated_runner import SubprocessWorker

    original = SubprocessWorker.run_ref

    def run_ref(self, definition, workload, cfg, trace_set_root=None):
        if not cfg.profile_baseline:
            raise RuntimeError("Expected original reference profiling configuration")
        key = identity(env, definition, workload, cfg)
        entry = read_entry("/reference-cache", key)
        if not prepare and entry is None:
            raise RuntimeError("Reference cache miss: preparation required")
        # Always rebuild inputs and reference outputs with the original trials.
        actual_cfg = cfg if entry is None else cfg.model_copy(update={"profile_baseline": False})
        started = time.monotonic()
        handle = original(self, definition, workload, actual_cfg, trace_set_root)
        baseline = self._baselines[handle]
        if entry is None:
            entry = write_entry("/reference-cache", key, baseline.mean_latency_ms)
        else:
            baseline.mean_latency_ms = entry["latency_ms"]
        with Path("/output/reference-cache-events.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "key": digest(key),
                        "phase": "prepare" if prepare else "candidate",
                        "cache_hit": actual_cfg is not cfg,
                        "latency_ms": entry["latency_ms"],
                        "reference_outputs_recomputed": True,
                        "elapsed_sec": time.monotonic() - started,
                    }
                )
                + "\n"
            )
        return handle

    SubprocessWorker.run_ref = run_ref
