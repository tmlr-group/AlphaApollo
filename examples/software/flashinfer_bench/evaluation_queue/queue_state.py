"""Durable, serialized, fenced evaluator leases. No model retries or score changes."""

import hashlib
import json
import os
import uuid
from pathlib import Path

TARGET = "NVIDIA A100-PCIE-40GB"


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with tmp.open("x") as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    directory = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def eligible_gpu(gpu):
    """Fail closed: full A100 PCIe 40 GB only, never A800/80 GB/MIG."""
    return gpu.get("name") == TARGET and 39000 <= gpu.get("memory_total", 0) <= 42000
