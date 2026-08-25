"""Run a bounded ST-HVG-Tahoe forward pass and record GPU provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-cli", type=Path, default=Path("state"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--basal", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    args = parser.parse_args()

    for path in (args.model_dir, args.checkpoint, args.basal, args.candidates):
        if not path.exists():
            raise FileNotFoundError(f"required Tahoe smoke input is missing: {path}")
    gpu_query = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            args.gpu,
            "--query-gpu=index,name,uuid,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    gpu_fields = [field.strip() for field in gpu_query.split(",")]
    if len(gpu_fields) != 4 or gpu_fields[0] != args.gpu:
        raise RuntimeError(f"nvidia-smi did not resolve requested GPU {args.gpu!r}")

    command = [
        str(args.state_cli),
        "tx",
        "infer",
        "--model-dir",
        str(args.model_dir),
        "--checkpoint",
        str(args.checkpoint),
        "--adata",
        str(args.basal),
        "--pert-col",
        "drugname_drugconc",
        "--celltype-col",
        "cell_name",
        "--batch-col",
        "plate",
        "--control-pert",
        "[('DMSO_TF', 0.0, 'uM')]",
        "--tsv",
        str(args.candidates),
        "--output",
        str(args.output),
        "--seed",
        "42",
        "--max-set-len",
        "64",
    ]
    environment = dict(os.environ)
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": args.gpu,
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
        }
    )
    started = time.monotonic()
    completed = subprocess.run(command, env=environment, capture_output=True, text=True)
    duration_s = time.monotonic() - started
    log = completed.stdout + completed.stderr
    if completed.returncode != 0:
        raise RuntimeError(f"STATE GPU smoke failed:\n{log[-2000:]}")
    if "Model device: cuda:0" not in log:
        raise RuntimeError("STATE completed without confirming CUDA model placement")
    if not args.output.is_file():
        raise RuntimeError("STATE GPU smoke produced no output")

    receipt = {
        "schema_version": 1,
        "kind": "state_tahoe_gpu_smoke",
        "gpu": {
            "host_index": gpu_fields[0],
            "name": gpu_fields[1],
            "uuid": gpu_fields[2],
            "memory_total_mib": int(gpu_fields[3]),
            "visible_device": "cuda:0",
        },
        "state_cli": str(args.state_cli),
        "seed": 42,
        "max_set_len": 64,
        "duration_s": round(duration_s, 6),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "basal_sha256": _sha256(args.basal),
        "candidate_tsv_sha256": _sha256(args.candidates),
        "output_sha256": _sha256(args.output),
        "cuda_confirmation": "Model device: cuda:0",
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.receipt.with_suffix(f"{args.receipt.suffix}.tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.receipt)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
