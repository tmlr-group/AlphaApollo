"""Explicit operator setup and pinned input checks; no work at import time."""

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

from ..assets import frozen, read, require, sha


def identities():
    return read(Path(__file__).with_name("identities.json"))


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def verify_files(root, expected):
    root = root.resolve()
    for name, digest in expected.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root), "Asset escapes bundle")
        require(sha(path) == digest, "Asset hash mismatch: " + name)


def verify_protocol(root):
    require(sha(root / "protocol.json") == identities()["protocol_sha256"], "Protocol changed")
    protocol = read(root / "protocol.json")
    for key in ("candidate_ids", "phenotype_ids"):
        require(protocol[key] == frozen()[key], "Mini_Cell axis changed: " + key)


def verify_cpu_packet(root):
    verify_files(root, identities()["cpu_packet"])
    verify_protocol(root)


def verify_presage_sources(root):
    verify_files(root, identities()["presage_sources"])
    verify_protocol(root)


def verify_checkpoint(root):
    verify_files(
        root, {"tabpfn-v2.5-regressor-v2.5_default.ckpt": identities()["tabpfn_checkpoint_sha256"]}
    )


def verify_presage_config(config, root):
    actual = copy.deepcopy(config)
    require(
        Path(actual["data"]["data_dir"]).resolve() == (root / "prepared").resolve(),
        "Data root changed",
    )
    require(
        Path(actual["data"]["seed"]).resolve() == (root / "prepared/splits.json").resolve(),
        "Split path changed",
    )
    actual["data"]["data_dir"] = "prepared"
    actual["data"]["seed"] = "prepared/splits.json"
    require(
        actual == read(Path(__file__).with_name("presage-config.json")),
        "Scientific PRESAGE config changed",
    )


def setup(root, gpu):
    require(sys.platform == "linux", "Training operators require Linux; grading is portable")
    import resource

    require(root.is_dir(), "Create and populate the bundle directory first")
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.update(
        WANDB_MODE="disabled",
        TABPFN_DISABLE_TELEMETRY="1",
        HF_HUB_OFFLINE="1",
        SCIPY_ARRAY_API="1",
        TABPFN_MODEL_CACHE_DIR=str(root),
    )
    return resource


def launch(function, operator):
    parser = argparse.ArgumentParser(description=f"Explicit Mini_Cell operator: {operator}")
    parser.add_argument("--root", type=Path, required=True, help="Prepared input/output bundle")
    parser.add_argument(
        "--prior",
        type=Path,
        required=operator in {"linear_tabpfn", "presage_mapper", "presage_prepare"},
        help="Frozen CPU input packet",
    )
    uses_gpu = operator in {"linear_tabpfn", "presage_train", "presage_mapper"}
    if uses_gpu:
        parser.add_argument("--gpu", type=int, required=True)
        parser.add_argument(
            "--gpu-lock",
            type=Path,
            required=True,
            help="Shared lock used by all cooperating jobs on this GPU",
        )
    args = parser.parse_args()
    require(sys.platform == "linux", "Training operators require Linux")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "4" if operator == "cpu" else "8"
    root = args.root.resolve()
    prior = args.prior.resolve() if args.prior else None
    if not uses_gpu:
        function(root, prior, None)
        return
    require(args.gpu >= 0, "GPU must be nonnegative")
    import fcntl

    with args.gpu_lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        memory = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(args.gpu),
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        require(int(memory.strip()) < 1024, "GPU occupied; leave other workloads untouched")
        function(root, prior, args.gpu)
