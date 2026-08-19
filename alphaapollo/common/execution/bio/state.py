"""Execute a frozen STATE checkpoint without owning task preparation."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

STATE_INFERENCE_SEED = 42


def run_state_inference(
    *,
    state_cli: Path,
    model_dir: Path,
    checkpoint: Path,
    basal_path: Path,
    candidate_tsv: Path,
    output: Path,
    gpu: str,
    control_perturbation: str,
    timeout_s: float = 1800.0,
) -> Path:
    """Run one STATE inference job and require its declared output artifact."""

    for name, value in (
        ("checkpoint", checkpoint),
        ("basal_path", basal_path),
        ("candidate_tsv", candidate_tsv),
    ):
        if not Path(value).is_file():
            raise FileNotFoundError(f"STATE {name} is missing: {value}")
    if not isinstance(gpu, str) or not gpu.strip():
        raise ValueError("gpu must be a non-empty string")
    if not control_perturbation.strip():
        raise ValueError("control_perturbation must be non-empty")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")

    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=gpu, WANDB_MODE="disabled")
    command = [
        str(state_cli),
        "tx",
        "infer",
        "--model-dir",
        str(model_dir),
        "--checkpoint",
        str(checkpoint),
        "--adata",
        str(basal_path),
        "--pert-col",
        "gene",
        "--celltype-col",
        "cell_line",
        "--batch-col",
        "gem_group",
        "--control-pert",
        control_perturbation,
        "--tsv",
        str(candidate_tsv),
        "--output",
        str(output),
        "--seed",
        str(STATE_INFERENCE_SEED),
        "--quiet",
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_s,
    )
    if completed.returncode != 0 or not output.is_file():
        raise RuntimeError("STATE inference failed")
    return output


__all__ = ["STATE_INFERENCE_SEED", "run_state_inference"]
