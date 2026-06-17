"""Held-out split generation for OpenClaw benchmarks.

Generates deterministic 80/20 train/held-out splits for SWE-bench Verified
and TerminalBench datasets. Splits are saved to data/splits/ as JSON files.

The held-out set must NOT be used during rollout collection (Phase 1.5)
or any training phase. It is reserved for final evaluation only.
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_SPLITS_DIR = Path("data/splits")
DEFAULT_SEED = 42
DEFAULT_HELD_OUT_FRAC = 0.2


def generate_split(
    task_ids: list[str],
    held_out_frac: float = DEFAULT_HELD_OUT_FRAC,
    seed: int = DEFAULT_SEED,
) -> dict[str, list[str]]:
    """Generate a deterministic train/held-out split from a list of task IDs.

    Args:
        task_ids: List of task ID strings to split.
        held_out_frac: Fraction of tasks to hold out. Defaults to 0.2 (20%).
        seed: Random seed for reproducibility. Defaults to 42.

    Returns:
        Dict with keys 'train' and 'held_out', each containing a list of task IDs.
    """
    if not task_ids:
        return {"train": [], "held_out": []}

    ids = list(task_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)

    n_held = max(1, int(len(ids) * held_out_frac))
    held_out = ids[:n_held]
    train = ids[n_held:]

    logger.info(
        "Split: total=%d train=%d held_out=%d (frac=%.1f%% seed=%d)",
        len(ids), len(train), len(held_out), held_out_frac * 100, seed,
    )
    return {"train": train, "held_out": held_out}


def save_split(
    split: dict[str, list[str]],
    output_path: Path,
) -> None:
    """Save a split dict to a JSON file.

    Args:
        split: Dict with 'train' and 'held_out' keys.
        output_path: Path to write JSON file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(split, indent=2))
    logger.info("Saved split to %s (train=%d held_out=%d)", output_path, len(split["train"]), len(split["held_out"]))


def load_split(split_path: Path) -> dict[str, list[str]]:
    """Load a previously saved split from JSON.

    Args:
        split_path: Path to the JSON split file.

    Returns:
        Dict with 'train' and 'held_out' keys.
    """
    return json.loads(split_path.read_text())


def generate_swebench_split(
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    held_out_frac: float = DEFAULT_HELD_OUT_FRAC,
    seed: int = DEFAULT_SEED,
) -> dict[str, list[str]]:
    """Generate and save the SWE-bench Verified held-out split.

    Loads all task IDs from SWE-bench Verified and applies generate_split().
    Saves result to splits_dir/swebench_split.json.

    Args:
        splits_dir: Directory to save split files. Defaults to data/splits/.
        held_out_frac: Fraction to hold out. Defaults to 0.2.
        seed: Random seed. Defaults to 42.

    Returns:
        Split dict.
    """
    from alphaapollo.core.environments.sandbox.benchmarks.swebench import SWEBenchLoader
    loader = SWEBenchLoader()
    instances = loader.load()
    task_ids = [t.task_id for t in instances]

    split = generate_split(task_ids, held_out_frac=held_out_frac, seed=seed)
    save_split(split, splits_dir / "swebench_split.json")
    return split


def generate_terminalbench_split(
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    held_out_frac: float = DEFAULT_HELD_OUT_FRAC,
    seed: int = DEFAULT_SEED,
) -> dict[str, list[str]]:
    """Generate and save the TerminalBench held-out split.

    Loads all task IDs from TerminalBench and applies generate_split().
    Saves result to splits_dir/terminalbench_split.json.

    Args:
        splits_dir: Directory to save split files. Defaults to data/splits/.
        held_out_frac: Fraction to hold out. Defaults to 0.2.
        seed: Random seed. Defaults to 42.

    Returns:
        Split dict.
    """
    from alphaapollo.core.environments.sandbox.benchmarks.terminalbench import TerminalBenchLoader
    loader = TerminalBenchLoader()
    task_ids = loader.get_task_ids()

    split = generate_split(task_ids, held_out_frac=held_out_frac, seed=seed)
    save_split(split, splits_dir / "terminalbench_split.json")
    return split
