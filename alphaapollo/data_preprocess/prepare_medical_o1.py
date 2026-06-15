"""Prepare medical-o1-verifiable-problem data for training/evaluation.

This script downloads the HuatuoGPT-o1 40K open-ended dataset
(``FreedomIntelligence/medical-o1-verifiable-problem``) from HuggingFace Hub,
normalises each sample to the structure expected by the AlphaApollo medical
environment, and saves the processed rows as parquet files.

Key differences from MCQ scripts:
- No MCQ options — questions are already open-ended stems.
- ``gt_traj`` is populated from the ``response`` field (full chain-of-thought).
- ``ground_truth`` is a medical entity string (e.g. "Membranous nephropathy"),
  not a single answer letter.
- ``env_kwargs["format"]`` is ``"open_ended"`` (not ``"mcq"``).
- System prompt is the open-ended variant (``OE_SYSTEM_PROMPT``).

Example usage::

    python -m alphaapollo.data_preprocess.prepare_medical_o1 \\
        --data_source FreedomIntelligence/medical-o1-verifiable-problem

    python -m alphaapollo.data_preprocess.prepare_medical_o1 \\
        --data_source FreedomIntelligence/medical-o1-verifiable-problem \\
        --splits train \\
        --local_dir ./data/medical/medical-o1-verifiable-problem

The script is intentionally defensive: it copes with multiple possible field
names for question/answer/solution that appear in open-source medical datasets
and skips rows that miss required information.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd


# ---------------------------------------------------------------------------
# Defaults & logging
# ---------------------------------------------------------------------------

OE_SYSTEM_PROMPT = (
    "You are a medical expert. Read the question carefully and provide a concise, accurate answer. "
    "Output your final answer inside answer tags, for example: "
    "<answer>IgA Nephropathy</answer>"
)
SYSTEM_PROMPT = OE_SYSTEM_PROMPT  # alias for _build_prompt compatibility
ABILITY = "medical"

LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

QUESTION_KEYS: List[str] = [
    "Open-ended Verifiable Question",  # FreedomIntelligence/medical-o1-verifiable-problem
    "question",
    "Question",
    "problem",
]
# final_answer first (extracted answer), then answer, then dataset-specific aliases
GROUND_TRUTH_KEYS: List[str] = [
    "final_answer",
    "answer",
    "Answer",
    "Ground-True Answer",  # FreedomIntelligence/medical-o1-verifiable-problem
]
# response contains full chain-of-thought; some public releases may not include it
SOLUTION_KEYS: List[str] = [
    "response",
    "chain_of_thought",
    "cot",
    "solution",
]


def _normalise_text(value: Any) -> str:
    """Convert a raw value to a clean string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if item is not None and str(item).strip()]
        return "\n".join(items)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _first_non_empty(example: Dict[str, Any], keys: Iterable[str]) -> str:
    for key in keys:
        if key in example:
            value = _normalise_text(example[key])
            if value:
                return value
    return ""


def _build_prompt(question: str) -> List[Dict[str, str]]:
    content = question.strip()
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _filter_metadata(example: Dict[str, Any], used_keys: Iterable[str]) -> Dict[str, Any]:
    used = set(used_keys)
    return {k: v for k, v in example.items() if k not in used}


def process_example(
    example: Dict[str, Any],
    *,
    idx: int,
    split: str,
    data_source: str,
) -> Optional[Dict[str, Any]]:
    """Convert a raw medical-o1 dataset example into the AlphaApollo schema."""
    question = _first_non_empty(example, QUESTION_KEYS)
    if not question:
        LOG.warning("Skipping index %s (split=%s): missing question field", idx, split)
        return None

    ground_truth = _first_non_empty(example, GROUND_TRUTH_KEYS)
    if not ground_truth:
        LOG.warning("Skipping index %s (split=%s): missing ground_truth field", idx, split)
        return None

    # ground_truth is a medical entity string — no normalization to letter
    ground_truth = ground_truth.strip()

    # gt_traj is the full chain-of-thought response
    gt_traj = _first_non_empty(example, SOLUTION_KEYS)

    # No MCQ options — question is already open-ended stem
    prompt = _build_prompt(question)

    extra_info = {
        "split": split,
        "index": idx,
        "question": question,
        "ground_truth": ground_truth,
        "gt_traj": gt_traj,
        "data_source": data_source,
    }

    env_kwargs = {
        "question": question,
        "ground_truth": ground_truth,
        "gt_traj": gt_traj,
        "data_source": data_source,
        "format": "open_ended",  # consumed by Phase 3 medical environment
    }

    used_keys = set(QUESTION_KEYS + GROUND_TRUTH_KEYS + SOLUTION_KEYS)
    metadata = _filter_metadata(example, used_keys=used_keys)
    if not metadata:
        metadata = None

    return {
        "data_source": data_source,
        "prompt": prompt,
        "ability": ABILITY,
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": extra_info,
        "metadata": metadata,
        "env_kwargs": env_kwargs,
    }


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and normalise medical-o1-verifiable-problem (HuatuoGPT-o1 40K) dataset."
    )
    parser.add_argument(
        "--data_source",
        default="FreedomIntelligence/medical-o1-verifiable-problem",
        help="HuggingFace dataset repository ID (default: FreedomIntelligence/medical-o1-verifiable-problem).",
    )
    parser.add_argument(
        "--splits",
        default="train",
        help="Comma separated list of dataset splits to export (default: train).",
    )
    parser.add_argument(
        "--local_dir",
        default="~/data",
        help="Directory to store the processed parquet files.",
    )
    parser.add_argument(
        "--hdfs_dir",
        default=None,
        help="Optional HDFS directory (if provided, processed files are mirrored there).",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging verbosity level.",
    )
    return parser.parse_args()


def load_and_process_split(
    dataset_dict, split: str, *, args: argparse.Namespace, data_source: str
) -> Optional[pd.DataFrame]:
    if split not in dataset_dict:
        LOG.warning("Split '%s' not found in dataset %s", split, data_source)
        return None

    dataset = dataset_dict[split]

    records: List[Dict[str, Any]] = []
    for idx, example in enumerate(dataset):
        processed = process_example(
            example,
            idx=idx,
            split=split,
            data_source=data_source,
        )
        if processed is not None:
            records.append(processed)

    if not records:
        LOG.warning("No valid examples were processed for split '%s'", split)
        return None

    return pd.DataFrame.from_records(records)


def main():
    from datasets import load_dataset  # noqa: PLC0415 — lazy import; not needed for unit tests
    from verl.utils.hdfs_io import copy, makedirs  # noqa: PLC0415 — lazy import

    args = parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level))

    hf_repo_id = args.data_source
    LOG.info("Loading dataset '%s'", hf_repo_id)

    print(f"===> hf_repo_id: {hf_repo_id}")

    if os.path.exists(hf_repo_id):
        print(f"Loading from local directory as parquet: {hf_repo_id}")
        dataset_dict = load_dataset("parquet", data_dir=hf_repo_id)
    else:
        dataset_dict = load_dataset(hf_repo_id)

    splits = [split.strip() for split in args.splits.split(",") if split.strip()]
    if not splits:
        splits = list(dataset_dict.keys())

    local_dir = os.path.expanduser(args.local_dir)
    os.makedirs(os.path.join(local_dir, hf_repo_id), exist_ok=True)

    processed_files: List[str] = []
    for split in splits:
        df_split = load_and_process_split(dataset_dict, split, args=args, data_source=hf_repo_id)
        if df_split is None:
            continue

        output_file = os.path.join(local_dir, hf_repo_id, f"{split}.parquet")
        df_split.to_parquet(output_file, index=False)
        processed_files.append(output_file)
        print(f"Saved {len(df_split)} rows to {output_file}")

    if not processed_files:
        LOG.warning("No files were written. Please check dataset availability and filters.")
        return

    if args.hdfs_dir:
        try:
            makedirs(args.hdfs_dir)
            copy(src=local_dir, dst=args.hdfs_dir)
            LOG.info("Copied processed files to HDFS: %s", args.hdfs_dir)
        except Exception as exc:  # pragma: no cover
            LOG.error("Failed to copy files to HDFS: %s", exc)


if __name__ == "__main__":
    main()
