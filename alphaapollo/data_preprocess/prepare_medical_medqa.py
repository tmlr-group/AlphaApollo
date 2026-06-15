# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare MedQA (USMLE) data for medical RL training/evaluation.

This script downloads the GBaker/MedQA-USMLE-4-options dataset from HuggingFace
Hub, normalises each sample to the structure expected by the AlphaApollo medical
environment, and saves the processed rows as parquet files.

This script is independent of the rollout process and serves as an independent
data preprocessing process.

Example usage::

    python -m alphaapollo.data_preprocess.prepare_medical_medqa \\
        --data_source GBaker/MedQA-USMLE-4-options

    python -m alphaapollo.data_preprocess.prepare_medical_medqa \\
        --data_source GBaker/MedQA-USMLE-4-options --splits train,test \\
        --local_dir ./data/benchmark/medical_mcq/medqa

The script is intentionally defensive: it copes with multiple possible field
names for question/answer that appear in open-source medical datasets and
skips rows that miss required information.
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

MCQ_SYSTEM_PROMPT = (
    "You are a medical expert. Read the question carefully and choose the single best answer. "
    "Output your final answer as a single letter inside answer tags, for example: "
    "<answer>A</answer>"
)

SYSTEM_PROMPT = MCQ_SYSTEM_PROMPT  # alias for _build_prompt compatibility
ABILITY = "medical"

USER_PREFIX = ""

LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

QUESTION_KEYS: List[str] = ["question", "problem", "Question"]
GROUND_TRUTH_KEYS: List[str] = ["answer", "Answer"]
SOLUTION_KEYS: List[str] = []  # MedQA has no solution/CoT field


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
    content = f"{USER_PREFIX}{question}".strip()
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _filter_metadata(example: Dict[str, Any], used_keys: Iterable[str]) -> Dict[str, Any]:
    used = set(used_keys)
    return {k: v for k, v in example.items() if k not in used}


def _format_mcq_options(options: Any) -> str:
    """Format MCQ options dict or list into a readable string.

    Handles both dict format: {"A": "text", "B": "text", ...}
    and list format: ["A. text", "B. text", ...] (MedXpertQA style).
    Returns empty string if options is None or empty.
    """
    if not options:
        return ""
    if isinstance(options, dict):
        lines = [f"{k}. {v}" for k, v in sorted(options.items())]
        return "\n" + "\n".join(lines)
    if isinstance(options, (list, tuple)):
        return "\n" + "\n".join(str(o) for o in options)
    return ""


def process_example(
    example: Dict[str, Any],
    *,
    idx: int,
    split: str,
    data_source: str,
) -> Optional[Dict[str, Any]]:
    """Convert a raw MedQA dataset example into the AlphaApollo schema."""
    question_stem = _first_non_empty(example, QUESTION_KEYS)
    if not question_stem:
        LOG.warning("Skipping index %s (split=%s): missing question field", idx, split)
        return None

    ground_truth = _first_non_empty(example, GROUND_TRUTH_KEYS)
    if not ground_truth:
        LOG.warning("Skipping index %s (split=%s): missing answer field", idx, split)
        return None

    # Normalize ground_truth to single uppercase letter
    ground_truth = ground_truth.strip().upper()[:1]

    # Build full question with formatted options
    options_str = _format_mcq_options(example.get("options"))
    question = question_stem + options_str

    gt_traj = ""  # MedQA has no chain-of-thought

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
        "format": "mcq",  # consumed by Phase 3 medical environment
    }

    used_keys = set(QUESTION_KEYS + GROUND_TRUTH_KEYS + SOLUTION_KEYS + ["options"])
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
        description="Download and normalise MedQA (USMLE) dataset for medical RL training."
    )
    parser.add_argument(
        "--data_source",
        default="GBaker/MedQA-USMLE-4-options",
        help="HuggingFace dataset repository ID (default: GBaker/MedQA-USMLE-4-options).",
    )
    parser.add_argument(
        "--splits",
        default="train,test,dev",
        help="Comma separated list of dataset splits to export (default: train,test,dev).",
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
