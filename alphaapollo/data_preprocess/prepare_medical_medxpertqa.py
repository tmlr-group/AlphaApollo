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

"""Prepare MedXpertQA-Text data for medical RL training/evaluation.

This script downloads the TsinghuaC3I/MedXpertQA dataset (Text subset)
from HuggingFace Hub, normalises each sample to the structure expected by
the AlphaApollo medical environment (DATA-02), and saves processed rows as
parquet files.

MedXpertQA-specific notes:
  - options field may be a list ["A. Angina", "B. MI", ...] or dict {"A": "Angina", ...}
  - answer field may be a letter "B" or full text "B. MI"; normalized to single letter
  - explanation field is stored in metadata (not part of the prompt)

Example usage::

    python -m alphaapollo.data_preprocess.prepare_medical_medxpertqa \\
        --data_source TsinghuaC3I/MedXpertQA

    python -m alphaapollo.data_preprocess.prepare_medical_medxpertqa \\
        --data_source TsinghuaC3I/MedXpertQA --splits train,test \\
        --local_dir ~/data/medxpertqa

The script is intentionally defensive: it handles both list-format and
dict-format options, normalizes answers to single uppercase letters, and
skips rows that miss required information.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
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
SYSTEM_PROMPT = MCQ_SYSTEM_PROMPT
ABILITY = "medical"

LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helper key lists
# ---------------------------------------------------------------------------

QUESTION_KEYS: List[str] = ["question", "Question", "problem"]
GROUND_TRUTH_KEYS: List[str] = ["answer", "Answer", "correct_answer", "label"]
SOLUTION_KEYS: List[str] = []

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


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


def _format_mcq_options(options: Any) -> str:
    """Format MCQ options (list or dict) into a multi-line string appended to the question.

    Handles:
    - list format: ["A. Angina", "B. MI", "C. GERD", "D. Costochondritis"]
    - dict format: {"A": "Angina", "B": "MI", "C": "GERD", "D": "Costochondritis"}
    - None / missing: returns ""
    """
    if options is None:
        return ""
    if isinstance(options, list):
        if not options:
            return ""
        lines = []
        for item in options:
            lines.append(str(item).strip())
        return "\n\n" + "\n".join(lines)
    if isinstance(options, dict):
        if not options:
            return ""
        lines = []
        for key, val in options.items():
            lines.append(f"{key}. {val}")
        return "\n\n" + "\n".join(lines)
    # Fallback: stringify
    s = str(options).strip()
    return f"\n\n{s}" if s else ""


def _extract_answer_letter(raw_answer: str) -> str:
    """Normalize MedXpertQA answer to single uppercase letter.

    Handles:
    - "B" -> "B"
    - "B. MI" -> "B"
    - "b" -> "B"
    - "(B)" -> "B"
    """
    if not raw_answer:
        return ""
    raw = raw_answer.strip()
    # Extract first letter, ignoring punctuation
    match = re.match(r'\(?([A-Da-d])\)?[.\s]?', raw)
    if match:
        return match.group(1).upper()
    # Fallback: take first uppercase letter found
    for ch in raw:
        if ch.upper() in "ABCD":
            return ch.upper()
    return raw.strip().upper()[:1]


# ---------------------------------------------------------------------------
# Core row builder
# ---------------------------------------------------------------------------


def process_example(
    example: Dict[str, Any],
    *,
    idx: int,
    split: str,
    data_source: str,
) -> Optional[Dict[str, Any]]:
    """Convert a raw MedXpertQA row into AlphaApollo's expected schema."""
    question_stem = _first_non_empty(example, QUESTION_KEYS)
    if not question_stem:
        LOG.warning("Skipping index %s (split=%s): missing question field", idx, split)
        return None

    raw_answer = _first_non_empty(example, GROUND_TRUTH_KEYS)
    if not raw_answer:
        LOG.warning("Skipping index %s (split=%s): missing answer field", idx, split)
        return None

    ground_truth = _extract_answer_letter(raw_answer)

    options_str = _format_mcq_options(example.get("options"))
    question = question_stem + options_str

    gt_traj = ""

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
        "format": "mcq",
    }

    used_keys = set(QUESTION_KEYS + GROUND_TRUTH_KEYS + SOLUTION_KEYS + ["options", "explanation"])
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
        description="Download and normalise MedXpertQA-Text dataset for medical RL training."
    )
    parser.add_argument(
        "--data_source",
        default="TsinghuaC3I/MedXpertQA",
        help="HuggingFace dataset repository ID (default: TsinghuaC3I/MedXpertQA).",
    )
    parser.add_argument(
        "--splits",
        default="train,test",
        help="Comma separated list of dataset splits to export (default: train,test).",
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
    args = parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level))

    from datasets import load_dataset  # lazy import — not needed for unit tests

    hf_repo_id = args.data_source
    LOG.info("Loading dataset '%s' (Text subset)", hf_repo_id)

    # MedXpertQA has Text and MM subsets; we use Text only per CONTEXT.md
    dataset_dict = load_dataset(hf_repo_id, "Text")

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
            from verl.utils.hdfs_io import copy, makedirs as hdfs_makedirs
            hdfs_makedirs(args.hdfs_dir)
            copy(src=local_dir, dst=args.hdfs_dir)
            LOG.info("Copied processed files to HDFS: %s", args.hdfs_dir)
        except Exception as exc:  # pragma: no cover
            LOG.error("Failed to copy files to HDFS: %s", exc)


if __name__ == "__main__":
    main()
