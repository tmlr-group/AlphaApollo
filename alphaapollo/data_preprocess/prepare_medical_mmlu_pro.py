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

"""Prepare MMLU-Pro (Health + Biology subsets) data for medical RL training/evaluation.

This script downloads the TIGER-Lab/MMLU-Pro dataset from HuggingFace Hub,
filters to the Health and Biology categories, normalises each sample to the
7-column schema expected by the AlphaApollo medical environment, and saves
the processed rows as a merged parquet file per split.

Key differences from MedQA adapter:
- 10-choice MCQ (A through J) — system prompt explicitly mentions 10 options
- Options are a list of 10 strings (not a dict)
- Category field (health/biology) preserved in metadata (lowercase)
- Filter to category in {"health", "biology"} (case-insensitive)
- Default split: test (MMLU-Pro has no train split, only test + validation)
- Output is a single merged parquet combining both Health and Biology rows

Example usage::

    python -m alphaapollo.data_preprocess.prepare_medical_mmlu_pro

    python -m alphaapollo.data_preprocess.prepare_medical_mmlu_pro \\
        --data_source TIGER-Lab/MMLU-Pro --splits test \\
        --local_dir ./data/benchmark/medical_mcq/mmlu_pro
"""

from __future__ import annotations

import argparse
import logging
import os
from typing import Any, Dict, List, Optional

import pandas as pd


# ---------------------------------------------------------------------------
# Defaults & logging
# ---------------------------------------------------------------------------

# 10-choice system prompt — must distinguish from MedQA (4-choice)
MCQ_SYSTEM_PROMPT = (
    "You are a medical expert. Read the question carefully and choose the single best answer "
    "from the 10 options provided (A through J). "
    "Output your final answer as a single letter inside answer tags, for example: "
    "<answer>A</answer>"
)

SYSTEM_PROMPT = MCQ_SYSTEM_PROMPT  # alias for _build_prompt compatibility
ABILITY = "medical"

USER_PREFIX = ""

LOG = logging.getLogger(__name__)

LETTERS = "ABCDEFGHIJ"
VALID_CATEGORIES = frozenset({"health", "biology"})


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _format_10choice_options(options: list) -> str:
    """Format a list of 10 option strings into A. opt\\nB. opt\\n...\\nJ. opt"""
    if not options:
        return ""
    lines = [f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options) if i < len(LETTERS)]
    return "\n" + "\n".join(lines)


def _build_prompt(question: str) -> List[Dict[str, str]]:
    content = f"{USER_PREFIX}{question}".strip()
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def process_example(
    example: Dict[str, Any],
    *,
    idx: int,
    split: str,
    data_source: str,
) -> Optional[Dict[str, Any]]:
    """Convert a raw MMLU-Pro dataset example into the AlphaApollo schema."""
    question_stem = (example.get("question") or "").strip()
    if not question_stem:
        LOG.warning("Skipping index %s: missing question", idx)
        return None

    ground_truth = (example.get("answer") or "").strip().upper()[:1]
    if not ground_truth or ground_truth not in LETTERS:
        LOG.warning("Skipping index %s: invalid answer %r", idx, ground_truth)
        return None

    options = example.get("options") or []
    options_str = _format_10choice_options(options)
    question = question_stem + options_str

    prompt = _build_prompt(question)

    # category must be preserved in metadata (lowercase)
    category = (example.get("category") or "").lower()

    extra_info = {
        "split": split,
        "index": idx,
        "question": question,
        "ground_truth": ground_truth,
        "gt_traj": "",
        "data_source": data_source,
    }

    env_kwargs = {
        "question": question,
        "ground_truth": ground_truth,
        "gt_traj": "",
        "data_source": data_source,
        "format": "mcq",
    }

    # Pass through all non-question/answer fields as metadata
    used_keys = {"question", "options", "answer", "answer_index", "cot_content", "category", "src", "question_id"}
    metadata = {k: v for k, v in example.items() if k not in used_keys}
    # Always include category in metadata
    metadata["category"] = category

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
        description="Download and normalise MMLU-Pro (Health+Biology) dataset for medical RL training."
    )
    parser.add_argument(
        "--data_source",
        default="TIGER-Lab/MMLU-Pro",
        help="HuggingFace dataset repository ID (default: TIGER-Lab/MMLU-Pro).",
    )
    parser.add_argument(
        "--splits",
        default="test",
        help="Comma separated list of dataset splits to export (default: test).",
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


def main():
    from datasets import load_dataset  # noqa: PLC0415 — lazy import; not needed for unit tests
    from verl.utils.hdfs_io import copy, makedirs  # noqa: PLC0415 — lazy import

    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level))

    hf_repo_id = args.data_source
    LOG.info("Loading dataset '%s'", hf_repo_id)
    dataset_dict = load_dataset(hf_repo_id)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if not splits:
        splits = list(dataset_dict.keys())

    local_dir = os.path.expanduser(args.local_dir)
    os.makedirs(os.path.join(local_dir, hf_repo_id), exist_ok=True)

    processed_files: List[str] = []
    for split in splits:
        if split not in dataset_dict:
            LOG.warning("Split '%s' not found", split)
            continue

        dataset = dataset_dict[split]
        records: List[Dict[str, Any]] = []
        for idx, example in enumerate(dataset):
            cat = (example.get("category") or "").lower()
            if cat not in VALID_CATEGORIES:
                continue
            processed = process_example(example, idx=idx, split=split, data_source=hf_repo_id)
            if processed is not None:
                records.append(processed)

        if not records:
            LOG.warning("No valid health/biology examples in split '%s'", split)
            continue

        df = pd.DataFrame.from_records(records)
        output_file = os.path.join(local_dir, hf_repo_id, f"{split}.parquet")
        df.to_parquet(output_file, index=False)
        processed_files.append(output_file)
        print(f"Saved {len(df)} rows to {output_file}")

    if not processed_files:
        LOG.warning("No files written.")
        return

    if args.hdfs_dir:
        try:
            makedirs(args.hdfs_dir)
            copy(src=local_dir, dst=args.hdfs_dir)
        except Exception as exc:
            LOG.error("Failed to copy to HDFS: %s", exc)


if __name__ == "__main__":
    main()
