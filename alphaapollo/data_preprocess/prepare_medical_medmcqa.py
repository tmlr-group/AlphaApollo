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

"""Prepare MedMCQA data for medical RL training/evaluation.

Downloads openlifescienceai/medmcqa from HuggingFace Hub, converts each
row to the 7-column AlphaApollo schema. MedMCQA uses per-field option
columns (opa/opb/opc/opd) and a 0-indexed correct option (cop) rather
than a letter answer.

NOTE: The test split has no ground_truth labels (cop is null). Only
train and validation splits are processed.

Example usage::

    python -m alphaapollo.data_preprocess.prepare_medical_medmcqa

    python -m alphaapollo.data_preprocess.prepare_medical_medmcqa \\
        --splits train,validation \\
        --local_dir ~/data/medmcqa
"""

from __future__ import annotations

import argparse
import logging
import os
from typing import Any, Dict, List, Optional

import pandas as pd


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MCQ_SYSTEM_PROMPT = (
    "You are a medical expert. Read the question carefully and choose the single best answer. "
    "Output your final answer as a single letter inside answer tags, for example: "
    "<answer>A</answer>"
)
SYSTEM_PROMPT = MCQ_SYSTEM_PROMPT
ABILITY = "medical"

# cop (correct option) is 0-indexed integer → letter
COP_TO_LETTER = {0: "A", 1: "B", 2: "C", 3: "D"}

LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_prompt(question: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]


def _format_medmcqa_options(opa: str, opb: str, opc: str, opd: str) -> str:
    """Format four option strings into A./B./C./D. lines."""
    return f"\nA. {opa}\nB. {opb}\nC. {opc}\nD. {opd}"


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
    """Convert a raw MedMCQA example into the 7-column RL schema."""

    question_stem = (example.get("question") or "").strip()
    if not question_stem:
        LOG.warning("Skipping index %s (split=%s): missing question field", idx, split)
        return None

    cop = example.get("cop")
    if cop is None or cop not in COP_TO_LETTER:
        LOG.warning("Skipping index %s (split=%s): invalid cop value %r", idx, split, cop)
        return None

    ground_truth = COP_TO_LETTER[cop]

    opa = str(example.get("opa") or "").strip()
    opb = str(example.get("opb") or "").strip()
    opc = str(example.get("opc") or "").strip()
    opd = str(example.get("opd") or "").strip()

    options_str = _format_medmcqa_options(opa, opb, opc, opd)
    question = question_stem + options_str

    prompt = _build_prompt(question)

    record_id = str(example.get("id", idx))

    extra_info = {
        "split": split,
        "index": idx,
        "question": question,
        "ground_truth": ground_truth,
        "gt_traj": "",
        "data_source": data_source,
        "id": record_id,
    }

    env_kwargs = {
        "question": question,
        "ground_truth": ground_truth,
        "gt_traj": "",
        "data_source": data_source,
        "format": "mcq",
    }

    # Keep subject/topic/exp in metadata for analysis
    metadata = {}
    for field in ("subject_name", "topic_name", "exp", "choice_type"):
        if example.get(field):
            metadata[field] = example[field]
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
        description="Download and normalise MedMCQA dataset for medical RL training."
    )
    parser.add_argument(
        "--data_source",
        default="openlifescienceai/medmcqa",
        help="HuggingFace dataset repository ID (default: openlifescienceai/medmcqa).",
    )
    parser.add_argument(
        "--splits",
        default="train,validation",
        help="Comma separated list of splits (default: train,validation). Do NOT include test — it has no ground_truth.",
    )
    parser.add_argument(
        "--local_dir",
        default="~/data",
        help="Directory to store the processed parquet files.",
    )
    parser.add_argument(
        "--hdfs_dir",
        default=None,
        help="Optional HDFS directory.",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging verbosity level.",
    )
    return parser.parse_args()


def main():
    from datasets import load_dataset  # noqa: PLC0415 — lazy import
    from verl.utils.hdfs_io import copy, makedirs  # noqa: PLC0415 — lazy import

    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level))

    hf_repo_id = args.data_source
    LOG.info("Loading dataset '%s'", hf_repo_id)
    dataset_dict = load_dataset(hf_repo_id)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if not splits:
        splits = [k for k in dataset_dict.keys() if k != "test"]  # skip test (no labels)

    local_dir = os.path.expanduser(args.local_dir)
    os.makedirs(os.path.join(local_dir, hf_repo_id), exist_ok=True)

    processed_files = []
    for split in splits:
        if split == "test":
            LOG.warning("Skipping 'test' split — MedMCQA test split has no ground_truth labels.")
            continue
        if split not in dataset_dict:
            LOG.warning("Split '%s' not found", split)
            continue

        records = []
        for idx, example in enumerate(dataset_dict[split]):
            processed = process_example(example, idx=idx, split=split, data_source=hf_repo_id)
            if processed is not None:
                records.append(processed)

        if not records:
            LOG.warning("No valid examples in split '%s'", split)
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
            LOG.info("Copied to HDFS: %s", args.hdfs_dir)
        except Exception as exc:
            LOG.error("Failed to copy to HDFS: %s", exc)


if __name__ == "__main__":
    main()
