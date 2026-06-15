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

"""Prepare MedAgentsBench data for medical RL training/evaluation.

This script downloads the stanfordmlgroup/MedAgentBench dataset from the
official GitHub repository (raw file download), normalises each EHR agent
task to the 7-column schema expected by the AlphaApollo medical RL pipeline,
and saves the processed rows as parquet files.

NOTE: This dataset is NOT available on HuggingFace Hub. Data is downloaded
directly from GitHub:
  https://raw.githubusercontent.com/stanfordmlgroup/MedAgentBench/main/data/medagentbench/test_data_v2.json

The data contains EHR agent tasks (not MCQ) with fields:
  {id, instruction, context, sol, eval_MRN}

Example usage::

    python -m alphaapollo.data_preprocess.prepare_medical_medagentsbench

    python -m alphaapollo.data_preprocess.prepare_medical_medagentsbench \\
        --version v1 \\
        --local_dir ~/data/medagentsbench

    python -m alphaapollo.data_preprocess.prepare_medical_medagentsbench \\
        --data_source https://raw.githubusercontent.com/.../test_data_v2.json \\
        --local_dir ~/data/medagentsbench
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from typing import Any, Dict, List, Optional

import pandas as pd


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GITHUB_BASE_URL = (
    "https://raw.githubusercontent.com/stanfordmlgroup/MedAgentBench/main"
    "/data/medagentbench"
)
GITHUB_V2_URL = f"{GITHUB_BASE_URL}/test_data_v2.json"
GITHUB_V1_URL = f"{GITHUB_BASE_URL}/test_data_v1.json"

OE_SYSTEM_PROMPT = (
    "You are a medical expert. Read the question carefully and provide a concise, accurate answer. "
    "Output your final answer inside answer tags, for example: "
    "<answer>entity</answer>"
)
SYSTEM_PROMPT = OE_SYSTEM_PROMPT  # alias for _build_prompt compatibility
ABILITY = "medical"

LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_prompt(question: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]


def _download_github_data(url: str, *, max_retries: int = 3, timeout: int = 30) -> List[Dict[str, Any]]:
    """Download JSON data from a GitHub raw URL with retry logic."""
    import requests  # noqa: PLC0415 — lazy import

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_exc = exc
            wait = 2 ** attempt  # 1s, 2s, 4s
            LOG.warning(
                "Download attempt %d/%d failed: %s. Retrying in %ds...",
                attempt + 1,
                max_retries,
                exc,
                wait,
            )
            if attempt < max_retries - 1:
                time.sleep(wait)
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts") from last_exc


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
    """Convert a raw MedAgentsBench EHR task into the 7-column RL schema."""

    instruction = (example.get("instruction") or "").strip()
    if not instruction:
        LOG.warning("Skipping index %s (split=%s): missing instruction field", idx, split)
        return None

    sol = example.get("sol") or []
    if not sol:
        LOG.warning("Skipping index %s (split=%s): missing sol field", idx, split)
        return None

    ground_truth = str(sol[0]).strip()
    if not ground_truth:
        LOG.warning("Skipping index %s (split=%s): sol[0] is empty", idx, split)
        return None

    # Build user message: instruction + context (if non-empty)
    context = (example.get("context") or "").strip()
    if context:
        user_text = f"{instruction}\n\nContext:\n{context}"
    else:
        user_text = instruction

    prompt = _build_prompt(user_text)

    record_id = str(example.get("id", idx))
    eval_mrn = str(example.get("eval_MRN") or "")

    extra_info = {
        "split": split,
        "index": idx,
        "question": user_text,
        "ground_truth": ground_truth,
        "gt_traj": "",
        "data_source": data_source,
        "id": record_id,
        "eval_MRN": eval_mrn,
    }

    env_kwargs = {
        "question": user_text,
        "ground_truth": ground_truth,
        "gt_traj": "",
        "data_source": data_source,
        "format": "open_ended",  # EHR tasks are not MCQ
    }

    return {
        "data_source": data_source,
        "prompt": prompt,
        "ability": ABILITY,
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": extra_info,
        "metadata": None,
        "env_kwargs": env_kwargs,
    }


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and normalise MedAgentsBench (EHR agent tasks) from GitHub."
    )
    parser.add_argument(
        "--data_source",
        default=GITHUB_V2_URL,
        help="GitHub raw URL for the data file (default: v2 URL with 300 examples).",
    )
    parser.add_argument(
        "--version",
        default="v2",
        choices=["v1", "v2"],
        help="Shortcut to select v1 (100 examples) or v2 (300 examples). Overrides --data_source if set.",
    )
    parser.add_argument(
        "--splits",
        default="test",
        help="Name to use for the output parquet split (default: test).",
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
    from verl.utils.hdfs_io import copy, makedirs  # noqa: PLC0415 — lazy import

    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level))

    # --version shortcut overrides --data_source
    if args.version == "v1":
        url = GITHUB_V1_URL
    else:
        url = GITHUB_V2_URL
    # But if user explicitly passed a URL different from default, respect it
    if args.data_source != GITHUB_V2_URL:
        url = args.data_source

    LOG.info("Downloading MedAgentsBench from: %s", url)
    data = _download_github_data(url)
    LOG.info("Downloaded %d examples", len(data))

    data_source = "stanfordmlgroup/MedAgentBench"
    split_name = args.splits.split(",")[0].strip() or "test"

    records = []
    for idx, row in enumerate(data):
        processed = process_example(row, idx=idx, split=split_name, data_source=data_source)
        if processed is not None:
            records.append(processed)

    if not records:
        LOG.warning("No valid examples processed.")
        return

    df = pd.DataFrame.from_records(records)

    local_dir = os.path.expanduser(args.local_dir)
    out_dir = os.path.join(local_dir, data_source)
    os.makedirs(out_dir, exist_ok=True)

    output_file = os.path.join(out_dir, f"{split_name}.parquet")
    df.to_parquet(output_file, index=False)
    print(f"Saved {len(df)} rows to {output_file}")

    if args.hdfs_dir:
        try:
            makedirs(args.hdfs_dir)
            copy(src=local_dir, dst=args.hdfs_dir)
            LOG.info("Copied processed files to HDFS: %s", args.hdfs_dir)
        except Exception as exc:  # pragma: no cover
            LOG.error("Failed to copy files to HDFS: %s", exc)


if __name__ == "__main__":
    main()
