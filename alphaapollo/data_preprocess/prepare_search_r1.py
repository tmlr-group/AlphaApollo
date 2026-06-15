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
"""Prepare Search-R1 NQ / HotpotQA data for the AlphaApollo search_r1 RL env.

Source: the pre-built parquet released by the Search-R1 authors at
    https://huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train
(columns already include ``prompt``, ``reward_model``, ``ability``, ``extra_info``).

This script re-writes each row into the AlphaApollo schema by adding an
``env_kwargs`` column (consumed by ``SearchR1TrainingEnv.reset``) and ensuring
the ``reward_model.ground_truth`` is shaped as ``{"target": [...]}`` -- the
format expected by ``search_r1_like_qa_em.compute_score``.

Example::

    python -m alphaapollo.data_preprocess.prepare_search_r1 \\
        --input_dir  /data3/hangfan/hf/search_r1_data/nq_hotpotqa_train \\
        --output_dir /data3/hangfan/hf/search_r1_data/nq_hotpotqa_train_processed \\
        --splits train,test

The output directory will contain ``{split}.parquet`` files ready to be passed
to ``data.train_files`` / ``data.val_files`` in the training launcher.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any, Dict, List

import pandas as pd


ABILITY = "fact-reasoning"
ENV_FORMAT = "open_ended"

SYSTEM_PROMPT = (
    "You are a question-answering agent. Use the <search> tool to retrieve "
    "Wikipedia passages and wrap your final answer in <answer>...</answer>."
)

LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------
def _as_plain(value: Any) -> Any:
    """Recursively convert numpy / pandas containers to plain Python objects so
    they survive a parquet round-trip inside object columns."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None

    if np is not None and isinstance(value, np.ndarray):
        return [_as_plain(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_as_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _as_plain(v) for k, v in value.items()}
    if np is not None and isinstance(value, (np.integer,)):
        return int(value)
    if np is not None and isinstance(value, (np.floating,)):
        return float(value)
    if np is not None and isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _extract_question(row: Dict[str, Any]) -> str:
    """Search-R1 parquet stores the question under multiple possible keys
    depending on the dataset vintage; try the common ones in order."""
    for key in ("question", "query", "prompt_text"):
        v = row.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()

    # Fall back to the first user turn in the `prompt` chat list.
    prompt = row.get("prompt")
    if isinstance(prompt, (list, tuple)):
        for msg in prompt:
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str) and content.strip():
                    return content.strip()
    return ""


def _extract_answers(row: Dict[str, Any]) -> List[str]:
    """Extract the ground-truth answer list as plain strings."""
    # Preferred: reward_model.ground_truth.target (Search-R1 convention)
    rm = row.get("reward_model")
    if isinstance(rm, dict):
        gt = rm.get("ground_truth")
        if isinstance(gt, dict):
            tgt = gt.get("target")
            if isinstance(tgt, (list, tuple)) and tgt:
                return [str(x) for x in tgt]
        if isinstance(gt, (list, tuple)) and gt:
            return [str(x) for x in gt]
        if isinstance(gt, str) and gt.strip():
            return [gt.strip()]

    # Fall back: golden_answers / answer / answers
    for key in ("golden_answers", "answers", "answer"):
        v = row.get(key)
        if isinstance(v, (list, tuple)) and v:
            return [str(x) for x in v]
        if isinstance(v, str) and v.strip():
            return [v.strip()]
    return []


def _build_prompt(question: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def _process_row(
    row: Dict[str, Any],
    *,
    idx: int,
    split: str,
    fallback_source: str,
) -> Dict[str, Any] | None:
    row = _as_plain(row)
    question = _extract_question(row)
    if not question:
        LOG.warning("Skipping split=%s idx=%s: no question", split, idx)
        return None

    answers = _extract_answers(row)
    if not answers:
        LOG.warning("Skipping split=%s idx=%s: no golden answers", split, idx)
        return None

    ground_truth = {"target": answers}

    raw_ds = row.get("data_source")
    data_source = str(raw_ds) if raw_ds else fallback_source

    env_kwargs = {
        "question":     question,
        "ground_truth": ground_truth,
        "data_source":  data_source,
        "format":       ENV_FORMAT,
        "method":       "em",  # EM by default; shell override swaps to "subem" for HotpotQA
    }

    extra_info = row.get("extra_info")
    if not isinstance(extra_info, dict):
        extra_info = {}
    extra_info.update({
        "split":        split,
        "index":        idx,
        "question":     question,
        "ground_truth": ground_truth,
        "data_source":  data_source,
    })

    record = {
        "data_source":  data_source,
        "prompt":       _build_prompt(question),
        "ability":      ABILITY,
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info":   extra_info,
        "env_kwargs":   env_kwargs,
    }
    return record


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Normalise PeterJinGo/nq_hotpotqa_train parquet files into the "
            "AlphaApollo search_r1 env schema."
        )
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Directory containing {split}.parquet files (e.g. train.parquet, test.parquet).",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to write the normalised parquet files into.",
    )
    parser.add_argument(
        "--splits",
        default="train,test",
        help="Comma-separated splits (matches filename prefix). Default: train,test.",
    )
    parser.add_argument(
        "--fallback_source",
        default="search_r1_nq_hotpotqa",
        help="Used when an input row lacks a data_source field.",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level))

    os.makedirs(args.output_dir, exist_ok=True)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    for split in splits:
        src = os.path.join(args.input_dir, f"{split}.parquet")
        if not os.path.exists(src):
            LOG.warning("Missing %s -- skipping split %r", src, split)
            continue

        LOG.info("Reading %s", src)
        df = pd.read_parquet(src)
        LOG.info("  rows=%d, columns=%s", len(df), list(df.columns))

        records: List[Dict[str, Any]] = []
        for idx, row in df.iterrows():
            processed = _process_row(
                row.to_dict(),
                idx=int(idx),
                split=split,
                fallback_source=args.fallback_source,
            )
            if processed is not None:
                records.append(processed)

        out_path = os.path.join(args.output_dir, f"{split}.parquet")
        out_df = pd.DataFrame.from_records(records)
        out_df.to_parquet(out_path, index=False)
        LOG.info("Wrote %d rows to %s", len(out_df), out_path)

    LOG.info("Done. Point data.train_files / data.val_files at %s", args.output_dir)


if __name__ == "__main__":
    main()
