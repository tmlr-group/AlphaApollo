"""Prepare PubMedQA (pqa_labeled) data for training/evaluation.

This script downloads the PubMedQA pqa_labeled dataset
(``qiaojin/PubMedQA``, config ``pqa_labeled``) from HuggingFace Hub,
normalises each sample to the structure expected by the AlphaApollo medical
environment, and saves the processed rows as parquet files.

Key differences from MCQ adapters:
- Open-ended format: ``ground_truth`` is ``"yes"`` / ``"no"`` / ``"maybe"``
  (from ``final_decision`` field), not a single answer letter.
- Prompt includes the abstract text from ``context["contexts"]`` (list of
  paragraph strings), concatenated with the question.
- Only the ``train`` split exists in ``pqa_labeled`` (all 1000 examples).
- No MCQ options — this is a yes/no/maybe classification task.
- ``env_kwargs["format"]`` is ``"open_ended"``.

Example usage::

    python -m alphaapollo.data_preprocess.prepare_medical_pubmedqa \\
        --data_source qiaojin/PubMedQA

    python -m alphaapollo.data_preprocess.prepare_medical_pubmedqa \\
        --data_source qiaojin/PubMedQA \\
        --splits train \\
        --local_dir ./data/medical/pubmedqa

The script is intentionally defensive: it validates ``final_decision`` is one
of the allowed values and skips rows that miss required information.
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

OE_SYSTEM_PROMPT = (
    "You are a medical expert. Read the abstract and question carefully, "
    "then answer yes, no, or maybe based on the evidence provided. "
    "Output your final answer inside answer tags, for example: "
    "<answer>yes</answer>"
)
SYSTEM_PROMPT = OE_SYSTEM_PROMPT  # alias for compatibility
ABILITY = "medical"

LOG = logging.getLogger(__name__)

_VALID_DECISIONS = frozenset({"yes", "no", "maybe"})


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def _build_pubmedqa_prompt(abstract_contexts: list, question: str) -> List[Dict[str, str]]:
    """Build the conversation prompt with abstract + question.

    Args:
        abstract_contexts: List of abstract paragraph strings from
            ``context["contexts"]``.
        question: The research question string.

    Returns:
        Two-element list: system message followed by user message.
    """
    abstract_text = "\n".join(str(c).strip() for c in abstract_contexts if c)
    if abstract_text:
        user_content = f"Abstract:\n{abstract_text}\n\nQuestion: {question}"
    else:
        user_content = question
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content.strip()},
    ]


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------


def process_example(
    example: Dict[str, Any],
    *,
    idx: int,
    split: str,
    data_source: str,
) -> Optional[Dict[str, Any]]:
    """Convert a raw PubMedQA pqa_labeled example into the AlphaApollo schema.

    Args:
        example: A single row from the HuggingFace dataset.
        idx: Row index within the split (used for logging and extra_info).
        split: Dataset split name (e.g. ``"train"``).
        data_source: HuggingFace repo ID (e.g. ``"qiaojin/PubMedQA"``).

    Returns:
        Processed record dict, or ``None`` if the example should be skipped.
    """
    question = (example.get("question") or "").strip()
    if not question:
        LOG.warning("Skipping index %s (split=%s): missing question", idx, split)
        return None

    final_decision = (example.get("final_decision") or "").strip().lower()
    if final_decision not in _VALID_DECISIONS:
        LOG.warning(
            "Skipping index %s (split=%s): invalid final_decision %r",
            idx,
            split,
            final_decision,
        )
        return None

    ground_truth = final_decision  # already lowercase "yes" / "no" / "maybe"

    # Extract abstract paragraphs from nested context dict
    ctx = example.get("context") or {}
    if isinstance(ctx, dict):
        abstract_contexts = ctx.get("contexts") or []
    elif isinstance(ctx, list):
        abstract_contexts = ctx
    else:
        abstract_contexts = []

    prompt = _build_pubmedqa_prompt(abstract_contexts, question)
    user_content = prompt[1]["content"]

    pubid = example.get("pubid", idx)

    extra_info = {
        "split": split,
        "index": idx,
        "question": question,
        "ground_truth": ground_truth,
        "gt_traj": "",
        "data_source": data_source,
        "pubid": pubid,
    }

    env_kwargs = {
        "question": user_content,
        "ground_truth": ground_truth,
        "gt_traj": "",
        "data_source": data_source,
        "format": "open_ended",
    }

    # Collect optional metadata fields
    metadata: Optional[Dict[str, Any]] = {}
    if example.get("long_answer"):
        metadata["long_answer"] = example["long_answer"]
    ctx_data = example.get("context") or {}
    if isinstance(ctx_data, dict) and ctx_data.get("meshes"):
        metadata["meshes"] = ctx_data["meshes"]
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
# CLI argument parsing
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and normalise PubMedQA pqa_labeled dataset."
    )
    parser.add_argument(
        "--data_source",
        default="qiaojin/PubMedQA",
        help="HuggingFace dataset repository ID (default: qiaojin/PubMedQA).",
    )
    parser.add_argument(
        "--splits",
        default="train",
        help="Comma-separated list of dataset splits to export (default: train).",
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


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------


def main() -> None:
    from datasets import load_dataset  # noqa: PLC0415 — lazy import; not needed for unit tests
    from verl.utils.hdfs_io import copy, makedirs  # noqa: PLC0415 — lazy import

    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level))

    hf_repo_id = args.data_source
    LOG.info("Loading dataset '%s' (config: pqa_labeled)", hf_repo_id)
    dataset_dict = load_dataset(hf_repo_id, "pqa_labeled")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if not splits:
        splits = list(dataset_dict.keys())

    local_dir = os.path.expanduser(args.local_dir)
    os.makedirs(os.path.join(local_dir, hf_repo_id), exist_ok=True)

    processed_files: list = []
    for split in splits:
        if split not in dataset_dict:
            LOG.warning("Split '%s' not found in dataset", split)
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
        except Exception as exc:  # pragma: no cover
            LOG.error("Failed to copy to HDFS: %s", exc)


if __name__ == "__main__":
    main()
