"""Prepare Search-R1 parquet files for AlphaApollo's env_kwargs contract."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download


def process_row(row: pd.Series, split: str) -> pd.Series:
    question = str(row.get("question", ""))
    reward_model = row.get("reward_model")
    if isinstance(reward_model, dict) and "ground_truth" in reward_model:
        ground_truth = reward_model["ground_truth"]
    else:
        ground_truth = row.get("golden_answers", [])
    data_source = str(row.get("data_source", "search"))
    return pd.Series(
        {
            "data_source": data_source,
            "prompt": [
                {
                    "role": "system",
                    "content": "You are a helpful and harmless assistant.",
                },
                {"role": "user", "content": question},
            ],
            "ability": row.get("ability"),
            "reward_model": reward_model,
            "extra_info": {
                "index": row.name,
                "question": question,
                "split": split,
            },
            "env_kwargs": {
                "ground_truth": ground_truth,
                "question": question,
                "data_source": data_source,
            },
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="PeterJinGo/nq_hotpotqa_train")
    parser.add_argument("--local-dir", default="~/data/searchR1_processed_direct")
    args = parser.parse_args()
    destination = Path(args.local_dir).expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        source = hf_hub_download(
            repo_id=args.repo_id,
            filename=f"{split}.parquet",
            repo_type="dataset",
        )
        frame = pd.read_parquet(source)
        processed = frame.apply(process_row, axis=1, split=split)
        processed.to_parquet(destination / f"{split}.parquet", index=False)


if __name__ == "__main__":
    main()
