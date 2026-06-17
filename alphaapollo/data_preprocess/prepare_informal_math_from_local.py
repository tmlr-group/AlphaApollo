"""Add the `env_kwargs` column an informal_math_training rollout needs to an existing
verl-format math parquet (offline; no HuggingFace download).

The AlphaApollo env-driven rollout reads ``gen_batch.non_tensor_batch['env_kwargs']`` and
the InformalMathTrainingEnv consumes ``question`` / ``ground_truth`` / ``gt_traj`` from it
(``alphaapollo/core/environments/informal_math_training/envs.py``). Generic verl math
parquet (e.g. the gsm8k export) carries ``prompt`` / ``reward_model`` / ``extra_info`` but
not ``env_kwargs``; this script derives it from those existing fields.

Use ``alphaapollo/data_preprocess/prepare_rl_training_data.py`` instead when downloading a
fresh dataset from HuggingFace — it emits ``env_kwargs`` directly. This helper exists for
boxes without network access, reusing a local cached parquet.

Example:
    python -m alphaapollo.data_preprocess.prepare_informal_math_from_local \
        --src_dir ~/data/gsm8k --out_dir ~/data/informal_math_gsm8k --splits train,test
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict

import pandas as pd


def _build_env_kwargs(row: pd.Series) -> Dict[str, Any]:
    # Use an explicit isinstance check, not ``... or {}``: a parquet column can
    # round-trip a dict as a numpy ndarray, and ``ndarray or {}`` raises
    # "ValueError: truth value of an array is ambiguous".
    extra_info = row.get("extra_info")
    extra_info = extra_info if isinstance(extra_info, dict) else {}
    reward_model = row.get("reward_model")
    reward_model = reward_model if isinstance(reward_model, dict) else {}
    return {
        # env reset reads these three (envs.py:76-78); gt_traj is the worked solution
        "question": extra_info.get("question", ""),
        "ground_truth": reward_model.get("ground_truth", ""),
        "gt_traj": extra_info.get("answer", ""),
        "data_source": row.get("data_source", "unknown"),
    }


def convert(src: str, dst: str) -> int:
    df = pd.read_parquet(src)
    df["env_kwargs"] = df.apply(_build_env_kwargs, axis=1)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    df.to_parquet(dst, index=False)
    return len(df)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src_dir", required=True, help="Dir with <split>.parquet inputs")
    parser.add_argument("--out_dir", required=True, help="Dir to write <split>.parquet with env_kwargs")
    parser.add_argument("--splits", default="train,test", help="Comma-separated splits")
    args = parser.parse_args()

    src_dir = os.path.expanduser(args.src_dir)
    out_dir = os.path.expanduser(args.out_dir)
    for split in (s.strip() for s in args.splits.split(",") if s.strip()):
        src = os.path.join(src_dir, f"{split}.parquet")
        dst = os.path.join(out_dir, f"{split}.parquet")
        n = convert(src, dst)
        print(f"wrote {n} rows with env_kwargs -> {dst}")


if __name__ == "__main__":
    main()
