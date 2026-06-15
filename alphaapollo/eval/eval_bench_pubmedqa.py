"""eval_bench_pubmedqa.py — PubMedQA yes/no/maybe pass@1 accuracy (BENCH-02).

Reads output parquet from alphaapollo-test (main_generation.py), computes pass@1
from the rewards column (trusts the verifier's exact-match scoring),
writes a JSON result file with overall accuracy, per-question details,
and benchmark_name="pubmedqa".

NOTE: PubMedQA pqa_labeled has only a 'train' split (1000 examples).
Use data/qiaojin/PubMedQA/train.parquet — there is no test split with labels.

Prerequisite: Run alphaapollo-test with test_bench_pubmedqa.yaml first.
Usage:
    python -m alphaapollo.eval.eval_bench_pubmedqa \\
        --input /path/to/pubmedqa_output.parquet \\
        --output /path/to/pubmedqa_results.json
"""
import argparse
import json
import re
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from alphaapollo.eval._metrics import load_sample_correct, compute_pass_at_k

logger = logging.getLogger(__name__)


def _extract_last_answer(text: str):
    """Extract content of last <answer>...</answer> tag.

    Copied from verifier.py — NOT imported (avoids alphaapollo.core dependency).
    Returns None if no answer tag found.
    """
    if not isinstance(text, str):
        return None
    matches = list(re.finditer(r"<answer>(.*?)</answer>", text, re.DOTALL))
    return matches[-1].group(1).strip() if matches else None


def _get_predicted_answer(history_entry: list):
    """Extract predicted answer from the first sample's last step string.

    history_entry: list[list[str]] — (n_samples, n_steps) structure.
    Reads sample 0 only for the predicted field in details.
    Returns None if history is malformed or answer tag absent.
    """
    try:
        sample_0_steps = history_entry[0]  # first sample
        # Walk steps in reverse to find last answer tag
        for step in reversed(sample_0_steps):
            ans = _extract_last_answer(step)
            if ans is not None:
                return ans
    except (IndexError, TypeError):
        pass
    return None


def _get_ground_truth(df: "pd.DataFrame", row_idx: int):
    """Return ground_truth from parquet if available, else None."""
    for col in ("ground_truth", "answer", "label"):
        if col in df.columns:
            val = df[col].iloc[row_idx]
            return str(val) if val is not None and not (isinstance(val, float) and np.isnan(val)) else None
    return None


def run_eval_bench_pubmedqa(parquet_path: str, output_path: str) -> dict:
    """Compute PubMedQA yes/no/maybe pass@1 accuracy.

    Trusts the alphaapollo-test verifier reward signal directly.
    No re-scoring. PubMedQA uses exact match (yes/no/maybe) so LLM judge is not needed.

    Args:
        parquet_path: Path to output parquet from alphaapollo-test
                      (must have 'rewards' column; PubMedQA train split only).
        output_path: Path to write the JSON result file.

    Returns:
        Result dict: pass_at_1, n_questions, malformed_count, details, benchmark_name.
    """
    df = pd.read_parquet(parquet_path)
    sample_correct, question_ids = load_sample_correct(parquet_path)

    n_questions, n_samples = sample_correct.shape
    rewards_lst = df["rewards"].tolist()
    history_lst = df["history"].tolist() if "history" in df.columns else [None] * n_questions

    pass_at_k_dict = compute_pass_at_k(sample_correct, ks=[1])
    pass_at_1 = pass_at_k_dict["1"]

    malformed_count = 0
    for question_rewards in rewards_lst:
        sample_0_rewards = question_rewards[0] if len(question_rewards) > 0 else []
        if isinstance(sample_0_rewards, (list, np.ndarray)):
            total = sum(float(r) for r in sample_0_rewards if isinstance(r, (int, float, np.number)))
        elif isinstance(sample_0_rewards, (int, float, np.number)):
            total = float(sample_0_rewards)
        else:
            total = 0.0
        if total < 0:
            malformed_count += 1

    details = []
    for qi in range(n_questions):
        correct_sample_0 = bool(sample_correct[qi, 0] > 0)
        predicted = _get_predicted_answer(history_lst[qi]) if history_lst[qi] is not None else None
        ground_truth = _get_ground_truth(df, qi)
        details.append({
            "id": str(question_ids[qi]),
            "correct": correct_sample_0,
            "predicted": predicted,
            "ground_truth": ground_truth,
        })

    result = {
        "pass_at_1": float(pass_at_1),
        "n_questions": int(n_questions),
        "malformed_count": int(malformed_count),
        "details": details,
        "benchmark_name": "pubmedqa",
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"PubMedQA results written to {output_path}: pass@1={pass_at_1:.4f}")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="PubMedQA accuracy: Compute yes/no/maybe pass@1 from alphaapollo-test output parquet."
    )
    parser.add_argument("--input", required=True,
                        help="Path to output parquet from alphaapollo-test (PubMedQA train split)")
    parser.add_argument("--output", required=True,
                        help="Path to write PubMedQA accuracy results JSON")
    args = parser.parse_args()
    result = run_eval_bench_pubmedqa(args.input, args.output)
    print(f"pass@1 = {result['pass_at_1']:.4f}  (n={result['n_questions']}, malformed={result['malformed_count']})")


if __name__ == "__main__":
    main()
