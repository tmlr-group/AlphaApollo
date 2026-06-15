"""Shared evaluation helpers for alphaapollo/eval/ scripts.

Extracted from main_generation.py (lines 259-303) — do NOT import from there
(ray/verl dependency). These functions are standalone and importable without GPU.
"""
import numpy as np
import pandas as pd
from typing import Sequence


def compute_pass_at_k(sample_correct: np.ndarray, ks: Sequence[int]) -> dict:
    """Compute pass@k for given k values.

    Replicates verbatim logic from main_generation.py lines 292-303.

    Args:
        sample_correct: float array of shape (n_questions, n_samples),
                        values 0.0 (wrong) or 1.0 (correct).
        ks: sequence of k values to compute (e.g. [1, 8, 16, 32, 64]).

    Returns:
        dict mapping str(k) -> float accuracy, e.g. {"1": 0.41, "64": 0.77}.
        k is clamped to min(k, n_samples) to handle under-sampled runs.
    """
    results = {}
    n_samples = sample_correct.shape[1]
    for k in ks:
        k_eff = min(k, n_samples)
        top_k = sample_correct[:, :k_eff]
        question_correct = np.any(top_k, axis=1)
        results[str(k)] = float(np.mean(question_correct))
    return results


def load_sample_correct(parquet_path: str) -> tuple:
    """Load rewards parquet, return (sample_correct, question_ids).

    Handles the nested reward structure from main_generation.py:
    rewards[q][s] is either:
      - list of per-step floats: [[r_step1, r_step2, ...]] -> sum across steps
      - scalar float: single-step generation -> use directly

    Correctness threshold: reward_total > 0 (same as main_generation.py).

    Args:
        parquet_path: path to parquet written by main_generation.py.

    Returns:
        sample_correct: np.ndarray of shape (n_questions, n_samples), dtype float.
                        1.0 = correct, 0.0 = wrong or malformed.
        question_ids: list of question identifiers (from 'id' column, or 0..N-1).
    """
    df = pd.read_parquet(parquet_path)
    rewards_lst = df["rewards"].tolist()
    n_questions = len(rewards_lst)
    n_samples = len(rewards_lst[0]) if n_questions > 0 else 0

    sample_rewards = np.zeros((n_questions, n_samples), dtype=float)
    for qi, question_rewards in enumerate(rewards_lst):
        for si, step_rewards in enumerate(question_rewards):
            if isinstance(step_rewards, (list, np.ndarray)):
                total = sum(
                    float(r) for r in step_rewards
                    if isinstance(r, (int, float, np.number))
                )
            elif isinstance(step_rewards, (int, float, np.number)):
                total = float(step_rewards)
            else:
                total = 0.0
            sample_rewards[qi, si] = total

    sample_correct = (sample_rewards > 0).astype(float)
    ids = df["id"].tolist() if "id" in df.columns else list(range(n_questions))
    return sample_correct, ids


def print_markdown_table(headers: list, rows: list) -> None:
    """Print a Markdown-formatted table to stdout.

    Used by compare_models.py and tool_usage_stats.py multi-checkpoint mode.

    Args:
        headers: list of column header strings.
        rows: list of rows, each row is a list of values matching headers length.
    """
    col_widths = [
        max(len(str(h)), max((len(str(r[i])) for r in rows), default=0))
        for i, h in enumerate(headers)
    ]
    header_row = "| " + " | ".join(str(h).ljust(w) for h, w in zip(headers, col_widths)) + " |"
    sep = "| " + " | ".join("-" * w for w in col_widths) + " |"
    print(header_row)
    print(sep)
    for row in rows:
        print("| " + " | ".join(str(v).ljust(w) for v, w in zip(row, col_widths)) + " |")
