"""eval_oe_passk.py — Open-Ended pass@k curve (EVAL-02).

Reads output parquet from main_generation.py, computes pass@k for the given k
values, writes a JSON result file with overall pass@k table and per-question
details. The output JSON is also the input for label_inscope.py (EVAL-03) and
compare_models.py (EVAL-05).

Usage:
    python -m alphaapollo.eval.eval_oe_passk \\
        --input /path/to/output.parquet \\
        --output /path/to/oe_passk_results.json \\
        --ks 1 8 16 32 64
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np

from alphaapollo.eval._metrics import load_sample_correct, compute_pass_at_k

logger = logging.getLogger(__name__)

DEFAULT_KS = [1, 8, 16, 32, 64]


def run_eval_oe_passk(parquet_path: str, output_path: str, ks: list = None) -> dict:
    """Compute OE pass@k curve from a main_generation.py output parquet.

    Args:
        parquet_path: Path to the parquet file (must have 'rewards' column;
                      optional 'id' column for question identifiers).
        output_path: Path to write the OE pass@k results JSON.
        ks: List of k values to compute. Defaults to [1, 8, 16, 32, 64].
            k values > n_samples are silently clamped.

    Returns:
        Result dict matching the locked OE pass@k JSON format from 04-CONTEXT.md.
    """
    if ks is None:
        ks = DEFAULT_KS

    sample_correct, question_ids = load_sample_correct(parquet_path)
    n_questions, n_samples = sample_correct.shape

    # Warn if any requested k exceeds available samples
    for k in ks:
        if k > n_samples:
            logger.warning(
                f"Requested k={k} exceeds available n_samples={n_samples}. "
                f"Result for k={k} is equivalent to pass@{n_samples}."
            )

    pass_at_k_dict = compute_pass_at_k(sample_correct, ks=ks)

    # Determine "pass_at_top_k" for each question using max(ks)
    # For the paper use case (ks=[1,8,16,32,64]), max_k=64 -> "pass@64"
    max_k = max(ks)
    max_k_eff = min(max_k, n_samples)
    top_k_slice = sample_correct[:, :max_k_eff]
    pass_at_max_k_per_question = np.any(top_k_slice, axis=1)  # shape (n_questions,)

    # Build per-question details
    details = []
    for qi in range(n_questions):
        correctness_list = [int(sample_correct[qi, si]) for si in range(n_samples)]
        n_correct = int(np.sum(sample_correct[qi, :]))
        details.append({
            "id": str(question_ids[qi]),
            "pass_at_64": bool(pass_at_max_k_per_question[qi]),
            "n_correct": n_correct,
            "correctness": correctness_list,
        })

    result = {
        "pass_at_k": pass_at_k_dict,
        "n_questions": int(n_questions),
        "n_samples": int(n_samples),
        "details": details,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    curve_str = " | ".join(f"pass@{k}={v:.4f}" for k, v in sorted(
        result["pass_at_k"].items(), key=lambda x: int(x[0])
    ))
    logger.info(f"OE pass@k results written to {output_path}: {curve_str}")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="OE pass@k: Compute open-ended pass@k curve from main_generation.py output parquet."
    )
    parser.add_argument("--input", required=True,
                        help="Path to output parquet from main_generation.py")
    parser.add_argument("--output", required=True,
                        help="Path to write OE pass@k results JSON")
    parser.add_argument("--ks", nargs="+", type=int, default=DEFAULT_KS,
                        help="k values for pass@k (default: 1 8 16 32 64)")
    args = parser.parse_args()
    result = run_eval_oe_passk(args.input, args.output, ks=args.ks)
    print("pass@k curve:")
    for k in sorted(result["pass_at_k"].keys(), key=int):
        print(f"  pass@{k} = {result['pass_at_k'][k]:.4f}")


if __name__ == "__main__":
    main()
