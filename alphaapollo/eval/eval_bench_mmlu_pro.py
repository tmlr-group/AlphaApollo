"""eval_bench_mmlu_pro.py — MMLU-Pro (Health+Biology) MCQ pass@1 accuracy (BENCH-01).

Reads output parquet from alphaapollo-test (main_generation.py), computes pass@1
from the rewards column, writes a JSON result file with overall accuracy,
per-question details, and benchmark_name="mmlu_pro".

Prerequisite: Run alphaapollo-test with MMLU-Pro parquet first.
Usage:
    python -m alphaapollo.eval.eval_bench_mmlu_pro \\
        --input /path/to/mmlu_pro_output.parquet \\
        --output /path/to/mmlu_pro_results.json
"""
import argparse
import json
import logging
from pathlib import Path

from alphaapollo.eval.eval_mcq_accuracy import run_eval_mcq_accuracy

logger = logging.getLogger(__name__)


def run_eval_bench_mmlu_pro(parquet_path: str, output_path: str) -> dict:
    """Compute MMLU-Pro (Health+Biology) MCQ pass@1 accuracy.

    Thin wrapper around run_eval_mcq_accuracy() that injects benchmark_name="mmlu_pro"
    into the result and re-writes the output JSON.

    Args:
        parquet_path: Path to output parquet from alphaapollo-test (must have 'rewards' column).
        output_path: Path to write the JSON result file.

    Returns:
        Result dict: pass_at_1, n_questions, malformed_count, details, benchmark_name.
    """
    result = run_eval_mcq_accuracy(parquet_path, output_path)
    result["benchmark_name"] = "mmlu_pro"
    # Re-write JSON with benchmark_name included
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"MMLU-Pro results written to {output_path}: pass@1={result['pass_at_1']:.4f}")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="MMLU-Pro accuracy: Compute MCQ pass@1 accuracy from alphaapollo-test output parquet."
    )
    parser.add_argument("--input", required=True,
                        help="Path to output parquet from alphaapollo-test")
    parser.add_argument("--output", required=True,
                        help="Path to write MMLU-Pro accuracy results JSON")
    args = parser.parse_args()
    result = run_eval_bench_mmlu_pro(args.input, args.output)
    print(f"pass@1 = {result['pass_at_1']:.4f}  (n={result['n_questions']}, malformed={result['malformed_count']})")


if __name__ == "__main__":
    main()
