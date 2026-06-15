"""eval_bench_medmcqa.py — MedMCQA MCQ pass@1 accuracy (BENCH-03).

Reads output parquet from alphaapollo-test (main_generation.py), computes pass@1
from the rewards column, writes a JSON result file with overall accuracy,
per-question details, and benchmark_name="medmcqa".

WARNING: MedMCQA test split has no ground_truth (cop=null). Use train or
validation split. Using the test split will produce pass@1=0.0.

Prerequisite: Run alphaapollo-test with MedMCQA parquet first.
Usage:
    python -m alphaapollo.eval.eval_bench_medmcqa \\
        --input /path/to/medmcqa_output.parquet \\
        --output /path/to/medmcqa_results.json
"""
import argparse
import json
import logging
from pathlib import Path

from alphaapollo.eval.eval_mcq_accuracy import run_eval_mcq_accuracy

logger = logging.getLogger(__name__)


def run_eval_bench_medmcqa(parquet_path: str, output_path: str) -> dict:
    """Compute MedMCQA MCQ pass@1 accuracy.

    Thin wrapper around run_eval_mcq_accuracy() that injects benchmark_name="medmcqa"
    into the result and re-writes the output JSON.

    Args:
        parquet_path: Path to output parquet from alphaapollo-test (must have 'rewards' column).
            Use train or validation split — MedMCQA test split has no ground_truth
            (cop=null); pass@1 will be 0.0 if test split is used.
        output_path: Path to write the JSON result file.

    Returns:
        Result dict: pass_at_1, n_questions, malformed_count, details, benchmark_name.
    """
    result = run_eval_mcq_accuracy(parquet_path, output_path)
    result["benchmark_name"] = "medmcqa"
    # Re-write JSON with benchmark_name included
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"MedMCQA results written to {output_path}: pass@1={result['pass_at_1']:.4f}")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="MedMCQA accuracy: Compute MCQ pass@1 accuracy from alphaapollo-test output parquet."
    )
    parser.add_argument("--input", required=True,
                        help="Path to output parquet from alphaapollo-test (train or validation split)")
    parser.add_argument("--output", required=True,
                        help="Path to write MedMCQA accuracy results JSON")
    args = parser.parse_args()
    result = run_eval_bench_medmcqa(args.input, args.output)
    print(f"pass@1 = {result['pass_at_1']:.4f}  (n={result['n_questions']}, malformed={result['malformed_count']})")


if __name__ == "__main__":
    main()
