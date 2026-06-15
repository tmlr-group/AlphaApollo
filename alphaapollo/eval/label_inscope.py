"""label_inscope.py — In/Out-Scope question labeling (EVAL-03).

Reads an OE pass@k JSON produced by eval_oe_passk.py, applies the Yue et al. 2025
binary threshold: pass@64 == 0 -> out_of_scope, else -> in_scope.
Writes a label JSON file per question.

Usage:
    python -m alphaapollo.eval.label_inscope \\
        --input /path/to/oe_passk_results.json \\
        --output /path/to/inscope_labels.json
"""
import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def run_label_inscope(oe_passk_json_path: str, output_path: str) -> dict:
    """Label each question as in_scope or out_scope using pass@64 threshold.

    Binary threshold (Yue et al. 2025):
      - pass_at_64 == False -> "out_scope"  (model never solved this in 64 attempts)
      - pass_at_64 == True  -> "in_scope"   (model solved at least once in 64 attempts)

    Args:
        oe_passk_json_path: Path to OE pass@k JSON from eval_oe_passk.py.
                            Must contain a "details" array with entries having
                            "id", "pass_at_64" (bool), and "n_correct" (int).
        output_path: Path to write the label JSON.

    Returns:
        Result dict with n_in_scope, n_out_scope, and labels array.
    """
    with open(oe_passk_json_path) as f:
        oe_result = json.load(f)

    details = oe_result.get("details", [])
    n_samples = oe_result.get("n_samples", None)

    labels = []
    n_in_scope = 0
    n_out_scope = 0

    for entry in details:
        question_id = entry["id"]
        pass_at_top = bool(entry["pass_at_64"])
        n_correct = int(entry["n_correct"])

        # Compute fractional pass_at_64 (n_correct / n_samples)
        # If n_samples not available, use 0.0 or 1.0 based on bool
        if n_samples and n_samples > 0:
            pass_at_64_float = float(n_correct) / float(n_samples)
        else:
            pass_at_64_float = 1.0 if pass_at_top else 0.0

        label = "in_scope" if pass_at_top else "out_scope"
        if pass_at_top:
            n_in_scope += 1
        else:
            n_out_scope += 1

        labels.append({
            "id": str(question_id),
            "label": label,
            "pass_at_64": float(pass_at_64_float),
            "n_correct": n_correct,
        })

    result = {
        "n_in_scope": n_in_scope,
        "n_out_scope": n_out_scope,
        "labels": labels,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    total = len(labels)
    logger.info(
        f"Scope labels written to {output_path}: "
        f"{n_in_scope}/{total} in_scope, {n_out_scope}/{total} out_scope"
    )
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Label questions as in_scope / out_scope using OE pass@k pass@64 threshold."
    )
    parser.add_argument("--input", required=True,
                        help="Path to OE pass@k JSON from eval_oe_passk.py")
    parser.add_argument("--output", required=True,
                        help="Path to write in/out-scope label JSON")
    args = parser.parse_args()
    result = run_label_inscope(args.input, args.output)
    print(f"In-scope:  {result['n_in_scope']}")
    print(f"Out-scope: {result['n_out_scope']}")


if __name__ == "__main__":
    main()
