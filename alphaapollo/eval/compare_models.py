"""compare_models.py — Cross-model comparison table (EVAL-05).

Reads OE pass@k JSON files for up to four named models (Instruct Baseline,
Standard RL, RAG Baseline, Med-Agent-R1), prints a Markdown comparison table
to stdout, and saves the raw numbers as JSON.

Usage:
    python -m alphaapollo.eval.compare_models \\
        --instruct    /path/to/instruct_oe_passk.json \\
        --standard-rl /path/to/std_rl_oe_passk.json \\
        --rag         /path/to/rag_oe_passk.json \\
        --med-agent   /path/to/med_agent_oe_passk.json \\
        --output      /path/to/comparison.json \\
        --ks 1 8 16 32 64
"""
import argparse
import json
import logging
from pathlib import Path

from alphaapollo.eval._metrics import print_markdown_table

logger = logging.getLogger(__name__)

DEFAULT_KS = [1, 8, 16, 32, 64]

# Display name mapping for model keys
MODEL_DISPLAY_NAMES = {
    "instruct": "Instruct",
    "standard_rl": "Standard RL",
    "rag": "RAG Baseline",
    "med_agent": "Med-Agent-R1",
}


def _load_oe_passk_json(path: str, ks: list) -> dict:
    """Load an OE pass@k JSON and validate required pass@k keys are present.

    Args:
        path: path to OE pass@k JSON from eval_oe_passk.py.
        ks: list of int k values that must be present as string keys.

    Returns:
        The pass_at_k dict from the JSON.

    Raises:
        KeyError: if 'pass_at_k' key absent or a required k-string key missing.
        FileNotFoundError: if file does not exist.
    """
    with open(path) as f:
        data = json.load(f)

    if "pass_at_k" not in data:
        raise KeyError(
            f"Required key 'pass_at_k' not found in OE pass@k JSON: {path}"
        )

    pak = data["pass_at_k"]
    for k in ks:
        k_str = str(k)
        if k_str not in pak:
            raise KeyError(
                f"Required k={k} (key '{k_str}') not found in 'pass_at_k' dict "
                f"in file: {path}. Available keys: {list(pak.keys())}"
            )
    return pak


def run_compare_models(model_paths: dict, output_path: str, ks: list = None) -> dict:
    """Compare pass@k across multiple models, print table, write JSON.

    Args:
        model_paths: dict mapping model key -> path to Track B JSON.
                     Supported keys: "instruct", "standard_rl", "rag", "med_agent".
                     Missing keys are silently skipped (allows partial comparisons).
        output_path: path to write the comparison JSON.
        ks: list of int k values to include. Defaults to [1, 8, 16, 32, 64].

    Returns:
        Result dict with "models" list, each entry {"name": str, "pass_at_k": dict}.
    """
    if ks is None:
        ks = DEFAULT_KS

    # Ordered list of keys — preserves paper row order
    model_order = ["instruct", "standard_rl", "rag", "med_agent"]
    models_data = []

    for key in model_order:
        path = model_paths.get(key)
        if path is None:
            continue
        pak = _load_oe_passk_json(path, ks=ks)
        models_data.append({
            "name": MODEL_DISPLAY_NAMES.get(key, key),
            "pass_at_k": {str(k): float(pak[str(k)]) for k in ks},
        })

    result = {"models": models_data}

    # Print Markdown table to stdout
    headers = ["Model"] + [f"pass@{k}" for k in ks]
    rows = []
    for m in models_data:
        row = [m["name"]] + [f"{m['pass_at_k'][str(k)]:.4f}" for k in ks]
        rows.append(row)
    print_markdown_table(headers, rows)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    logger.info(f"Comparison table written to {output_path} with {len(models_data)} models.")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Cross-model pass@k comparison table from Track B JSON files."
    )
    parser.add_argument("--instruct", default=None,
                        help="OE pass@k JSON for Instruct Baseline")
    parser.add_argument("--standard-rl", dest="standard_rl", default=None,
                        help="OE pass@k JSON for Standard RL")
    parser.add_argument("--rag", default=None,
                        help="OE pass@k JSON for RAG Baseline")
    parser.add_argument("--med-agent", dest="med_agent", default=None,
                        help="OE pass@k JSON for Med-Agent-R1")
    parser.add_argument("--output", required=True,
                        help="Path to write comparison JSON")
    parser.add_argument("--ks", nargs="+", type=int, default=DEFAULT_KS,
                        help="k values to include in table (default: 1 8 16 32 64)")
    args = parser.parse_args()

    model_paths = {}
    if args.instruct:
        model_paths["instruct"] = args.instruct
    if args.standard_rl:
        model_paths["standard_rl"] = args.standard_rl
    if args.rag:
        model_paths["rag"] = args.rag
    if args.med_agent:
        model_paths["med_agent"] = args.med_agent

    if not model_paths:
        parser.error("At least one model flag (--instruct, --standard-rl, --rag, --med-agent) is required.")

    run_compare_models(model_paths, args.output, ks=args.ks)


if __name__ == "__main__":
    main()
