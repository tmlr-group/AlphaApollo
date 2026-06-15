"""scatter_plot.py — Publication-ready scatter plot from multi-model experiment JSONs.

Reads per-model OE + agentic JSON results from an experiment directory,
validates reproducibility manifests match across all models, and generates
a scatter plot (X=OE pass@k, Y=agentic accuracy) at 600 DPI PNG + vector PDF.

Usage:
    python scatter_plot.py --exp-dir experiments/run-2026-03-24 \\
        --models-config examples/configs/models_example.yaml
    python scatter_plot.py --exp-dir experiments/run-2026-03-24 \\
        --models-config examples/configs/models_example.yaml --oe-k 32

CRITICAL: No alphaapollo imports at module level — alphaapollo.core triggers
ensure_verl_alias() which requires ray.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend before pyplot import
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

# Fields compared across models to validate reproducibility (D-16)
MANIFEST_COMPARE_FIELDS = [
    "temperature",
    "n_samples",
    "seed",
    "dataset_path",
    "dataset_version_hash",
    "prompt_template",
]


class ManifestMismatchError(Exception):
    """Raised when manifest fields differ across models being plotted."""


def validate_manifests(model_jsons: list) -> None:
    """Validate that all model JSONs have identical manifest fields.

    Args:
        model_jsons: list of (label, data_dict) tuples. Each data_dict should
                     contain a "manifest" key with reproducibility fields.

    Raises:
        ManifestMismatchError: If any MANIFEST_COMPARE_FIELDS value differs
                               across models, or if a manifest is missing entirely.
    """
    if not model_jsons:
        return

    ref_label, ref_data = model_jsons[0]
    ref_manifest = ref_data.get("manifest", {})

    mismatches = []

    for label, data in model_jsons[1:]:
        manifest = data.get("manifest", {})

        # If manifest is missing (empty dict from .get with default {}), every
        # field will differ from reference — detect the missing case explicitly.
        if "manifest" not in data:
            for field in MANIFEST_COMPARE_FIELDS:
                mismatches.append((field, ref_label, ref_manifest.get(field), label, "<missing>"))
            continue

        for field in MANIFEST_COMPARE_FIELDS:
            ref_val = ref_manifest.get(field)
            val = manifest.get(field)
            if ref_val != val:
                mismatches.append((field, ref_label, ref_val, label, val))

    if mismatches:
        lines = ["Manifest mismatch detected — refusing to plot apples-to-oranges comparison."]
        lines.append(f"{'Field':<30} {'Model A':<20} {'Value A':<20} {'Model B':<20} {'Value B'}")
        lines.append("-" * 110)
        for field, label_a, val_a, label_b, val_b in mismatches:
            lines.append(f"{field:<30} {str(label_a):<20} {str(val_a):<20} {str(label_b):<20} {str(val_b)}")
        raise ManifestMismatchError("\n".join(lines))


def load_experiment_results(exp_dir: str, models_config: str, oe_k: int = 64) -> list:
    """Load OE + agentic JSON results for all models in models_config.

    Uses sanitize_label from run_multi_model_exp to construct file paths.

    Args:
        exp_dir: Directory containing {label}_oe.json and {label}_agentic.json files.
        models_config: Path to models.yaml config file.
        oe_k: Which pass@k value to use for X-axis (default 64).

    Returns:
        List of dicts with keys: label, oe_passk, agentic_acc, oe_data, ag_data.

    Raises:
        FileNotFoundError: If expected JSON files are missing.
        ManifestMismatchError: If OE manifests differ across models.
    """
    # Import inside function body to defer alphaapollo imports
    from run_multi_model_exp import sanitize_label

    import yaml
    exp_path = Path(exp_dir)

    with open(models_config, "r") as f:
        config = yaml.safe_load(f)

    models = config.get("models", [])
    results = []
    oe_entries = []  # (label, oe_data) for manifest validation

    for model_entry in models:
        label = model_entry["label"]
        safe = sanitize_label(label)

        oe_path = exp_path / f"{safe}_oe.json"
        ag_path = exp_path / f"{safe}_agentic.json"

        with open(oe_path, "r") as f:
            oe_data = json.load(f)
        with open(ag_path, "r") as f:
            ag_data = json.load(f)

        oe_passk = oe_data["pass_at_k"][str(oe_k)]
        agentic_acc = ag_data["agentic_accuracy"]

        oe_entries.append((label, oe_data))
        results.append({
            "label": label,
            "oe_passk": float(oe_passk),
            "agentic_acc": float(agentic_acc),
            "oe_data": oe_data,
            "ag_data": ag_data,
        })

    # Validate manifests are consistent across all OE JSONs
    validate_manifests(oe_entries)

    return results


def plot_scatter(points: list, output_dir: str, oe_k: int = 64) -> None:
    """Generate publication-ready scatter plot from experiment points.

    Outputs scatter.png (600 DPI) and scatter.pdf (vector) in output_dir.

    Args:
        points: list of dicts with keys: label, oe_passk, agentic_acc.
        output_dir: Directory to write scatter.png and scatter.pdf.
        oe_k: k value for X-axis label (e.g. "OE pass@64").
    """
    # Style — seaborn-whitegrid renamed in matplotlib >= 3.6 (pitfall 2)
    try:
        plt.style.use("seaborn-whitegrid")
    except OSError:
        plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(6, 5))
    colors = plt.cm.tab10.colors

    xs = [p["oe_passk"] for p in points]
    ys = [p["agentic_acc"] for p in points]
    labels = [p["label"] for p in points]

    for i, (x, y, label) in enumerate(zip(xs, ys, labels)):
        color = colors[i % len(colors)]
        ax.scatter(x, y, color=color, s=80, zorder=5, label=label)

    # Annotations — use adjustText if available for overlap avoidance (D-10)
    texts = []
    for x, y, label in zip(xs, ys, labels):
        ann = ax.annotate(label, (x, y), xytext=(x + 0.002, y + 0.002), fontsize=8)
        texts.append(ann)

    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax)
    except ImportError:
        pass  # Simple offset already applied above

    ax.set_xlabel(f"OE pass@{oe_k}", fontsize=11)
    ax.set_ylabel("Agentic Accuracy", fontsize=11)
    ax.set_title("Knowledge Boundary vs. Agentic Performance", fontsize=12)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    fig.savefig(str(out_path / "scatter.png"), dpi=600, bbox_inches="tight")
    fig.savefig(str(out_path / "scatter.pdf"), bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Scatter plot written to {out_path / 'scatter.png'} and {out_path / 'scatter.pdf'}")


def main():
    """CLI entrypoint for scatter plot generation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser(
        description=(
            "Generate publication-ready scatter plot from multi-model experiment JSONs. "
            "X-axis: OE pass@k (knowledge boundary). Y-axis: agentic accuracy."
        )
    )
    parser.add_argument(
        "--exp-dir", required=True,
        help="Experiment output directory containing per-model JSON files.",
    )
    parser.add_argument(
        "--models-config", required=True,
        help="Path to models.yaml config (provides model labels and order).",
    )
    parser.add_argument(
        "--oe-k", default=64, type=int,
        help="Which pass@k value to use for the X-axis (default: 64).",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Override output directory for scatter files (defaults to --exp-dir).",
    )
    args = parser.parse_args()

    output_dir = args.output_dir if args.output_dir is not None else args.exp_dir

    logger.info(f"Loading results from {args.exp_dir} ...")
    points = load_experiment_results(args.exp_dir, args.models_config, oe_k=args.oe_k)
    logger.info(f"Loaded {len(points)} model results")

    plot_scatter(points, output_dir, oe_k=args.oe_k)
    logger.info(f"Done. Output: {Path(output_dir) / 'scatter.png'}, {Path(output_dir) / 'scatter.pdf'}")


if __name__ == "__main__":
    main()
