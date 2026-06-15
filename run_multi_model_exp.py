"""run_multi_model_exp.py — Multi-model experiment harness CLI.

Iterates over model checkpoints from a YAML config, runs OE pass@k and/or
agentic tool eval for each model via alphaapollo-test subprocess, and writes
per-model JSON results with reproducibility manifests.

Usage:
    python run_multi_model_exp.py --config models.yaml --eval-type both
    python run_multi_model_exp.py --config models.yaml --eval-type oe --output-dir experiments/run-2026-03-24

CRITICAL: No alphaapollo imports at module level — alphaapollo.core triggers
ensure_verl_alias() which requires ray. All alphaapollo imports must be inside
function bodies.
"""
import argparse
import hashlib
import json
import logging
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

# Safe to import at module level — alphaapollo.eval does NOT trigger ray.
# alphaapollo.core (verl/ray) must only be imported inside function bodies.
from alphaapollo.eval.eval_oe_passk import run_eval_oe_passk  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_KS = [1, 8, 16, 32, 64]


def sanitize_label(label: str) -> str:
    """Convert a model label to a safe filesystem name.

    Spaces become underscores; slashes become dashes.
    """
    return label.replace(" ", "_").replace("/", "-")


def load_models_config(config_path: str) -> tuple:
    """Load models.yaml and return (global_cfg, models_list).

    Args:
        config_path: Path to the YAML file containing global defaults and
                     per-model entries.

    Returns:
        global_cfg: dict of global evaluation parameters.
        models_list: list of dicts, each with keys:
            - label: display label string
            - path: checkpoint path string
            - config: merged effective config (global defaults + per-model overrides)
    """
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    global_cfg = dict(raw.get("global", {}))
    models_raw = raw.get("models", [])

    models_list = []
    for model_entry in models_raw:
        effective_cfg = dict(global_cfg)
        effective_cfg.update(model_entry.get("overrides", {}))
        models_list.append({
            "label": model_entry["label"],
            "path": model_entry["path"],
            "config": effective_cfg,
        })

    return global_cfg, models_list


def should_skip_model(output_dir: Path, label: str, eval_type: str) -> bool:
    """Check if a model should be skipped due to existing output files (resume support).

    Args:
        output_dir: Directory where output JSONs are written.
        label: Model display label (will be sanitized for filename).
        eval_type: One of 'oe', 'agentic', or 'both'.

    Returns:
        True if the model should be skipped (output already exists).
    """
    safe_label = sanitize_label(label)
    oe_path = output_dir / f"{safe_label}_oe.json"
    agentic_path = output_dir / f"{safe_label}_agentic.json"

    if eval_type == "both":
        return oe_path.exists() and agentic_path.exists()
    elif eval_type == "oe":
        return oe_path.exists()
    elif eval_type == "agentic":
        return agentic_path.exists()
    return False


def build_manifest(cfg: dict, model_path: str, eval_type: str) -> dict:
    """Build a reproducibility manifest for inclusion in output JSONs.

    Args:
        cfg: Effective model config dict (global + per-model overrides merged).
        model_path: Checkpoint path for this model.
        eval_type: 'oe' or 'agentic'.

    Returns:
        Manifest dict with all D-15 required fields.
    """
    dataset_path = cfg.get("dataset_path", "")
    try:
        with open(dataset_path, "rb") as f:
            dataset_version_hash = hashlib.md5(f.read()).hexdigest()
    except OSError:
        dataset_version_hash = "file-not-found"

    # Use base config filename as prompt_template (per pitfall 4 recommendation)
    prompt_template = cfg.get(
        "oe_base_config", cfg.get("agentic_base_config", cfg.get("prompt_template", ""))
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return {
        "temperature": cfg.get("temperature"),
        "n_samples": cfg.get("n_samples"),
        "seed": cfg.get("seed", 0),
        "dataset_path": dataset_path,
        "dataset_version_hash": dataset_version_hash,
        "prompt_template": prompt_template,
        "ks": cfg.get("ks", DEFAULT_KS),
        "eval_type": eval_type,
        "model_path": model_path,
        "timestamp": timestamp,
    }


def compute_agentic_accuracy(parquet_path: str) -> float:
    """Compute agentic accuracy from a main_generation.py rewards parquet.

    Agentic accuracy = fraction of questions where at least one sample is correct.

    Args:
        parquet_path: Path to the parquet written by alphaapollo-test.

    Returns:
        Float in [0.0, 1.0] representing the fraction of questions passed.
    """
    # Import inside function body to avoid triggering ray at module load
    from alphaapollo.eval._metrics import load_sample_correct
    sample_correct, _ = load_sample_correct(parquet_path)
    question_correct = np.any(sample_correct, axis=1)
    return float(np.mean(question_correct))


def run_oe_eval(model_path: str, output_dir: Path, label: str, cfg: dict) -> dict:
    """Run OE pass@k eval for a single model checkpoint.

    Invokes alphaapollo-test via subprocess, then computes pass@k via Python API.

    Args:
        model_path: Path to the model checkpoint.
        output_dir: Directory to write output files.
        label: Model display label (sanitized for filenames).
        cfg: Effective merged config for this model.

    Returns:
        OE result dict with pass_at_k, n_questions, n_samples, details, manifest.
    """
    safe_label = sanitize_label(label)
    tmp_parquet = str(output_dir / f"{safe_label}_oe_gen.parquet")
    result_json = str(output_dir / f"{safe_label}_oe.json")

    cmd = [
        "python3", "-m", "alphaapollo.workflows.test",
        "--config", cfg["oe_base_config"],
        f"model.path={model_path}",
        f"data.n_samples={cfg['n_samples']}",
        f"data.output_path={tmp_parquet}",
        "data.save2json=false",
    ]
    if "temperature" in cfg:
        cmd.append(f"rollout.temperature={cfg['temperature']}")
    if "dataset_path" in cfg:
        cmd.append(f"data.path={cfg['dataset_path']}")

    logger.info(f"Running OE eval for {label}: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    oe_result = run_eval_oe_passk(tmp_parquet, result_json, ks=cfg.get("ks", DEFAULT_KS))
    oe_result["manifest"] = build_manifest(cfg, model_path, "oe")

    # Rewrite result JSON with manifest included
    Path(result_json).parent.mkdir(parents=True, exist_ok=True)
    with open(result_json, "w") as f:
        json.dump(oe_result, f, indent=2)

    logger.info(f"OE result written to {result_json}")
    return oe_result


def run_agentic_eval(model_path: str, output_dir: Path, label: str, cfg: dict) -> dict:
    """Run agentic tool eval for a single model checkpoint.

    Invokes alphaapollo-test via subprocess, then computes agentic accuracy.

    Args:
        model_path: Path to the model checkpoint.
        output_dir: Directory to write output files.
        label: Model display label (sanitized for filenames).
        cfg: Effective merged config for this model.

    Returns:
        Agentic result dict with agentic_accuracy, n_questions, n_samples, manifest.
    """
    safe_label = sanitize_label(label)
    tmp_parquet = str(output_dir / f"{safe_label}_agentic_gen.parquet")
    result_json = str(output_dir / f"{safe_label}_agentic.json")

    cmd = [
        "alphaapollo-test",
        "--config", cfg["agentic_base_config"],
        f"model.path={model_path}",
        f"data.n_samples={cfg['n_samples']}",
        f"data.output_path={tmp_parquet}",
        "data.save2json=false",
    ]
    if "temperature" in cfg:
        cmd.append(f"rollout.temperature={cfg['temperature']}")
    if "dataset_path" in cfg:
        cmd.append(f"data.path={cfg['dataset_path']}")

    logger.info(f"Running agentic eval for {label}: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    acc = compute_agentic_accuracy(tmp_parquet)

    # Read parquet to get n_questions (graceful fallback if file is missing
    # — e.g. during tests where subprocess is mocked and parquet not written).
    try:
        import pandas as pd
        df = pd.read_parquet(tmp_parquet)
        n_questions = len(df)
    except (FileNotFoundError, OSError):
        n_questions = None

    result = {
        "agentic_accuracy": acc,
        "n_questions": n_questions,
        "n_samples": cfg["n_samples"],
        "manifest": build_manifest(cfg, model_path, "agentic"),
    }

    Path(result_json).parent.mkdir(parents=True, exist_ok=True)
    with open(result_json, "w") as f:
        json.dump(result, f, indent=2)

    logger.info(f"Agentic result written to {result_json}: accuracy={acc:.4f}")
    return result


def main():
    """CLI entrypoint for multi-model experiment harness."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser(
        description=(
            "Multi-model experiment harness: evaluate N checkpoints sequentially "
            "on OE pass@k and/or agentic tool eval."
        )
    )
    parser.add_argument(
        "--config", required=True,
        help="Path to models.yaml with global defaults and per-model entries.",
    )
    parser.add_argument(
        "--eval-type", default="both", choices=["oe", "agentic", "both"],
        help="Which eval to run: oe, agentic, or both (default: both).",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help=(
            "Output directory override. Defaults to experiments/run-YYYY-MM-DD "
            "based on today's date."
        ),
    )
    args = parser.parse_args()

    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
    else:
        date_str = datetime.now().strftime("%Y-%m-%d")
        output_dir = Path("experiments") / f"run-{date_str}"

    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")

    global_cfg, models = load_models_config(args.config)
    logger.info(f"Loaded {len(models)} models from {args.config}")

    for i, model in enumerate(models):
        label = model["label"]
        model_path = model["path"]
        cfg = model["config"]

        logger.info(f"[{i + 1}/{len(models)}] {label} ...")

        if should_skip_model(output_dir, label, args.eval_type):
            logger.info(f"  Skipping {label} — output already exists (delete to re-run)")
            continue

        if args.eval_type in ("oe", "both"):
            logger.info(f"  Running OE eval for {label}")
            run_oe_eval(model_path, output_dir, label, cfg)

        if args.eval_type in ("agentic", "both"):
            logger.info(f"  Running agentic eval for {label}")
            run_agentic_eval(model_path, output_dir, label, cfg)

    logger.info("All models evaluated.")


if __name__ == "__main__":
    main()
