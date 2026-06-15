"""Reusable visualization script for perturbation prediction runs.

Usage:
    python scripts/visualize_perturbation_run.py [--path PATH] [--tag TAG]

If --path is not given, uses the latest debug20 or full50 output.
"""
import json, re, os, sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def find_latest_output():
    """Find the most recently modified output JSON."""
    base = Path("outputs/perturbation_prediction")
    candidates = list(base.rglob("problem0_steps4_*_output.json"))
    if not candidates:
        print("No output files found!")
        sys.exit(1)
    latest = max(candidates, key=lambda p: p.stat().st_mtime)
    return str(latest)


def analyze_run(path):
    with open(path) as f:
        d = json.load(f)
    steps = d["step_outputs"]
    summary = d["summary"]

    # Per-round scores and methods
    round_scores = {}
    round_methods = {}
    round_sources = {}
    for s in steps:
        if s.get("role") == "policy_candidate_selection":
            r = s["evolving_round"]
            cs = s.get("candidate_selection") or {}
            round_scores[r] = float(s.get("policy_score") or 0)
            round_methods[r] = cs.get("method_name") or cs.get("source") or "?"
            round_sources[r] = cs.get("source") or "?"

    # Stage 2 methods
    method_counter = Counter()
    for s in steps:
        if s.get("role") == "policy" and s.get("step") == 2:
            act = (s.get("policy_actions") or [""])[0]
            m = re.search(r"<python_code>(.*?)</python_code>", act, re.DOTALL)
            if not m:
                m = re.search(r"```python\s*\n(.*?)```", act, re.DOTALL)
            if not m:
                tag_m = re.search(r"<(\w+)>", act)
                method_counter[f"no_code({tag_m.group(1) if tag_m else 'EMPTY'})"] += 1
                continue
            code = m.group(1)
            if "GradientBoosting" in code: method_counter["GBR"] += 1
            elif "KNeighbors" in code: method_counter["KNN"] += 1
            elif "MLP" in code or "MLPRegressor" in code: method_counter["MLP"] += 1
            elif "TruncatedSVD" in code or "SVD" in code: method_counter["SVD"] += 1
            elif "Ridge" in code and ("ensemble" in code.lower() or "average" in code.lower()): method_counter["Ensemble"] += 1
            elif "Ridge" in code: method_counter["Ridge"] += 1
            else: method_counter["other"] += 1

    # Stage 3 outcomes
    s3_outcomes = Counter()
    for s in steps:
        if s.get("role") == "policy" and s.get("step") == 3:
            cr = s.get("checker_result") or {}
            if cr.get("valid"): s3_outcomes["valid"] += 1
            else:
                v = str(cr.get("violations", []))
                if "does not exist" in v: s3_outcomes["hallucinated"] += 1
                elif "prediction_file" in v: s3_outcomes["empty"] += 1
                else: s3_outcomes["other_invalid"] += 1

    # Auto-check stats
    auto_valid, auto_invalid, auto_none = 0, 0, 0
    for s in steps:
        if s.get("role") == "policy" and s.get("step") == 2:
            infos = s.get("infos")
            info = infos[0] if isinstance(infos, list) and infos else (infos if isinstance(infos, dict) else {})
            ti = info.get("tool_infos") if isinstance(info, dict) else None
            found = False
            if isinstance(ti, list):
                for t in ti:
                    if isinstance(t, dict) and t.get("checker_result"):
                        if t["checker_result"].get("valid"): auto_valid += 1
                        else: auto_invalid += 1
                        found = True; break
            if not found:
                auto_none += 1

    return {
        "summary": summary,
        "round_scores": round_scores,
        "round_methods": round_methods,
        "round_sources": round_sources,
        "method_counter": method_counter,
        "s3_outcomes": s3_outcomes,
        "auto_check": {"valid": auto_valid, "invalid": auto_invalid, "none": auto_none},
    }


def visualize(data, output_path, tag=""):
    rs = data["round_scores"]
    rounds = sorted(rs.keys())
    scores = [rs[r] for r in rounds]
    cum_best = list(np.maximum.accumulate(scores))
    n_rounds = len(rounds)
    valid = sum(1 for s in scores if s > 0)
    max_score = max(scores) if scores else 0
    mean_score = np.mean(scores) if scores else 0

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(rounds, scores, "o-", color="#2980b9", alpha=0.7, linewidth=1.2, markersize=5, label="Per-round score")
    ax.plot(rounds, cum_best, "-", color="#e74c3c", linewidth=2.5, alpha=0.9, label="Cumulative best")

    ax.set_xlabel("Evolving Round", fontsize=11)
    ax.set_ylabel("Score (mean_rowwise_pearson)", fontsize=11)
    title = f"T2 Evolution Curve{' — ' + tag if tag else ''}"
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylim(-0.02, max(0.25, max_score * 1.2))
    ax.set_xlim(-0.5, n_rounds - 0.5)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(alpha=0.3)

    # Stats box
    mc = data["method_counter"]
    methods_str = ", ".join(f"{k}×{v}" for k, v in mc.most_common(5))
    s3 = data["s3_outcomes"]
    ac = data["auto_check"]
    stats = (
        f"Valid: {valid}/{n_rounds} ({100*valid//n_rounds}%)\n"
        f"Max: {max_score:.4f}, Mean: {mean_score:.4f}\n"
        f"Methods: {methods_str}\n"
        f"Stage3: valid={s3.get('valid',0)}, fail={s3.get('empty',0)+s3.get('hallucinated',0)+s3.get('other_invalid',0)}\n"
        f"AutoCheck: valid={ac['valid']}, invalid={ac['invalid']}, none={ac['none']}"
    )
    ax.text(0.98, 0.65, stats, transform=ax.transAxes, fontsize=9,
            va="top", ha="right", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.6),
            family="monospace")

    plt.tight_layout()
    plt.savefig(output_path, dpi=130, bbox_inches="tight")
    print(f"Saved: {output_path}")
    plt.close()

    # Print summary to console
    print(f"\n{'='*50}")
    print(f"  Valid: {valid}/{n_rounds} | Max: {max_score:.4f} | Mean: {mean_score:.4f}")
    print(f"  Methods: {methods_str}")
    print(f"  Stage3: {dict(s3)}")
    print(f"  AutoCheck: valid={ac['valid']}, invalid={ac['invalid']}, none={ac['none']}")
    print(f"{'='*50}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default=None, help="Path to output JSON")
    parser.add_argument("--tag", default="", help="Tag for the plot title")
    parser.add_argument("--out", default=None, help="Output PNG path")
    args = parser.parse_args()

    path = args.path or find_latest_output()
    print(f"Analyzing: {path}")
    data = analyze_run(path)

    if args.out:
        out_path = args.out
    else:
        # Auto-generate output name from input path
        parent = Path(path).parent.parent.parent.name  # e.g. perturbation_prediction_debug20
        out_path = f"outputs/{parent}_latest.png"

    visualize(data, out_path, tag=args.tag)
