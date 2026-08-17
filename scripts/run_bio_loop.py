"""Run the Apollo-Bio LLM <-> Virtual Cell loop.

    python scripts/run_bio_loop.py --task gene \
        --adata examples/bio/data/gene_mini.h5ad \
        --model-dir examples/bio/models/state_replogle/fewshot/k562 \
        --vc fake --rounds 3

`--proposer random` is the baseline: a seeded walk over the candidates, which is
what the earlier runs used. `--proposer claude` hands each round's context to a
Claude subagent, so one command produces a whole LLM-driven run and its summary.

`--mode listed` prints the candidates and asks for the best-predicted one -- a
closed benchmark of the Virtual Cell. `--mode open` withholds them and asks for
the largest real response, which is a discovery task over the whole scorable set.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaapollo.workflows.bio import (  # noqa: E402
    MODES,
    PRESETS,
    external_proposer,
    fake_predict,
    make_task,
    random_proposer,
    released_predict,
    run_loop,
    state_predict,
)
from scripts.bio_weights import checkpoint_perturbations  # noqa: E402

PREDICTORS = {"fake": fake_predict, "released": released_predict, "real": state_predict}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(PRESETS), required=True)
    parser.add_argument("--adata", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("."))
    parser.add_argument("--vc", choices=tuple(PREDICTORS), default="fake")
    parser.add_argument("--proposer", choices=("random", "external"), default="random")
    parser.add_argument(
        "--agent",
        default="claude_code",
        help="external agent to drive; native codex is rejected because its tools cannot "
        "be denied, while codex_via_pi is supported through pi's exclusive tool mode",
    )
    parser.add_argument("--proposer-model", default="sonnet")
    parser.add_argument("--mode", choices=MODES, default="listed")
    parser.add_argument(
        "--system",
        default="",
        help='what was perturbed, e.g. "C32, a BRAF-mutant melanoma line"; '
        "the context says it is unstated rather than omitting it",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/bio"))
    args = parser.parse_args()

    run_id = f"abio_{date.today():%Y%m%d}_{uuid.uuid4().hex[:4]}"
    run_dir = args.out / run_id / args.task
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=False)
    summary_path = run_dir / "summary.json"

    task = make_task(
        args.task,
        args.adata,
        args.model_dir,
        mode=args.mode,
        system=args.system,
        trained=checkpoint_perturbations(args.model_dir),
    )
    if args.proposer == "random":
        propose = random_proposer(task, seed=args.seed)
        proposer_name = "random"
    else:
        propose = external_proposer(agent=args.agent, model=args.proposer_model)
        # Which agent and which model, because "claude" alone stopped being
        # enough the moment the runtime could drive more than one.
        proposer_name = f"{args.agent}:{args.proposer_model}"
    history = run_loop(
        task,
        propose,
        PREDICTORS[args.vc],
        rounds=args.rounds,
        out_dir=artifacts_dir,
    )

    summary = {
        "run_id": run_id,
        "task": args.task,
        "vc": args.vc,
        "proposer": proposer_name,
        "mode": args.mode,
        "system": args.system,
        "adata": str(args.adata),
        "pert_col": task.pert_col,
        "control": task.control,
        "candidates": len(task.candidates),
        "history": history,
    }
    summary_path.write_text(json.dumps(summary, indent=2, default=str))

    print(
        f"{run_id}  task={args.task}  vc={args.vc}  proposer={summary['proposer']}  "
        f"mode={args.mode}  scorable={len(task.candidates)}"
    )
    for record in history:
        if record["status"] == "scored":
            metrics = record["scores"]
            # Every metric, whichever the mode optimises: this is the operator's log,
            # not the context the proposer reads.
            print(
                f"  {record['round']}  {record['pert']}  "
                f"pearson_delta={metrics['pearson_delta']:+.3f}  "
                f"deg_overlap={metrics['deg_overlap']:.3f}  "
                f"effect_real={metrics['effect_real']:.2f}  "
                f"effect_pred={metrics['effect_pred']:.2f}"
            )
        else:
            print(f"  {record['round']}  {record['pert']}  rejected: {record['reason']}")
    print(f"-> {summary_path}")


if __name__ == "__main__":
    main()
