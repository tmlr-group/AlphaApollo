"""Run the Apollo-Bio LLM <-> Virtual Cell loop.

    python scripts/run_bio_loop.py --task gene \
        --adata examples/bio/data/gene_mini.h5ad \
        --model-dir examples/bio/models/state_replogle/fewshot/k562 \
        --vc fake --rounds 3

The proposer is `random` at S0; the sonnet-subagent and LLM proposers land at S1.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaapollo.reasoning.rundir import RunDirLayout  # noqa: E402
from alphaapollo.workflows.bio import (  # noqa: E402
    fake_predict,
    make_task,
    random_proposer,
    released_predict,
    run_loop,
    state_predict,
)

PREDICTORS = {"fake": fake_predict, "released": released_predict, "real": state_predict}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("gene", "molecular"), required=True)
    parser.add_argument("--adata", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("."))
    parser.add_argument("--vc", choices=tuple(PREDICTORS), default="fake")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/bio"))
    args = parser.parse_args()

    run_id = f"abio_{date.today():%Y%m%d}_{uuid.uuid4().hex[:4]}"
    layout = RunDirLayout(args.out / run_id / args.task).ensure()

    task = make_task(args.task, args.adata, args.model_dir)
    history = run_loop(
        task,
        random_proposer(task, seed=args.seed),
        PREDICTORS[args.vc],
        rounds=args.rounds,
        out_dir=layout.artifacts,
    )

    summary = {
        "run_id": run_id,
        "task": args.task,
        "vc": args.vc,
        "adata": str(args.adata),
        "pert_col": task.pert_col,
        "control": task.control,
        "candidates": len(task.candidates),
        "history": history,
    }
    layout.summary.write_text(json.dumps(summary, indent=2, default=str))

    print(f"{run_id}  task={args.task}  vc={args.vc}  candidates={len(task.candidates)}")
    for record in history:
        if record["status"] == "scored":
            metrics = record["scores"]
            print(
                f"  {record['round']}  {record['pert']}  "
                f"pearson_delta={metrics['pearson_delta']:+.3f}  "
                f"deg_overlap={metrics['deg_overlap']:.3f}"
            )
        else:
            print(f"  {record['round']}  {record['pert']}  rejected: {record['reason']}")
    print(f"-> {layout.summary}")


if __name__ == "__main__":
    main()
