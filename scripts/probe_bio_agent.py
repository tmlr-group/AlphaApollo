"""Drive the Apollo-Bio loop one round at a time, so an external agent can be the LLM.

    python scripts/probe_bio_agent.py start   --state s.json --task molecular --adata m.h5ad
    python scripts/probe_bio_agent.py context --state s.json
    python scripts/probe_bio_agent.py submit  --state s.json --proposal '{"drug": "...", ...}'

`context` prints what the LLM should read; `submit` applies one proposal and prints
the resulting record. The state file holds the whole history, so the agent needs to
carry nothing between calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaapollo.workflows.bio import (  # noqa: E402
    MODES,
    PRESETS,
    fake_predict,
    make_task,
    released_predict,
    render_context,
)
from alphaapollo.workflows.bio.loop import run_round  # noqa: E402
from alphaapollo.workflows.bio.vc import state_predict  # noqa: E402
from scripts.bio_weights import checkpoint_perturbations  # noqa: E402

PREDICTORS = {"fake": fake_predict, "released": released_predict, "real": state_predict}


def load(state_path: Path):
    state = json.loads(state_path.read_text())
    model_dir = Path(state["model_dir"])
    task = make_task(
        state["task"],
        Path(state["adata"]),
        model_dir,
        # State files written before these existed are listed runs with no system.
        mode=state.get("mode", "listed"),
        system=state.get("system", ""),
        trained=checkpoint_perturbations(model_dir),
    )
    return state, task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    start = sub.add_parser("start")
    start.add_argument("--state", type=Path, required=True)
    start.add_argument("--task", choices=tuple(PRESETS), required=True)
    start.add_argument("--adata", type=Path, required=True)
    start.add_argument("--model-dir", type=Path, default=Path("."))
    start.add_argument("--vc", choices=tuple(PREDICTORS), default="fake")
    start.add_argument("--mode", choices=MODES, default="listed")
    start.add_argument("--system", default="", help='e.g. "K562, a CML line"')
    start.add_argument("--out", type=Path, required=True)

    context = sub.add_parser("context")
    context.add_argument("--state", type=Path, required=True)

    submit = sub.add_parser("submit")
    submit.add_argument("--state", type=Path, required=True)
    submit.add_argument("--proposal", required=True, help="one JSON object")

    args = parser.parse_args()

    if args.command == "start":
        args.out.mkdir(parents=True, exist_ok=True)
        args.state.write_text(
            json.dumps(
                {
                    "task": args.task,
                    "adata": str(args.adata),
                    "model_dir": str(args.model_dir),
                    "vc": args.vc,
                    "mode": args.mode,
                    "system": args.system,
                    "out": str(args.out),
                    "history": [],
                },
                indent=2,
            )
        )
        print(f"started {args.task} run, state at {args.state}")
        return

    state, task = load(args.state)

    if args.command == "context":
        print(render_context(task, state["history"]))
        return

    record = run_round(
        task,
        json.loads(args.proposal),
        state["history"],
        PREDICTORS[state["vc"]],
        out_dir=Path(state["out"]),
    )
    state["history"].append(record)
    args.state.write_text(json.dumps(state, indent=2, default=str))
    print(json.dumps({k: v for k, v in record.items() if k != "meta"}, indent=2))


if __name__ == "__main__":
    main()
