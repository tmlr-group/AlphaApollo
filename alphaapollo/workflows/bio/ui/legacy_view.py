"""Project a legacy ``summary.json`` run into the Workbench view model.

The only place that reads the run format, so a change to what the loop records
lands in one file rather than across the components. Nothing here imports a UI
framework: the view is a plain dict, which is what makes it testable and what
makes swapping the front end cheap.

The historical loop writes ``summary.json`` and prediction artifacts rather
than canonical ``TrajectoryEvent`` values. Reading anything else would invent
events. Current discovery manifests are projected separately by
``discovery_view``.

The status words are the legacy loop's own -- ``scored`` and ``rejected``.
Relabelling them as current evolution states would claim a pipeline the run
never had.
"""

from __future__ import annotations

import json
from pathlib import Path

from alphaapollo.workflows.bio.legacy.loop import NOT_A_CANDIDATE
from alphaapollo.workflows.bio.legacy.score import TOP_K
from alphaapollo.workflows.bio.legacy.task import PRESETS

# What each mode is steering by. In listed mode there are deliberately two and no
# combination of them (loop.py _goal), so the view marks a leader per metric
# instead of crowning a best round -- ranking them would be the scientific call
# the loop refuses to make.
OBJECTIVES = {"open": ("effect_real",), "listed": ("pearson_delta", "deg_overlap")}

METRICS = {
    "effect_real": "measured distance from control",
    "effect_pred": "predicted distance from control",
    "pearson_delta": "correlation of predicted with real change",
    "deg_overlap": f"top-{TOP_K} moved genes shared",
    "recall_at_budget": "fraction of real hits recovered within the fixed proposal budget",
    "recall_at_fdr": "best recall at or below the fixed false-discovery-rate threshold",
}


def _fields(task: str, proposal: dict) -> list[tuple[str, str]]:
    """The proposal as the fields it was asked for, not as a stored literal.

    A malformed reply is missing some of them; that is a result, so it shows as
    an absent field rather than being skipped.
    """
    return [(name, proposal.get(name, "--")) for name in PRESETS[task]["fields"]]


def _metrics(scores: dict, objective: tuple[str, ...]) -> list[tuple[str, float, bool]]:
    """Every metric, the ones being optimised first, each flagged as such."""
    order = [*objective, *(name for name in METRICS if name not in objective)]
    return [(name, scores[name], name in objective) for name in order if name in scores]


def _free(mode: str, record: dict) -> bool:
    """Whether the loop refused this round without charging for it.

    Open mode does not spend a round on a perturbation outside the scorable set,
    because which half of the library is scorable is an accident of the split
    (loop.py run_loop). Recognising those refusals by their opening is exact: the
    loop writes that opening for membership refusals and for nothing else.
    """
    return (
        mode == "open"
        and record["status"] == "rejected"
        and record["reason"].startswith(NOT_A_CANDIDATE)
    )


def _artifacts(run_dir: Path) -> list[tuple[str, int]]:
    artifacts = run_dir / "artifacts"
    return sorted(
        (path.name, path.stat().st_size) for path in artifacts.glob("*") if path.is_file()
    )


def build_legacy_view(run_dir: Path) -> dict:
    """Read one historical response-scoring run."""
    summary = json.loads((run_dir / "summary.json").read_text())
    mode = summary["mode"]
    objective = OBJECTIVES[mode]
    history = summary["history"]
    scored = [record for record in history if record["status"] == "scored"]
    # Only a real predictor names a checkpoint, so a fake run leaves this empty
    # rather than borrowing one.
    checkpoints = [record["meta"].get("model_dir", "") for record in scored if record.get("meta")]

    leaders = {
        name: max(scored, key=lambda record: record["scores"][name])["round"]
        for name in (objective if scored else ())
    }

    rounds = []
    for record in history:
        free = _free(mode, record)
        rounds.append(
            {
                "round": record["round"],
                "status": "free" if free else record["status"],
                "pert": record["pert"],
                "fields": _fields(summary["task"], record["proposal"]),
                # Why the proposer chose it. Shown as prominently as the numbers,
                # because a run is a record of reasoning and not only of scores.
                "rationale": record["proposal"].get("reason", ""),
                "verdict": record.get("reason", ""),
                "metrics": _metrics(record.get("scores", {}), objective),
                "leads": [name for name, at in leaders.items() if at == record["round"]],
                # The asset this round produced and which predictor produced it.
                # A refused round has neither, which is why the card shows the
                # chain breaking rather than an empty slot.
                "artifact": (record.get("meta") or {}).get("path", ""),
                "backend": (record.get("meta") or {}).get("backend", ""),
            }
        )

    return {
        "run_dir": run_dir,
        "run_id": summary["run_id"],
        "task": summary["task"],
        "mode": mode,
        "vc": summary["vc"],
        "proposer": summary["proposer"],
        # An unstated system is displayed as unstated, the same way the loop puts
        # it to the proposer: it changes how the choices should be read. Runs
        # from before --system existed carry no field at all, which is the same
        # fact -- their proposer was not told either.
        "system": summary.get("system") or "not stated",
        "control": summary["control"],
        "candidates": summary["candidates"],
        "adata": summary["adata"],
        "model_dir": next((path for path in checkpoints if path), ""),
        "objective": objective,
        "rounds": rounds,
        "tally": {
            "scored": len(scored),
            "spent": sum(1 for one in rounds if one["status"] != "free"),
            "free": sum(1 for one in rounds if one["status"] == "free"),
        },
        "artifacts": _artifacts(run_dir),
    }
