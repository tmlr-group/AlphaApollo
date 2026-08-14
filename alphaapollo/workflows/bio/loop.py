"""The LLM <-> Virtual Cell loop.

One round is: propose -> validate -> predict -> score -> record. Rejected
proposals are fed back to the proposer and cost a round without calling the
Virtual Cell.
"""

from __future__ import annotations

import ast
import itertools
import random
from collections.abc import Callable
from pathlib import Path

from alphaapollo.workflows.bio.score import TOP_K, score
from alphaapollo.workflows.bio.task import PRESETS, Task, to_pert_value
from alphaapollo.workflows.bio.vc import Prediction, mean_expression

Proposer = Callable[[str], dict]
Predictor = Callable[[Task, str, Path], Prediction]


def show(task: Task, pert: str) -> str:
    """Render a perturbation as the fields a proposal carries, not as its stored literal.

    A Tahoe literal like ``[('Paclitaxel',1.0,'uM')]`` reads as a repr accident
    once several are listed together, and leaves the reader to work out which
    position maps to which proposal field.
    """
    if task.name == "gene":
        return pert
    drug, conc, unit = ast.literal_eval(pert)[0]
    return f"drug={drug}  conc={conc}  unit={unit}"


def render_context(task: Task, history: list[dict]) -> str:
    fields = ", ".join(PRESETS[task.name]["fields"])
    lines = [
        f"Task: {task.name} perturbation prediction.",
        f"Control condition: {show(task, task.control)}.",
        "",
        "Goal: find the perturbation whose predicted response best matches the real one.",
        "  pearson_delta  correlation between the predicted and the real change from"
        " control, across all genes. Ranges -1 to 1; higher is better.",
        f"  deg_overlap    fraction of the {TOP_K} most-changed genes shared by the"
        " prediction and the real data. Ranges 0 to 1; higher is better.",
        "They carry different information: pearson_delta is signed, so a negative value"
        " means the prediction moved the wrong way, while deg_overlap ignores direction"
        " and asks which genes moved. Perturbations in one pathway can tie on"
        " pearson_delta and still separate on deg_overlap, so read both.",
        "There is deliberately no combined score and no threshold for 'good': fixing one"
        " would be a scientific claim this loop is not entitled to make. Weigh them"
        " yourself and say in your reason which you weighted and why.",
        "",
        f"Reply with one JSON object: {fields}, a short reason, and stop"
        " (true when more rounds would not help; the loop then ends).",
        "Copy a candidate's values exactly as listed below; anything else is rejected.",
        "A perturbation that already scored is rejected, so pick one you have not tried.",
        "",
        f"Candidates ({len(task.candidates)}):",
        *(f"  {show(task, candidate)}" for candidate in task.candidates),
        "",
    ]
    if not history:
        lines.append("No rounds yet.")
        return "\n".join(lines)

    lines.append("Rounds so far:")
    for record in history:
        if record["status"] == "scored":
            metrics = record["scores"]
            lines.append(
                f"  {show(task, record['pert'])}  ->  "
                f"pearson_delta={metrics['pearson_delta']:.3f} "
                f"deg_overlap={metrics['deg_overlap']:.3f}"
            )
        else:
            shown = show(task, record["pert"]) if record["pert"] else record["proposal"]
            lines.append(f"  {shown}  ->  rejected, {record['reason']}")
    return "\n".join(lines)


def random_proposer(task: Task, seed: int = 0) -> Proposer:
    """Walk the candidates in a seeded order. Stands in for the LLM at S0.

    It cycles once exhausted, so asking for more rounds than there are
    candidates shows up as repeat rejections rather than a crash.
    """
    order = random.Random(seed).sample(task.candidates, len(task.candidates))
    pool = itertools.cycle(order)

    def propose(context: str) -> dict:
        pert = next(pool)
        if task.name == "gene":
            return {"gene": pert, "reason": "random", "stop": False}
        drug, conc, unit = ast.literal_eval(pert)[0]
        return {"drug": drug, "conc": conc, "unit": unit, "reason": "random", "stop": False}

    return propose


def _why_not_a_candidate(task: Task, proposal: dict) -> str:
    """Say which part of the proposal was wrong, not just that something was.

    One undifferentiated 'not a candidate' makes a wrong dose look like a
    missing drug, so a planner drops a drug that still has doses left to try.
    """
    if task.name == "gene":
        return f"not a candidate: no perturbation named {proposal['gene']!r}; pick one listed above"

    triples = [ast.literal_eval(candidate)[0] for candidate in task.candidates]
    doses = [f"{conc} {unit}" for drug, conc, unit in triples if drug == proposal["drug"]]
    if not doses:
        drugs = ", ".join(sorted({drug for drug, _, _ in triples}))
        return f"not a candidate: no drug named {proposal['drug']!r} here; available: {drugs}"
    return (
        f"not a candidate: {proposal['drug']} is listed at {', '.join(doses)} "
        f"-- copy one of those exactly"
    )


def run_round(
    task: Task,
    proposal: dict,
    history: list[dict],
    predict: Predictor,
    *,
    out_dir: Path,
) -> dict:
    """Validate one proposal and, if it survives, predict and score it."""
    record = {"round": len(history), "proposal": proposal, "pert": None, "status": "rejected"}

    missing = [f for f in PRESETS[task.name]["fields"] if f not in proposal]
    if missing:
        record["reason"] = f"proposal is missing {', '.join(missing)}"
        return record

    pert = to_pert_value(task, proposal)
    record["pert"] = pert
    if pert not in task.candidates:
        record["reason"] = _why_not_a_candidate(task, proposal)
        return record
    if pert in {past["pert"] for past in history if past["status"] == "scored"}:
        record["reason"] = "already tried in an earlier round"
        return record

    prediction = predict(task, pert, out_dir)
    control = mean_expression(task.adata, task.pert_col, task.control)
    real = mean_expression(task.adata, task.pert_col, pert)
    record["status"] = "scored"
    record["scores"] = score(prediction.values, real, control)
    record["meta"] = prediction.meta
    return record


def run_loop(
    task: Task,
    propose: Proposer,
    predict: Predictor,
    *,
    rounds: int,
    out_dir: Path,
) -> list[dict]:
    history: list[dict] = []
    for _ in range(rounds):
        proposal = propose(render_context(task, history))
        if proposal.get("stop"):
            break
        history.append(run_round(task, proposal, history, predict, out_dir=out_dir))
    return history
