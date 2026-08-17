"""The LLM <-> Virtual Cell loop.

One round is: propose -> validate -> predict -> score -> record. Rejected
proposals are fed back to the proposer and cost a round without calling the
Virtual Cell.
"""

from __future__ import annotations

import ast
import itertools
import json
import random
from collections.abc import Callable
from pathlib import Path

from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external import session_factory
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime
from alphaapollo.workflows.bio.legacy.score import TOP_K, score
from alphaapollo.workflows.bio.legacy.task import PRESETS, Task, to_pert_value
from alphaapollo.workflows.bio.legacy.vc import Prediction, mean_expression

Proposer = Callable[[str], dict]
Predictor = Callable[[Task, str, Path], Prediction]


def show(task: Task, pert: str) -> str:
    """Render a perturbation as the fields a proposal carries, not as its stored literal.

    A Tahoe literal like ``[('Paclitaxel',1.0,'uM')]`` reads as a repr accident
    once several are listed together, and leaves the reader to work out which
    position maps to which proposal field. Every other task's perturbation is
    already the label it was proposed as.
    """
    if task.name != "molecular":
        return pert
    drug, conc, unit = ast.literal_eval(pert)[0]
    return f"drug={drug}  conc={conc}  unit={unit}"


def _goal(task: Task) -> list[str]:
    """The objective and the metrics that serve it, which differ by mode."""
    if task.mode == "listed":
        return [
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
        ]
    return [
        "Goal: find the perturbation that moves the cell furthest from control.",
        "  effect_real    distance from control of the measured profile, across all genes."
        " Never negative; this is the one you are maximising.",
        "  effect_pred    the same distance for the Virtual Cell's prediction. It is the"
        " model's screen -- what you would have to go on if the cells were not measured.",
        "  pearson_delta  correlation between the predicted and the real change, -1 to 1."
        " It does not score your choice; it says whether the model was worth trusting on"
        " that perturbation, which is worth knowing before you follow effect_pred.",
        "No threshold for 'large' is given, and no target: the range of this dataset is"
        " itself something the rounds are there to show you. Say in your reason what you"
        " expect to move and why, so a wrong guess is still informative.",
    ]


# Enough of the scorable set to show what it is made of, far short of a menu.
SAMPLE_SIZE = 12

# Free retries per round, for open mode only. Four means a proposer landing one
# in four still spends its whole round budget; the measured rate was 2 in 8.
MISS_BUDGET = 4


def _sample(task: Task) -> tuple[str, ...]:
    """A fixed random draw from the scorable set, shown in open mode.

    Without it the mode is unanswerable rather than open: this set is roughly
    half of a CRISPRi essential-gene library, so its members are obscure complex
    subunits, and a proposer working from biology alone reaches for the textbook
    genes instead and is refused every round. The draw is seeded so a context is
    reproducible, and it ignores effect size so it cannot hint at the answer.
    """
    pool = sorted(task.candidates)
    return tuple(random.Random(0).sample(pool, min(SAMPLE_SIZE, len(pool))))


def _rules(task: Task) -> list[str]:
    """How to reply, and what the proposer is allowed to propose."""
    fields = ", ".join(PRESETS[task.name]["fields"])
    reply = (
        f"Reply with one JSON object: {fields}, a short reason, and stop"
        " (true when more rounds would not help; the loop then ends)."
    )
    repeat = "A perturbation that already scored is rejected, so pick one you have not tried."
    if task.mode == "listed":
        return [
            reply,
            "Copy a candidate's values exactly as listed below; anything else is rejected.",
            repeat,
            "",
            f"Candidates ({len(task.candidates)}):",
            *(f"  {show(task, candidate)}" for candidate in task.candidates),
        ]
    return [
        reply,
        f"There is no candidate list. Propose {PRESETS[task.name]['space']}.",
        f"Only {len(task.candidates)} are scorable here -- roughly half of what this"
        " checkpoint was trained on, because the rest have no measured cells in this"
        " dataset. Which half is an accident of the split, not something you can work"
        " out, so **naming one of the others does not cost you a round**: you are told"
        " and asked again. A repeat, or a reply that is not one JSON object, does cost"
        " a round.",
        repeat,
        "",
        f"A random {len(_sample(task))} of the {len(task.candidates)}, so you can see what"
        " the population looks like. They are a sample drawn without regard to how large"
        " a response they produce -- reason about what they have in common and propose"
        " your own, rather than picking from these:",
        *(f"  {show(task, candidate)}" for candidate in _sample(task)),
    ]


def _scored_line(task: Task, metrics: dict) -> str:
    if task.mode == "listed":
        return (
            f"pearson_delta={metrics['pearson_delta']:.3f} deg_overlap={metrics['deg_overlap']:.3f}"
        )
    return (
        f"effect_real={metrics['effect_real']:.2f} "
        f"effect_pred={metrics['effect_pred']:.2f} "
        f"pearson_delta={metrics['pearson_delta']:+.3f}"
    )


def _system(task: Task) -> str:
    """What was perturbed. An unstated system is stated as unstated.

    Silently leaving it out reads as "the system does not matter", and in open
    mode that is wrong enough to decide the run: the largest response in this
    dataset is a BRAF inhibitor, which nobody proposes without knowing the line
    is a melanoma. Saying the system is unknown at least lets the proposer widen
    its reasoning instead of confidently narrowing on the wrong lineage.
    """
    if task.system:
        return f"Biological system: {task.system}."
    return (
        "Biological system: not stated. You are not being told which cells these are,"
        " so do not assume a lineage -- prefer perturbations whose effect does not"
        " depend on one."
    )


def render_context(task: Task, history: list[dict]) -> str:
    lines = [
        f"Task: {task.name} perturbation prediction.",
        _system(task),
        f"Control condition: {show(task, task.control)}.",
        "",
        *_goal(task),
        "",
        *_rules(task),
        "",
    ]
    if not history:
        lines.append("No rounds yet.")
        return "\n".join(lines)

    lines.append("Rounds so far:")
    for record in history:
        if record["status"] == "scored":
            metrics = _scored_line(task, record["scores"])
            lines.append(f"  {show(task, record['pert'])}  ->  {metrics}")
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
        if task.name != "molecular":
            return {PRESETS[task.name]["fields"][0]: pert, "reason": "random", "stop": False}
        drug, conc, unit = ast.literal_eval(pert)[0]
        return {"drug": drug, "conc": conc, "unit": unit, "reason": "random", "stop": False}

    return propose


SYSTEM = (
    "You are choosing the next perturbation experiment to run. Reply with exactly one"
    " JSON object and nothing else: no prose around it, no code fence."
)


def _first_json_object(text: str) -> dict:
    """The one JSON object in a reply, whatever the model wrapped it in."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[start : end + 1])


# What each external agent needs so it answers from what it knows rather than
# from the .h5ad sitting next to it. The answer is on this disk, so an agent that
# can read files is not doing the task -- it is looking it up, and the run stops
# measuring biology.
#
# Native Codex is absent deliberately: its native tools cannot be removed
# (docs/reasoning/external-agent-tool-bridge.md, "Native tools removable"), so
# there is no way to put it in front of this task honestly. Refusing it is the
# only correct behaviour; running it and hoping would produce numbers that look
# like the others and mean something else.
TOOL_FREE_SESSIONS: dict[str, dict] = {
    "claude_code": {"tools": ()},
    "codex_via_pi": {"tool_mode": "none", "tools": ()},
    "pi": {"tool_mode": "no_builtin", "tools": ()},
    "fake": {},
}


def external_proposer(
    *, agent: str = "claude_code", model: str = "sonnet", session: dict | None = None
) -> Proposer:
    """Ask an external coding agent for the next proposal, through the runtime.

    This is the repository's ``ExternalAgentRuntime`` rather than a private
    subprocess call, so the loop gets what that contract already guarantees: a
    fresh workspace per task, ``AgentTask.tools=()`` as the declared grant, an
    injectable session runner so a test needs no CLI, and the reply parsed out of
    ``stream-json`` turns instead of scraped from stdout.

    The system prompt is replaced for the same reason the tools are denied.

    A reply that is not one JSON object comes back as a proposal missing its
    fields, so the loop rejects and records it like any other bad proposal.
    Proposal legality is one of the things these runs are meant to measure, and
    crashing would throw that measurement away. A *failing agent* is different
    and is not caught here: the runtime is fail-fast by contract, and a CLI that
    will not start is not a measurement of anything.
    """
    if agent not in TOOL_FREE_SESSIONS:
        raise ValueError(
            f"no verified tool-free options for external agent {agent!r}; "
            f"this loop can use {sorted(TOOL_FREE_SESSIONS)}"
        )
    options = {**TOOL_FREE_SESSIONS[agent], **(session or {})}
    if agent in {"claude_code", "codex_via_pi", "pi"}:
        options.setdefault("model", model)
    runtime = ExternalAgentRuntime(session_factory(agent, options), agent=agent, model=model)
    rounds = itertools.count()

    def propose(context: str) -> dict:
        index = next(rounds)
        task = AgentTask(
            task_id=f"bio-round-{index}",
            system=SYSTEM,
            prompt=context,
            model=model,
            tools=(),
            round_index=index,
        )
        reply = runtime.run_batch([task])[0].final_text
        try:
            return _first_json_object(reply)
        except (ValueError, json.JSONDecodeError) as error:
            return {"reason": f"unparseable reply ({error})", "raw": reply[:500]}

    return propose


# Every refusal for membership opens with this, and only those refusals do. It is
# the one refusal open mode does not charge for, so a reader of a finished run --
# the Workbench, or a person -- can tell a free miss from a spent round without
# the candidate set, which the summary does not carry.
NOT_A_CANDIDATE = "not a candidate: "


def _why_not_a_candidate(task: Task, proposal: dict) -> str:
    """Say which part of the proposal was wrong, not just that something was.

    One undifferentiated 'not a candidate' makes a wrong dose look like a
    missing drug, so a planner drops a drug that still has doses left to try.

    In open mode the refusal still diagnoses the proposal, but it never names
    perturbations the proposer did not itself raise: enumerating the alternatives
    would hand back the candidate list the mode exists to withhold.
    """
    if task.name != "molecular":
        named = proposal[PRESETS[task.name]["fields"][0]]
        if task.mode == "open":
            return (
                f"{NOT_A_CANDIDATE}{named!r} is not scorable -- either the"
                " checkpoint never saw it or this dataset has no cells for it"
            )
        return f"{NOT_A_CANDIDATE}no perturbation named {named!r}; pick one listed above"

    triples = [ast.literal_eval(candidate)[0] for candidate in task.candidates]
    doses = ", ".join(f"{conc} {unit}" for drug, conc, unit in triples if drug == proposal["drug"])
    if not doses:
        if task.mode == "open":
            return f"{NOT_A_CANDIDATE}no scorable data for {proposal['drug']!r} at any dose"
        drugs = ", ".join(sorted({drug for drug, _, _ in triples}))
        return f"{NOT_A_CANDIDATE}no drug named {proposal['drug']!r} here; available: {drugs}"
    if task.mode == "open":
        return f"{NOT_A_CANDIDATE}{proposal['drug']} is only scorable at {doses}"
    return f"{NOT_A_CANDIDATE}{proposal['drug']} is listed at {doses} -- copy one of those exactly"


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


def _outside_the_set(task: Task, record: dict) -> bool:
    """A refusal the proposer could not have avoided.

    Only in open mode, and only for membership: the scorable set is a random
    half of a screening library, so naming a gene from the other half is a coin
    flip rather than a mistake. A repeat or a malformed reply is neither.
    """
    return (
        task.mode == "open"
        and record["status"] == "rejected"
        and record["pert"] is not None
        and record["pert"] not in task.candidates
    )


def run_loop(
    task: Task,
    propose: Proposer,
    predict: Predictor,
    *,
    rounds: int,
    out_dir: Path,
) -> list[dict]:
    """Run until ``rounds`` proposals have been charged for.

    In open mode a proposal outside the scorable set is refused for free and the
    proposer simply gets another try -- charging for it would measure which genes
    a held-out slice happens to contain, which is bookkeeping rather than
    biology. Misses are still bounded, so a proposer that never lands stops
    instead of fishing forever; the bound is generous because a measured run
    landed 2 of 8, and a tighter one ends on misses before the rounds are spent.
    """
    history: list[dict] = []
    charged = missed = 0
    while charged < rounds and missed < MISS_BUDGET * rounds:
        proposal = propose(render_context(task, history))
        if proposal.get("stop"):
            break
        record = run_round(task, proposal, history, predict, out_dir=out_dir)
        history.append(record)
        if _outside_the_set(task, record):
            missed += 1
        else:
            charged += 1
    return history
