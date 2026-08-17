"""The two Apollo-Bio perturbation tasks.

STATE only ever sees one string: the value in ``pert_col``. So a perturbation is
a ``str``, and the only thing the two tasks disagree about is how to build that
string from the LLM's proposal.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import anndata

# Everything the loop needs to know that differs between the tasks.
# pert_col for gene is filled in from the dataset manifest at S2 (design.md
# §5.4 forbids guessing it); "gene" is the placeholder the fake path uses.
PRESETS = {
    "gene": {
        "pert_col": "gene",
        "control": "non-targeting",
        "fields": ("gene",),
        # How to describe the search space when the candidates are not listed.
        "space": "any human gene symbol, knocked down by CRISPRi",
    },
    # The control is a full literal, not a bare name: that is how it appears in
    # ST-HVG-Tahoe's pert_onehot_map.pt. Confirm it against the obs column of the
    # actual Tahoe slice before the first real run.
    "molecular": {
        "pert_col": "drugname_drugconc",
        "control": "[('DMSO_TF', 0.0, 'uM')]",
        "fields": ("drug", "conc", "unit"),
        "space": "any small molecule at any dose",
    },
    # ST-HVG-Parse: cytokines on primary immune cells, held out by cell *type*
    # rather than cell line. This task exists to separate the two explanations of
    # the T1/T2 gap (plan.md 2.6) -- task answerability, or an accident of those
    # two datasets. Its control is a plain label, and confirming that against the
    # release's own obs categories is what prepare_state_eval.py does first.
    "cytokine": {
        "pert_col": "cytokine",
        "control": "PBS",
        "fields": ("cytokine",),
        "space": "any human cytokine, chemokine or growth factor",
    },
}

# How the task is posed to the proposer.
#   listed  the candidates are printed and the goal is to match the real response
#           -- a closed benchmark of how faithful the Virtual Cell is.
#   open    the candidates are withheld and the goal is the largest real response
#           -- a discovery task, where the proposer has to recall the biology.
MODES = ("listed", "open")


@dataclass(frozen=True)
class Task:
    name: str
    adata: Path
    model_dir: Path
    pert_col: str
    control: str
    candidates: tuple[str, ...]
    # The candidates are the scorable set in both modes -- what changes is whether
    # the proposer gets to see them. Validation is identical either way.
    mode: str = "listed"
    # What was perturbed, in the operator's words: "K562, a CML line". The loop
    # cannot read this off the data -- the released Tahoe eval carries the cell
    # line only in its filename -- and it will not guess. Empty means the context
    # says so outright rather than quietly omitting it, because in open mode a
    # proposer that does not know the system is guessing: drug response is
    # cell-line specific, so the strongest condition in a melanoma line is a BRAF
    # inhibitor and in another line it is nothing of the sort.
    system: str = ""


def to_pert_value(task: Task, proposal: dict) -> str:
    """Render a proposal as the literal that goes into ``pert_col``.

    Molecular is the exception, not gene: a drug at a dose is a composed literal,
    while every other task's perturbation is the single field it was asked for.
    """
    if task.name != "molecular":
        return proposal[PRESETS[task.name]["fields"][0]]
    # Tahoe stores this as the repr of a one-element list of tuples, so building the
    # same object and reprint it is both shorter and exactly right -- including the
    # ", " separators and drug names carrying their own quotes and parentheses, e.g.
    # "[('(R)-Verapamil (hydrochloride)', 0.05, 'uM')]". Hand-formatting the string
    # dropped those spaces and matched nothing.
    # float() so a proposal saying 1 rather than 1.0 still renders as "1.0" --
    # an LLM writes the bare integer often, and the mismatch is invisible.
    return str([(proposal["drug"], float(proposal["conc"]), proposal["unit"])])


def perturbations(adata_path: Path, pert_col: str, control: str) -> tuple[str, ...]:
    """Every non-control perturbation present in the dataset, in file order."""
    obs = anndata.read_h5ad(adata_path, backed="r").obs
    seen = dict.fromkeys(obs[pert_col].astype(str))
    return tuple(value for value in seen if value != control)


def make_task(
    name: str,
    adata: Path,
    model_dir: Path,
    *,
    mode: str = "listed",
    system: str = "",
    trained: set[str] | None = None,
) -> Task:
    """Build a task. ``trained`` is the checkpoint's own perturbation set, if known.

    It is passed in rather than read here because reading it needs torch, and
    this layer may not import torch (scripts/bio_weights.py says why). Passing
    None keeps every perturbation the dataset has, which is what the fake
    predictor and the tests want.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    preset = PRESETS[name]
    candidates = perturbations(adata, preset["pert_col"], preset["control"])
    # Proposing a perturbation the checkpoint never saw makes STATE fail or return
    # something meaningless, so the candidate list is the dataset intersected with
    # the checkpoint's own map whenever that map is known.
    if trained is not None:
        candidates = tuple(value for value in candidates if value in trained)
    return Task(
        name=name,
        adata=adata,
        model_dir=model_dir,
        pert_col=preset["pert_col"],
        control=preset["control"],
        candidates=candidates,
        mode=mode,
        system=system,
    )
