"""The two Apollo-Bio perturbation tasks.

STATE only ever sees one string: the value in ``pert_col``. So a perturbation is
a ``str``, and the only thing the two tasks disagree about is how to build that
string from the LLM's proposal.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import anndata

# Everything the loop needs to know that differs between the two tasks.
# pert_col for gene is filled in from the dataset manifest at S2 (design.md
# §5.4 forbids guessing it); "gene" is the placeholder the fake path uses.
PRESETS = {
    "gene": {
        "pert_col": "gene",
        "control": "non-targeting",
        "fields": ("gene",),
    },
    "molecular": {
        "pert_col": "drugname_drugconc",
        "control": "DMSO_TF",
        "fields": ("drug", "conc", "unit"),
    },
}


@dataclass(frozen=True)
class Task:
    name: str
    adata: Path
    model_dir: Path
    pert_col: str
    control: str
    candidates: tuple[str, ...]


def to_pert_value(task: Task, proposal: dict) -> str:
    """Render a proposal as the literal that goes into ``pert_col``."""
    if task.name == "gene":
        return proposal["gene"]
    # Tahoe writes this as a one-element list of tuples; the literal must match
    # character for character or STATE silently falls through to control.
    # float() so a proposal saying 1 rather than 1.0 still renders as "1.0" --
    # an LLM writes the bare integer often, and the mismatch is invisible.
    return f"[('{proposal['drug']}',{float(proposal['conc'])},'{proposal['unit']}')]"


def perturbations(adata_path: Path, pert_col: str, control: str) -> tuple[str, ...]:
    """Every non-control perturbation present in the dataset, in file order."""
    obs = anndata.read_h5ad(adata_path, backed="r").obs
    seen = dict.fromkeys(obs[pert_col].astype(str))
    return tuple(value for value in seen if value != control)


def checkpoint_perturbations(model_dir: Path) -> set[str] | None:
    """The perturbations the checkpoint was actually trained on, if its map is on disk."""
    mapping = model_dir / "pert_onehot_map.pt"
    if not mapping.is_file():
        return None
    import torch

    return {str(key) for key in torch.load(mapping, map_location="cpu", weights_only=False)}


def make_task(name: str, adata: Path, model_dir: Path) -> Task:
    preset = PRESETS[name]
    candidates = perturbations(adata, preset["pert_col"], preset["control"])
    # Proposing a perturbation the checkpoint never saw makes STATE fail or return
    # something meaningless, so the candidate list is the dataset intersected with
    # the checkpoint's own map whenever that map is available.
    trained = checkpoint_perturbations(model_dir)
    if trained is not None:
        candidates = tuple(value for value in candidates if value in trained)
    return Task(
        name=name,
        adata=adata,
        model_dir=model_dir,
        pert_col=preset["pert_col"],
        control=preset["control"],
        candidates=candidates,
    )
