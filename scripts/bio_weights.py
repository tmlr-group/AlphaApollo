"""Read what a STATE checkpoint knows, for the scripts that prepare data.

This lives under ``scripts/`` rather than beside the loop on purpose.
``alphaapollo/workflows/`` may not import torch, ray or any other training or
GPU dependency -- the orchestration layer is meant to stay importable without
them (tests/common/test_import_boundaries.py). Reading ``pert_onehot_map.pt``
needs torch, so the read belongs out here and its result is passed in.

That is also the better seam: the loop has no business knowing that the set of
perturbations a checkpoint was trained on happens to arrive as a pickled tensor
map. It wants the set.
"""

from __future__ import annotations

from pathlib import Path


def checkpoint_perturbations(model_dir: Path) -> set[str] | None:
    """The perturbations the checkpoint was trained on, if its map is on disk."""
    mapping = model_dir / "pert_onehot_map.pt"
    if not mapping.is_file():
        return None
    import torch

    return {str(key) for key in torch.load(mapping, map_location="cpu", weights_only=False)}
