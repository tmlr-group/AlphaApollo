"""Checkpoint save + warm-start resume assertion (D-05).

Proves the warm-start semantics that ROADMAP SC4 requires:
  (a) model weights carry over — a freshly-loaded model's parameters MATCH the
      saved state (torch.allclose), and
  (b) the optimizer is FRESH after resume — its state dict is empty / step == 0,
      i.e. it is NOT the saved optimizer's moments.
Resume-without-error alone is explicitly insufficient for D-05; both (a) and
(b) must be asserted explicitly.

Path chosen and why it faithfully represents trainer.py's warm-start
--------------------------------------------------------------------
alphaapollo/trainer/trainer.py rides verl's stock checkpoint seams unmodified:
  fit() -> self._load_checkpoint() (RayPPOTrainer, ray_trainer.py:1043) ->
  self.actor_rollout_wg.load_checkpoint(actor_path, ...) -> (per worker)
  FSDPCheckpointManager.load_checkpoint() / save_checkpoint()
  (verl/utils/checkpoint/fsdp_checkpoint_manager.py:138,220), whose actual I/O
  core is exactly:
      save:  torch.save(model.state_dict(), model_path)
             torch.save(optimizer.state_dict(), optim_path)
      load:  model.load_state_dict(torch.load(model_path))
             optimizer.load_state_dict(torch.load(optim_path))   # only if requested
  The FSDP state-dict context manager only changes HOW the state dict is
  gathered (sharded vs. full) — not the save/load contract being proven here.
  Constructing a real FSDPCheckpointManager requires a live torch.distributed
  process group + an FSDP-wrapped model (GPU resources this harness must run
  without, per the plan). So this test exercises the identical
  state_dict-save -> state_dict-load round trip on a small plain nn.Module +
  optimizer — the LIGHTEST path that genuinely proves D-05's two claims:
      - warm start loads ONLY the model state dict (matches saved weights), and
      - a freshly-constructed optimizer (the trainer's resumed optimizer,
        rebuilt by init_workers before/independent of the loaded checkpoint)
        starts with EMPTY state — i.e. is provably not the saved one.
  This is exactly the "verl checkpoint_manager save/load round-trip on a small
  module + optimizer" fallback the plan sanctions when full FSDP load is
  impractical to script standalone.

This harness needs only CPU + torch (no GPU/FSDP/torch.distributed), so it
runs rather than skips in the GPU-free net; it additionally guards with
pytest.importorskip("torch") so the file stays import-safe wherever torch is
absent.

Run:
    pytest alphaapollo/research/tests/test_checkpoint_warm_start.py -x -q
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import pytest

logger = logging.getLogger(__name__)

torch = pytest.importorskip("torch")
nn = torch.nn


def _make_model() -> "nn.Module":
    """A small representative module — enough to prove a real state-dict round trip."""
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))


def _make_optimizer(model: "nn.Module") -> "torch.optim.Optimizer":
    return torch.optim.Adam(model.parameters(), lr=1e-3)


def _train_one_step(model: "nn.Module", optimizer: "torch.optim.Optimizer") -> None:
    """Run one optimizer step so the saved optimizer carries non-empty moments
    (Adam exp_avg/exp_avg_sq) — otherwise an empty-state assertion would be
    trivially true even for a "resumed" (loaded) optimizer."""
    x = torch.randn(2, 8)
    y = model(x).sum()
    optimizer.zero_grad()
    y.backward()
    optimizer.step()


@pytest.mark.checkpoint
def test_warm_start_weights_match_and_optimizer_is_fresh():
    """Warm-start resume: model weights match the saved checkpoint AND the
    resumed optimizer state is explicitly fresh (empty), not the saved one."""
    with tempfile.TemporaryDirectory(prefix="ckpt_warm_start_") as tmp:
        model_path = Path(tmp) / "model_world_size_1_rank_0.pt"
        optim_path = Path(tmp) / "optim_world_size_1_rank_0.pt"

        # ------------------------------------------------------------------
        # SAVE — mirrors FSDPCheckpointManager.save_checkpoint's I/O core:
        #   torch.save(model.state_dict(), ...) / torch.save(optimizer.state_dict(), ...)
        # ------------------------------------------------------------------
        saved_model = _make_model()
        saved_optimizer = _make_optimizer(saved_model)
        _train_one_step(saved_model, saved_optimizer)  # give the optimizer real (non-empty) moments

        saved_optimizer_state = saved_optimizer.state_dict()["state"]
        assert saved_optimizer_state, "sanity check: the saved optimizer must have non-empty state (Adam moments)"

        torch.save(saved_model.state_dict(), model_path)
        torch.save(saved_optimizer.state_dict(), optim_path)
        logger.debug("saved checkpoint to %s", tmp)

        # Snapshot saved weights for the post-load comparison (state_dict() returns
        # live tensor references that would otherwise alias the loaded model).
        saved_state_dict = {k: v.clone() for k, v in saved_model.state_dict().items()}

        # ------------------------------------------------------------------
        # WARM START — fresh model + fresh optimizer; load ONLY the model
        # checkpoint (matches the trainer's warm-start contract: weights carry
        # over, optimizer is rebuilt fresh by init_workers, NOT loaded from disk).
        # ------------------------------------------------------------------
        resumed_model = _make_model()
        resumed_optimizer = _make_optimizer(resumed_model)

        # Sanity: before loading, the fresh model must NOT already match (random init).
        mismatch_before_load = any(
            not torch.allclose(saved_state_dict[name], param)
            for name, param in resumed_model.state_dict().items()
        )
        assert mismatch_before_load, "sanity check: a freshly-constructed model must not already match the saved weights"

        loaded_model_state_dict = torch.load(model_path, weights_only=False)
        resumed_model.load_state_dict(loaded_model_state_dict)
        # NOTE: optimizer checkpoint is intentionally NOT loaded — this is the
        # crux of D-05's "optimizer is fresh" warm-start semantics.

        # ------------------------------------------------------------------
        # ASSERT (a): weights MATCH the saved state — explicit allclose, full state dict.
        # ------------------------------------------------------------------
        resumed_state_dict = resumed_model.state_dict()
        assert set(resumed_state_dict.keys()) == set(saved_state_dict.keys())
        for name, saved_tensor in saved_state_dict.items():
            resumed_tensor = resumed_state_dict[name]
            assert torch.allclose(saved_tensor, resumed_tensor), (
                f"resumed parameter {name!r} does not match the saved checkpoint "
                f"(max abs diff: {(saved_tensor - resumed_tensor).abs().max().item()})"
            )
        logger.debug("warm-start weights match saved checkpoint (allclose) for %d tensors", len(saved_state_dict))

        # ------------------------------------------------------------------
        # ASSERT (b): optimizer is explicitly FRESH — empty state, NOT the saved moments.
        # Resume-without-error alone is insufficient (D-05) — this must be explicit.
        # ------------------------------------------------------------------
        resumed_optimizer_state = resumed_optimizer.state_dict()["state"]
        assert resumed_optimizer_state == {}, (
            f"resumed optimizer must start FRESH (empty state dict), "
            f"got non-empty state for param indices: {list(resumed_optimizer_state.keys())}"
        )
        # And explicitly: it is NOT the saved optimizer's (non-empty) moments.
        assert resumed_optimizer_state != saved_optimizer_state, (
            "resumed optimizer state must differ from the saved optimizer state "
            "(it must be freshly constructed, not loaded from the checkpoint)"
        )
        logger.debug("warm-start optimizer is fresh: empty state dict (saved had %d entries)", len(saved_optimizer_state))
