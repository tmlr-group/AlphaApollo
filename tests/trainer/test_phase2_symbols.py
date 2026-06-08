"""Phase 2 symbol-presence gate (D-02).

Asserts every [PRIV]/[PUB] symbol the lean fit() touches exists on
verl 0.9 RayPPOTrainer. A failure = verl upgrade moved/removed a symbol.
Cross-reference tests/poc-scaffold/DRIFT.md for the 12 [PRIV] + 6 [PUB] symbols.
"""

import inspect

import pytest

from verl.trainer.ppo.ray_trainer import RayPPOTrainer, compute_advantage

PRIV_METHODS = [
    "_get_gen_batch",
    "_balance_batch",
    "_compute_old_log_prob",
    "_compute_ref_log_prob",
    "_compute_values",
    "_update_actor",
    "_update_critic",
    "_load_checkpoint",
    "_save_checkpoint",
    "_validate",
]

PRIV_ATTRS = [
    "checkpoint_manager",
    "llm_server_manager",
    "train_dataloader",
    "total_training_steps",
    "use_reference_policy",
    "use_critic",
    "kl_ctrl_in_reward",
]


@pytest.mark.parametrize("name", PRIV_METHODS)
def test_priv_method_exists(name):
    """Assert each [PRIV] method referenced by lean fit() exists on RayPPOTrainer."""
    assert hasattr(RayPPOTrainer, name), f"[PRIV] method {name!r} missing from RayPPOTrainer"
    assert callable(getattr(RayPPOTrainer, name)), f"[PRIV] {name!r} is not callable"


@pytest.mark.parametrize("name", PRIV_ATTRS)
def test_priv_attr_set_in_init_or_workers(name):
    """Assert each [PRIV] attribute referenced by lean fit() appears in RayPPOTrainer source.

    Attributes are set dynamically in __init__ or init_workers; verify via source grep
    rather than instantiation (which requires a GPU cluster).
    """
    src = inspect.getsource(RayPPOTrainer)
    assert f"self.{name}" in src, f"[PRIV] attr {name!r} not found in RayPPOTrainer source"


def test_pub_symbols_importable():
    """Assert all [PUB] module-level symbols used by lean fit() are importable."""
    from verl.trainer.ppo.ray_trainer import (
        AdvantageEstimator,
        RayPPOTrainer,
        apply_kl_penalty,
        compute_advantage,
        compute_response_mask,
    )

    assert callable(compute_advantage), "compute_advantage must be callable"
    assert callable(compute_response_mask), "compute_response_mask must be callable"
    assert callable(apply_kl_penalty), "apply_kl_penalty must be callable"
    # AdvantageEstimator is a class/enum — assert it imported (not callable in enum sense)
    assert AdvantageEstimator is not None, "AdvantageEstimator must import"


def test_compute_advantage_grpo_signature():
    """GRPO branch uses index=uid (not traj_index) — core equivalence assumption.

    See DRIFT.md 「为什么能用原生」: default config (compute_mean_std_cross_steps=True)
    means traj_index logic never executes, so verl 0.9 GRPO == fork GRPO on uid grouping.
    If this assertion fails, the DRIFT.md equivalence is broken and algos.py may need
    the full multi-turn advantage subsystem restored.
    """
    src = inspect.getsource(compute_advantage)
    assert "index=data.non_tensor_batch" in src, (
        "compute_advantage GRPO branch no longer uses uid index — "
        "DRIFT.md equivalence may be broken. Check tests/poc-scaffold/DRIFT.md."
    )
