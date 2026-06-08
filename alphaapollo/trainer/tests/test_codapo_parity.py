# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CoDaPO numeric parity gate — D-01 (advantage/weights allclose vs v2 oracle).

Covers:
  (a) test_codapo_advantage_parity: advantages match the v2 oracle element-wise
      (torch.allclose atol=1e-5) on a fixed synthetic batch.
  (b) test_codapo_weights_parity: per-question weights (read back from
      batch["codapo_weights"] after the v3 call) match the oracle's 3rd return
      element element-wise (torch.allclose atol=1e-5).
  (c) test_codapo_weights_sideband: calling compute_codapo_advantage_v3 with
      batch={"old_log_probs": ...} mutates that same dict to contain key
      "codapo_weights" (R-02 dict-reference write).
  (d) test_codapo_registered: importing alphaapollo.trainer.codapo registers
      "codapo" in ADV_ESTIMATOR_REGISTRY; get_adv_estimator_fn("codapo") returns
      the registered fn.

The v2 oracle (`compute_codapo_advantage`) lives under `ref/AlphaApollo-v2-dev/`,
a directory name with a hyphen — not importable as a dotted package path. It is
loaded by file path via importlib.util.spec_from_file_location.

No GPU required. All assertions are CPU-only tensor math.

Run:  python -m pytest alphaapollo/trainer/tests/test_codapo_parity.py -x
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]  # alphaapollo/trainer/tests -> repo root
sys.path.insert(0, str(REPO / "third_party/verl"))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_ORACLE_PATH = (
    REPO
    / "ref"
    / "AlphaApollo-v2-dev"
    / "alphaapollo"
    / "core"
    / "generation"
    / "verl"
    / "trainer"
    / "ppo"
    / "core_algos.py"
)


def _load_oracle():
    """Load the v2 oracle module by file path (dir name has a hyphen — not dotted-importable)."""
    spec = importlib.util.spec_from_file_location("_v2_oracle_core_algos", _ORACLE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_codapo_advantage


def _make_synthetic_batch():
    """Fixed synthetic batch: seed 42, bs=16, seq_len=64, 4 groups of 4."""
    torch.manual_seed(42)
    bs, seq_len = 16, 64
    token_level_rewards = torch.zeros(bs, seq_len)
    token_level_rewards[:, -1] = torch.randint(0, 2, (bs,)).float()
    response_mask = torch.ones(bs, seq_len, dtype=torch.float32)
    old_log_probs = torch.randn(bs, seq_len) * 0.1
    index = [f"q{i // 4}" for i in range(bs)]
    return token_level_rewards, response_mask, old_log_probs, index


# ----------------------------------------------------------------------------- (a)
def test_codapo_advantage_parity():
    """(a) advantages match the v2 oracle element-wise (torch.allclose atol=1e-5)."""
    token_level_rewards, response_mask, old_log_probs, index = _make_synthetic_batch()

    oracle = _load_oracle()
    adv_v2, _ret_v2, _w_v2 = oracle(
        token_level_rewards=token_level_rewards.clone(),
        response_mask=response_mask.clone(),
        log_probs=old_log_probs.clone(),
        index=index,
        weight_offset=0.1,
    )

    import alphaapollo.trainer.codapo  # noqa: F401 — registration side-effect
    from alphaapollo.trainer.codapo import compute_codapo_advantage_v3

    batch_dict = {"old_log_probs": old_log_probs.clone()}
    adv_v3, _ret_v3 = compute_codapo_advantage_v3(
        token_level_rewards=token_level_rewards.clone(),
        response_mask=response_mask.clone(),
        index=index,
        batch=batch_dict,
        weight_offset=0.1,
    )

    assert torch.allclose(adv_v3, adv_v2, atol=1e-5), (
        f"advantages mismatch: max_diff={(adv_v3 - adv_v2).abs().max()}"
    )


# ----------------------------------------------------------------------------- (b)
def test_codapo_weights_parity():
    """(b) per-question weights (batch["codapo_weights"]) match oracle's 3rd return elem."""
    token_level_rewards, response_mask, old_log_probs, index = _make_synthetic_batch()

    oracle = _load_oracle()
    _adv_v2, _ret_v2, w_v2 = oracle(
        token_level_rewards=token_level_rewards.clone(),
        response_mask=response_mask.clone(),
        log_probs=old_log_probs.clone(),
        index=index,
        weight_offset=0.1,
    )

    import alphaapollo.trainer.codapo  # noqa: F401 — registration side-effect
    from alphaapollo.trainer.codapo import compute_codapo_advantage_v3

    batch_dict = {"old_log_probs": old_log_probs.clone()}
    _adv_v3, _ret_v3 = compute_codapo_advantage_v3(
        token_level_rewards=token_level_rewards.clone(),
        response_mask=response_mask.clone(),
        index=index,
        batch=batch_dict,
        weight_offset=0.1,
    )
    w_v3 = batch_dict["codapo_weights"]

    assert torch.allclose(w_v3, w_v2, atol=1e-5), (
        f"weights mismatch: max_diff={(w_v3 - w_v2).abs().max()}"
    )


# ----------------------------------------------------------------------------- (c)
def test_codapo_weights_sideband():
    """(c) compute_codapo_advantage_v3 mutates batch dict in place to add 'codapo_weights' (R-02)."""
    token_level_rewards, response_mask, old_log_probs, index = _make_synthetic_batch()

    import alphaapollo.trainer.codapo  # noqa: F401 — registration side-effect
    from alphaapollo.trainer.codapo import compute_codapo_advantage_v3

    batch_dict = {"old_log_probs": old_log_probs.clone()}
    assert "codapo_weights" not in batch_dict

    compute_codapo_advantage_v3(
        token_level_rewards=token_level_rewards.clone(),
        response_mask=response_mask.clone(),
        index=index,
        batch=batch_dict,
        weight_offset=0.1,
    )

    assert "codapo_weights" in batch_dict, "compute_codapo_advantage_v3 must write batch['codapo_weights'] by reference"
    assert isinstance(batch_dict["codapo_weights"], torch.Tensor)
    assert batch_dict["codapo_weights"].shape[0] == token_level_rewards.shape[0]


# ----------------------------------------------------------------------------- (d)
def test_codapo_registered():
    """(d) importing alphaapollo.trainer.codapo registers 'codapo' in ADV_ESTIMATOR_REGISTRY."""
    import alphaapollo.trainer.codapo  # noqa: F401 — registration side-effect
    from verl.trainer.ppo.core_algos import ADV_ESTIMATOR_REGISTRY, get_adv_estimator_fn
    from alphaapollo.trainer.codapo import compute_codapo_advantage_v3

    assert "codapo" in ADV_ESTIMATOR_REGISTRY
    assert get_adv_estimator_fn("codapo") is compute_codapo_advantage_v3


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
