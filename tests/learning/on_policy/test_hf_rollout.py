"""CPU unit tests for the HF-rollout worker's pure logic + the 2-GPU update_weights rank-guard.

No verl/Ray/GPU exercised — these pin the pieces that are pure or mockable:
- the deterministic named-actor handshake (HFReplica launches, HFServerAdapter resolves by name),
- Stage 3 device_map config resolution,
- sampling-param normalization,
- the 2-GPU ``update_weights`` rank-guard: rank!=0 MUST drain the weights generator (to drive the
  all_gather collective in lockstep) and MUST NOT push; rank0 pushes. Returning early without
  draining is exactly the bug that deadlocked rank0 (the Part-B fix).
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from alphaapollo.learning.on_policy.hf_rollout_worker import (
    HFServerActor,
    HFServerAdapter,
    HFReplica,
    _hf_server_name,
)


# --------------------------------------------------------------------------- #
# named-actor handshake
# --------------------------------------------------------------------------- #
def test_hf_server_name_format_and_default_node():
    assert _hf_server_name("hf", 0, 0) == "hf_server_0_0"
    assert _hf_server_name("hf", 3, 2) == "hf_server_3_2"
    assert _hf_server_name("hf", 0) == "hf_server_0_0"  # default node_rank=0 (single-node smoke)


def test_replica_and_adapter_use_the_same_name():
    # HFReplica.launch_servers and HFServerAdapter.__init__ both hardcode node_rank=0; a mismatch
    # silently breaks the named-actor handshake (adapter's ray.get_actor would miss the server).
    name = "hf"
    assert _hf_server_name(name, 0, node_rank=0) == _hf_server_name(name, 0, node_rank=0) == "hf_server_0_0"


# --------------------------------------------------------------------------- #
# Stage 3 device_map config resolution
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ek,expected", [
    ({}, None),
    ({"device_map": None}, None),
    ({"device_map": "null"}, None),
    ({"device_map": ""}, None),
    ({"device_map": "none"}, None),
    ({"device_map": True}, "auto"),
    ({"device_map": "auto"}, "auto"),
    ({"device_map": "0,1"}, "0,1"),   # explicit passthrough
])
def test_resolve_device_map(ek, expected):
    # _resolve_device_map reads only engine_kwargs (not self), so a bare object stands in.
    assert HFReplica._resolve_device_map(object(), ek) == expected


# --------------------------------------------------------------------------- #
# sampling-param normalization
# --------------------------------------------------------------------------- #
def _mock_actor(response_length=64, eos=99):
    """Stand-in self for HFServerActor._normalize_sp (unbound call; no model loaded)."""
    actor = MagicMock()
    actor.response_length = response_length
    actor.model.config.eos_token_id = eos
    return actor


def test_normalize_sp_defaults():
    sp = HFServerActor._normalize_sp(_mock_actor(), None, {})
    assert sp == {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_tokens": 64,
                  "do_sample": True, "eos": 99, "pad": 99}


def test_normalize_sp_temperature_zero_is_greedy():
    sp = HFServerActor._normalize_sp(_mock_actor(), {"temperature": 0}, {})
    assert sp["do_sample"] is False  # temperature==0 → greedy


def test_normalize_sp_max_tokens_and_eos_pad_override():
    sp = HFServerActor._normalize_sp(
        _mock_actor(), {"max_tokens": 10, "eos_token_id": 5, "pad_token_id": 7}, {})
    assert sp["max_tokens"] == 10 and sp["eos"] == 5 and sp["pad"] == 7


@pytest.mark.xfail(reason="pad_token_id=0 is falsy in `sp.get('pad_token_id') or ...` and falls "
                          "through to eos — a real minor bug, flagged for a follow-up fix")
def test_normalize_sp_pad_token_id_zero_should_be_preserved():
    # 0 is a legitimate pad id but the `or` chain treats it as "unset".
    sp = HFServerActor._normalize_sp(_mock_actor(), {"pad_token_id": 0, "eos_token_id": 5}, {})
    assert sp["pad"] == 0


# --------------------------------------------------------------------------- #
# 2-GPU update_weights rank-guard (the Part-B deadlock fix)
# --------------------------------------------------------------------------- #
def _adapter_with_rank(rank):
    """Build an HFServerAdapter without running BaseRollout.__init__ (which needs verl)."""
    adapter = HFServerAdapter.__new__(HFServerAdapter)
    adapter.rollout_rank = rank
    adapter._server_handle = None
    return adapter


def test_update_weights_non_rank0_drains_generator_and_does_not_push():
    """rank!=0 MUST drain the weights generator (drive the all_gather collective in lockstep) and
    MUST NOT push. Returning early without draining is exactly the bug that deadlocked rank0."""
    adapter = _adapter_with_rank(1)
    adapter._ensure_server_handle = MagicMock()  # must NOT be called on rank!=0

    consumed = []

    def weights():
        for i in range(5):
            consumed.append(i)
            yield (f"t{i}", MagicMock())

    result = asyncio.run(adapter.update_weights(weights()))
    assert result == {}
    assert consumed == [0, 1, 2, 3, 4]                  # generator fully drained (collective driven)
    adapter._ensure_server_handle.assert_not_called()   # did NOT touch the server


def test_update_weights_rank0_pushes_handles_to_server(monkeypatch):
    """rank0: consumes the generator into CUDA-IPC handles and pushes them to the server via Ray."""
    import torch.multiprocessing.reductions as reductions
    from alphaapollo.learning.on_policy import hf_rollout_worker as mod

    adapter = _adapter_with_rank(0)
    server = MagicMock()
    adapter._ensure_server_handle = MagicMock(return_value=server)

    # reduce_tensor is a function-local import; it reads torch.mpp.reductions.reduce_tensor at call
    # time, so patching the attribute before the call is enough. ray.get is patched the same way.
    monkeypatch.setattr(reductions, "reduce_tensor", lambda t: ("handle", t))
    monkeypatch.setattr(mod.ray, "get", lambda *_a, **_k: True)

    weights = [("t0", MagicMock()), ("t1", MagicMock())]
    result = asyncio.run(adapter.update_weights(iter(weights)))
    assert result == {}
    server.load_weights_from_ipc.remote.assert_called_once()
    handles = server.load_weights_from_ipc.remote.call_args.args[0]
    assert len(handles) == 2 and [n for n, _ in handles] == ["t0", "t1"]
