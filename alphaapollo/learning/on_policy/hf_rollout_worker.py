"""verl 0.9 'hf' rollout — standalone HF-generate server + Ray-RPC weight transfer.

For custom architectures vLLM can't load (e.g. conv-based causal LMs). verl 0.9's rollout is
server-based: RayPPOTrainer → LLMServerClient → load_balancer → ``server.generate.remote()`` on a
Ray actor returning ``TokenOutput``. Generation NEVER goes through ``worker.self.rollout``; it goes
through a Ray actor. The actor worker is a *fused worker* whose methods are name-prefixed, so it
cannot serve ``generate`` directly. We therefore mirror the vLLM shape: a **standalone HF server
actor** (own model copy) + **Ray-RPC weight transfer** (no ZMQ — HF scale is fine over Ray).

Pieces (all model-agnostic; new arches only need an HF modeling file):

- ``HFServerActor`` — plain ``ray.remote`` class (so ``generate`` is Ray-visible). Loads the HF
  model itself; ``generate → TokenOutput``; ``load_weights(state_dict)``.
- ``HFReplica(RolloutReplica)`` — ``launch_servers`` creates the HF server actor under a
  deterministic Ray **named actor** name (vLLM does the same for its control plane).
- ``HFServerAdapter(BaseRollout)`` — bound to ``worker.self.rollout``; ``update_weights`` resolves
  the server by name via ``ray.get_actor`` and pushes the actor's per-tensor params over Ray RPC.

Address handoff = deterministic Ray named actor (``ray.get_actor("{name}_server_{replica}_{node}")``),
identical to how vLLM/SGLang couple their ServerAdapter to their server — no new verl machinery.

Launch flags:
    actor_rollout_ref.rollout.name=hf
    actor_rollout_ref.rollout.checkpoint_engine.backend=naive   # in-process path → self.rollout.update_weights
    actor_rollout_ref.model.use_remove_padding=false            # engine feeds padded [bs,seq]
    actor_rollout_ref.model.enable_gradient_checkpointing=false
"""
from __future__ import annotations

import logging
import os

import ray
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.engine_workers import ActorRolloutRefWorker
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.replica import RolloutReplica, RolloutReplicaRegistry, TokenOutput

logger = logging.getLogger(__name__)

# Debug aid: `kill -USR1 <worker_pid>` dumps all-thread Python tracebacks to stderr (Ray captures
# them into the run log) — lets you localize a hung worker WITHOUT sudo (py-spy needs ptrace). Zero
# overhead unless signaled. This is how the update_weights all_gather deadlock (see HFServerAdapter.
# update_weights) was pinned to rank0-in-collective / rank1-idle.
import signal as _signal
import sys as _sys

try:
    import faulthandler as _faulthandler

    _faulthandler.register(_signal.SIGUSR1, file=_sys.stderr, all_threads=True)
except Exception as _e:  # pragma: no cover
    logger.debug("faulthandler SIGUSR1 hook not installed: %s", _e)


# --------------------------------------------------------------------------- #
# Standalone HF server actor (vLLM-HttpServer-shaped). Plain class → ray.remote().
# --------------------------------------------------------------------------- #
class HFServerActor:
    """Loads the HF model in its own Ray actor process; serves generate + weight load."""

    def __init__(self, model_path, trust_remote_code=True, dtype="bfloat16",
                 attn_implementation="eager", response_length=256):
        import torch
        from transformers import AutoModelForCausalLM

        torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(dtype, torch.bfloat16)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=trust_remote_code, dtype=torch_dtype,
            attn_implementation=attn_implementation,
        ).cuda().eval()
        self.response_length = int(response_length)
        self.global_steps = 0
        logger.info("HFServerActor loaded model from %s (response_length=%d)", model_path, self.response_length)

    async def generate(self, request_id, *, prompt_ids, sampling_params, image_data=None,
                       video_data=None, audio_data=None, mm_processor_kwargs=None, priority=0,
                       **kwargs):
        import torch
        from transformers import GenerationConfig

        sp = sampling_params or {}
        temperature = float(sp.get("temperature", 1.0))
        top_p = float(sp.get("top_p", 1.0))
        top_k = int(sp.get("top_k", -1))
        max_tokens = (sp.get("max_tokens") or sp.get("max_new_tokens")
                      or sp.get("response_length") or self.response_length)
        do_sample = temperature > 0
        eos = (sp.get("eos_token_id") or kwargs.get("eos_token_id")
               or getattr(self.model.config, "eos_token_id", None))
        pad = sp.get("pad_token_id") or kwargs.get("pad_token_id") or eos

        device = next(self.model.parameters()).device
        ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
        attn = torch.ones_like(ids)
        gen_cfg = GenerationConfig(
            do_sample=do_sample, num_beams=1,
            temperature=max(temperature, 1e-6) if do_sample else 1.0,
            top_p=top_p, top_k=max(0, top_k), max_new_tokens=int(max_tokens),
            eos_token_id=eos, pad_token_id=pad,
        )
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = self.model.generate(
                input_ids=ids, attention_mask=attn, generation_config=gen_cfg,
                return_dict_in_generate=True, use_cache=True,
            )
        seq = out.sequences[0].tolist()
        resp = seq[len(prompt_ids):]
        return TokenOutput(token_ids=resp, stop_reason="completed")

    async def load_weights(self, state_dict, global_steps=None):
        self.model.load_state_dict(state_dict, strict=False)
        if global_steps is not None:
            self.global_steps = global_steps
        return True

    async def load_weights_from_ipc(self, handles, global_steps=None):
        """Receive CUDA-IPC handles (TRT-LLM style) and load_state_dict. Each handle is the
        ``(func, args)`` tuple from ``torch.multiprocessing.reductions.reduce_tensor``; remap
        ``args[6]`` to this actor's device (verl ``rebuild_ipc``, bucketed_weight_transfer.py:45-53)
        so the tensor is opened on our GPU. Same-GPU sender → zero copy."""
        device_id = next(self.model.parameters()).device.index
        state_dict = {}
        for name, handle in handles:
            func, args = handle
            a = list(args)
            a[6] = device_id
            state_dict[name] = func(*a)
        self.model.load_state_dict(state_dict, strict=False)
        if global_steps is not None:
            self.global_steps = global_steps
        return True

    # ---- control RPCs RolloutReplica fans out (replica.py:265-299); no-ops for HF ----
    async def wake_up(self, *args, **kwargs):
        return {}

    async def sleep(self, *args, **kwargs):
        return {}

    async def clear_kv_cache(self, *args, **kwargs):
        return {}

    async def set_global_steps(self, global_steps):
        self.global_steps = global_steps
        return {}

    async def abort_all_requests(self, *args, **kwargs):
        return {}

    async def resume_generation(self, *args, **kwargs):
        return {}

    def get_server_address(self):
        return "hf-server"

    def get_master_address(self):
        return "hf-server"


# --------------------------------------------------------------------------- #
# HF replica: builds the standalone HF server actor under a deterministic name.
# --------------------------------------------------------------------------- #
def _hf_server_name(rollout_name, replica_rank, node_rank=0):
    return f"{rollout_name}_server_{replica_rank}_{node_rank}"


class HFReplica(RolloutReplica):
    """Creates a standalone HFServerActor (Ray named actor) per replica node."""

    async def launch_servers(self):
        rollout_name = self.config.name
        # single-node smoke: node_rank 0; multi-node would iterate worker node_ids like vLLM.
        name = _hf_server_name(rollout_name, self.replica_rank, node_rank=0)
        model_path = (self.model_config.get("local_path") or self.model_config.get("path")
                      if hasattr(self.model_config, "get") else None)
        trust = bool(self.model_config.get("trust_remote_code", False)) if hasattr(self.model_config, "get") else True
        resp_len = self.config.response_length
        server = ray.remote(HFServerActor).options(
            name=name,
            # Inherit the parent's CUDA_VISIBLE_DEVICES (like vLLMHttpServer) so the server shares
            # the actor worker's GPUs instead of being GPU-isolated by Ray.
            runtime_env={"env_vars": {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"}},
        ).remote(
            model_path=model_path, trust_remote_code=trust, response_length=resp_len,
        )
        self.servers = [server]
        self._server_handle = server
        self._server_address = name
        logger.info("HFReplica launched standalone HFServerActor: %s", name)

    def _get_server_name_prefix(self):
        return f"{self.config.name}_"


# --------------------------------------------------------------------------- #
# HF ServerAdapter: bound to worker.self.rollout. Pushes actor weights to the HF server over Ray.
# --------------------------------------------------------------------------- #
class HFServerAdapter(BaseRollout):
    """Weight-sync adapter. update_weights pushes the actor's per-tensor params to the HF server
    (resolved by deterministic Ray named-actor name). resume/release are no-ops (shared nothing
    between actor and the HF server process except the pushed weights)."""

    def __init__(self, config=None, model_config=None, device_mesh=None, replica_rank=0, **kwargs):
        super().__init__(config=config, model_config=model_config, device_mesh=device_mesh)
        rollout_name = getattr(config, "name", "hf") if config is not None else "hf"
        # single-node smoke: replica 0, node 0 — must match HFReplica.launch_servers.
        self._server_name = _hf_server_name(rollout_name, replica_rank, node_rank=0)
        self._server_handle = None
        # Rank guard: verl update_weights is Dispatch.ONE_TO_ALL (every FSDP rank calls it), and
        # get_per_tensor_param returns the FULL gathered model on every rank (transformer_impl.py:
        # 838-846). So only the rank colocated on HFServerActor's GPU (rank 0) needs to push —
        # avoids N×bytes through Ray + concurrent load_state_dict race. Mirror vllm_rollout.py:77-89.
        # Single-replica smoke: rollout_rank == RANK.
        self.rollout_rank = int(os.environ.get("RANK", 0))

    def _ensure_server_handle(self):
        if self._server_handle is None:
            self._server_handle = ray.get_actor(self._server_name)
        return self._server_handle

    async def update_weights(self, weights, global_steps=None, **kwargs):
        # `weights` is a LAZY generator; iterating it runs `get_per_tensor_param -> full_tensor()`,
        # an NCCL all_gather COLLECTIVE (transformer_impl.py:838-846). EVERY rank must iterate it in
        # lockstep — if a non-rank-0 returns without iterating, rank0's all_gather DEADLOCKS (found via
        # faulthandler: rank0 pinned in transformer_impl.py:841 <genexpr>, rank1 idle). So non-rank-0
        # must still drain the generator (driving the collective) before returning. Single-GPU is fine
        # because the only rank IS rank0 and the all_gather is a self-gather.
        if self.rollout_rank != 0:
            for _ in weights:  # rank!=0: drive the all_gather collective in lockstep, discard results
                pass
            return {}
        # rank0: ship CUDA-IPC handles over Ray RPC (TRT-LLM style, trtllm_rollout.py:506-520). Ray
        # ships KB handles, not GB; HFServerActor rebuilds each tensor on the same GPU (zero copy).
        # .detach().clone() so each handle owns stable storage; `handles` keeps source tensors alive
        # until the RPC returns.
        from torch.multiprocessing.reductions import reduce_tensor
        handles = [(name, reduce_tensor(t.detach().clone())) for name, t in weights]
        ray.get(self._ensure_server_handle().load_weights_from_ipc.remote(handles, global_steps=global_steps))
        return {}

    async def resume(self, tags=None, *args, **kwargs):
        return None

    async def release(self, *args, **kwargs):
        return None

    async def generate_sequences(self, *args, **kwargs):
        raise NotImplementedError(
            "HFServerAdapter.generate_sequences unused — generation goes via the HFServerActor "
            "Ray-actor generate() (HFReplica._server_handle)."
        )


# --------------------------------------------------------------------------- #
# Worker: builds the actor via super(); self.rollout = HFServerAdapter (weight push only).
# --------------------------------------------------------------------------- #
class AAHFRolloutWorker(ActorRolloutRefWorker):
    """ActorRolloutRefWorker whose self.rollout is HFServerAdapter (hf path). Generation and
    weight transfer are both handled by the standalone HFServerActor + this adapter."""

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        import verl.workers.engine_workers as _ew

        is_hf = self.config.rollout.get("name", None) == "hf"
        orig_get_rollout_class = _ew.get_rollout_class
        if is_hf:
            _ew.get_rollout_class = lambda name, mode: HFServerAdapter
        try:
            super().init_model()
        finally:
            _ew.get_rollout_class = orig_get_rollout_class


# --------------------------------------------------------------------------- #
# Register 'hf' on import.
# --------------------------------------------------------------------------- #
def _load_hf():
    return HFReplica


try:
    RolloutReplicaRegistry.register("hf", _load_hf)
except Exception as e:  # already registered
    logger.debug("RolloutReplicaRegistry 'hf' register skipped: %s", e)
