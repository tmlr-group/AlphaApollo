"""mcore (Megatron-LM) dist-checkpoint  ->  HuggingFace Qwen2ForCausalLM.

The **only interface** between the Megatron-LM pretrain process and verl/vLLM
(see ``docs/design/pretrain-extension.md`` §3, §6): pretrain writes a Megatron
torch_dist checkpoint; this module exports it to HuggingFace ``Qwen2ForCausalLM``
format, which verl/vLLM consume via ``model.path=<hf_dir>``.

Hand-written converter — the validated primary mcore->HF path. megatron-bridge's
``AutoBridge`` IS now installed in the alphaapollo-pretrain env (two-env split)
and could replace this for standard families, but this hand path is kept because
it explicitly handles the Qwen2.5-0.5B nuances (tied lm_head, q/k/v bias) that a
generic auto-export can silently get wrong. Verified against mcore 0.18 TE and
0.19 local checkpoints. NOTE: this writes only config.json + model.safetensors —
copy tokenizer files into ``hf_out_dir`` separately before RL use.

  mcore (flat, layers stacked on dim 0)         -> Qwen2
  ---------------------------------------------- + --------------------------------
  embedding.word_embeddings.weight              -> model.embed_tokens.weight (+lm_head, tied)
  decoder.final_layernorm.weight                -> model.norm.weight
  decoder.layers.self_attention.linear_qkv.weight (L,1152,896)
      [i, 0:896]   Q (14 heads)                 -> model.layers.{i}.self_attn.q_proj.weight
      [i, 896:1024] K (2 kv heads)              -> model.layers.{i}.self_attn.k_proj.weight
      [i,1024:1152] V (2 kv heads)              -> model.layers.{i}.self_attn.v_proj.weight
      (BLOCK layout [Q|K|V] — megatron/core/transformer/attention.py:1640)
  decoder.layers.self_attention.linear_qkv.layer_norm_weight -> .input_layernorm.weight
  decoder.layers.self_attention.linear_proj.weight           -> .self_attn.o_proj.weight
  decoder.layers.mlp.linear_fc1.weight (L,9728,896)
      [i, 0:4864] gate                          -> model.layers.{i}.mlp.gate_proj.weight
      [i,4864:9728] up                          -> model.layers.{i}.mlp.up_proj.weight
  decoder.layers.mlp.linear_fc1.layer_norm_weight -> .post_attention_layernorm.weight
  decoder.layers.mlp.linear_fc2.weight           -> .mlp.down_proj.weight
  *-bias                                         -> DROP (Qwen2 has attention_bias/mlp_bias=False)

NOTE: the gate|up order is assumed [gate, up] (mcore SwiGLU convention); verify
via a round-trip against a real Qwen2.5-0.5B checkpoint and flip if mismatched.
"""
from __future__ import annotations

import json
import os
import pickle

import torch
from torch.distributed.checkpoint import FileSystemReader
import torch.distributed.checkpoint as dcp


def _latest_iter_dir(ckpt_dir: str) -> str:
    latest = os.path.join(ckpt_dir, "latest_checkpointed_iteration.txt")
    with open(latest) as f:
        it = f.read().strip()
    return os.path.join(ckpt_dir, f"iter_{int(it):07d}")


def _load_mcore_state_dict(iter_dir: str) -> dict:
    """Load the model tensors from a Megatron torch_dist checkpoint (standalone)."""
    with open(os.path.join(iter_dir, ".metadata"), "rb") as f:
        meta = pickle.load(f)
    sd: dict[str, torch.Tensor] = {}
    for k, v in meta.state_dict_metadata.items():
        ks = str(k)
        if ks.startswith(("optimizer.", "rng_state", "rerun_state", "dataloader")):
            continue
        try:
            sh = tuple(v.size)
        except Exception:
            continue
        if not (sh and all(isinstance(d, int) for d in sh)):
            continue
        sd[ks] = torch.zeros(sh, dtype=torch.float32)
    dcp.load(sd, checkpoint_id=iter_dir, storage_reader=FileSystemReader(iter_dir))
    return sd


def _mcore_to_qwen2(
    sd: dict, num_layers=28, hidden=896, num_heads=14, num_kv_groups=2, ffn_hidden=4864
) -> dict:
    head_dim = hidden // num_heads
    q_dim = num_heads * head_dim          # 896
    kv_dim = num_kv_groups * head_dim     # 128
    out: dict[str, torch.Tensor] = {}
    emb = sd["embedding.word_embeddings.weight"].float()
    out["model.embed_tokens.weight"] = emb
    # lm_head is TIED to embed_tokens (Qwen2.5-0.5B tie_word_embeddings=True) — do NOT
    # emit a separate lm_head.weight; transformers re-ties it from config.
    out["model.norm.weight"] = sd["decoder.final_layernorm.weight"].float()
    qkv_w = sd["decoder.layers.self_attention.linear_qkv.weight"]
    qkv_b = sd.get("decoder.layers.self_attention.linear_qkv.bias")  # (L,1152) or None
    proj_w = sd["decoder.layers.self_attention.linear_proj.weight"]
    qkv_ln = sd["decoder.layers.self_attention.linear_qkv.layer_norm_weight"]
    fc1_w = sd["decoder.layers.mlp.linear_fc1.weight"]
    fc1_ln = sd["decoder.layers.mlp.linear_fc1.layer_norm_weight"]
    fc2_w = sd["decoder.layers.mlp.linear_fc2.weight"]
    for i in range(num_layers):
        p = f"model.layers.{i}."
        qkv = qkv_w[i]
        out[p + "self_attn.q_proj.weight"] = qkv[0:q_dim].contiguous().clone()
        out[p + "self_attn.k_proj.weight"] = qkv[q_dim:q_dim + kv_dim].contiguous().clone()
        out[p + "self_attn.v_proj.weight"] = qkv[q_dim + kv_dim:q_dim + 2 * kv_dim].contiguous().clone()
        # Attn bias: transformers/vllm 4.57/0.12 create q/k/v bias even with
        # attention_bias=False, so the checkpoint MUST provide them. Map from
        # mcore's fused linear_qkv.bias (block [Q|K|V]) when present; else zeros.
        if qkv_b is not None:
            b = qkv_b[i]
            out[p + "self_attn.q_proj.bias"] = b[0:q_dim].contiguous().clone()
            out[p + "self_attn.k_proj.bias"] = b[q_dim:q_dim + kv_dim].contiguous().clone()
            out[p + "self_attn.v_proj.bias"] = b[q_dim + kv_dim:q_dim + 2 * kv_dim].contiguous().clone()
        else:
            out[p + "self_attn.q_proj.bias"] = torch.zeros(q_dim)
            out[p + "self_attn.k_proj.bias"] = torch.zeros(kv_dim)
            out[p + "self_attn.v_proj.bias"] = torch.zeros(kv_dim)
        out[p + "self_attn.o_proj.weight"] = proj_w[i].contiguous().clone()
        out[p + "input_layernorm.weight"] = qkv_ln[i].contiguous().clone()
        fc1 = fc1_w[i]
        out[p + "mlp.gate_proj.weight"] = fc1[0:ffn_hidden].contiguous().clone()
        out[p + "mlp.up_proj.weight"] = fc1[ffn_hidden:2 * ffn_hidden].contiguous().clone()
        out[p + "mlp.down_proj.weight"] = fc2_w[i].contiguous().clone()
        out[p + "post_attention_layernorm.weight"] = fc1_ln[i].contiguous().clone()
    return out


def _qwen2_config(num_layers=28, hidden=896, num_heads=14, num_kv_groups=2,
                  ffn_hidden=4864, vocab_size=151936, rope_theta=1_000_000,
                  max_position_embeddings=32_768) -> dict:
    return {
        "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
        "hidden_size": hidden, "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads, "num_key_value_heads": num_kv_groups,
        "intermediate_size": ffn_hidden, "vocab_size": vocab_size,
        "hidden_act": "silu", "rms_norm_eps": 1e-6,
        "rope_theta": rope_theta, "max_position_embeddings": max_position_embeddings,
        "tie_word_embeddings": True, "attention_bias": True,
        "torch_dtype": "bfloat16", "use_cache": True,
    }


def export_mcore_to_hf(
    mcore_ckpt_dir: str, hf_out_dir: str, *,
    num_layers: int = 28, hidden_size: int = 896, num_attention_heads: int = 14,
    num_query_groups: int = 2, ffn_hidden_size: int = 4864, vocab_size: int = 151936,
    rope_theta: float = 1_000_000, max_position_embeddings: int = 32_768,
) -> str:
    """Convert a Megatron-LM Qwen-arch dist-checkpoint to HuggingFace Qwen2."""
    from safetensors.torch import save_file

    iter_dir = _latest_iter_dir(mcore_ckpt_dir)
    sd = _load_mcore_state_dict(iter_dir)
    # Megatron pads vocab to make_vocab_size_divisible_by and may use the tokenizer's
    # actual vocab (overriding --vocab-size); the HF config MUST match the real
    # embedding size in the checkpoint or the HF load shape-mismatches.
    actual_vocab = int(sd["embedding.word_embeddings.weight"].shape[0])
    qwen2 = _mcore_to_qwen2(
        sd, num_layers, hidden_size, num_attention_heads, num_query_groups, ffn_hidden_size
    )
    qwen2 = {k: v.contiguous() for k, v in qwen2.items()}
    os.makedirs(hf_out_dir, exist_ok=True)
    save_file(qwen2, os.path.join(hf_out_dir, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(hf_out_dir, "config.json"), "w") as f:
        json.dump(_qwen2_config(num_layers, hidden_size, num_attention_heads, num_query_groups,
                                ffn_hidden_size, actual_vocab, rope_theta, max_position_embeddings), f, indent=2)
    print(f"[checkpoint_bridge] exported {len(qwen2)} tensors -> {hf_out_dir}")
    return hf_out_dir
