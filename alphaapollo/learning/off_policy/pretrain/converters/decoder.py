"""Generic decoder-LLM mcore -> HuggingFace converter (Llama / Qwen2 / Mistral-style).

Generalizes the Qwen2 converter to the **standard HF decoder-only layout**, so a CUSTOM
decoder architecture — any ``BaseModelBuilder`` whose model is a Megatron ``GPTModel`` with the
standard embedding / decoder / MLP layout — can export to HuggingFace for the post-train
(SFT/RL) stage. The mcore->HF tensor mapping is identical across Llama / Qwen2 / Mistral dense
decoders; only ``config.json`` differs (``architectures`` / ``model_type`` + ``attention_bias``
/ ``tie_word_embeddings``).

This converter AUTO-DERIVES from the checkpoint:
- ``vocab_size`` (from the embedding shape),
- ``attention_bias`` (whether ``linear_qkv.bias`` is present),
- ``tie_word_embeddings`` (``True`` iff no separate ``output_layer.weight``).
So for a standard decoder arch you only pass the layer/hidden/head/ffn dims + ``hf_model_type``.

Select with ``--converter decoder`` (alias ``--converter llama``). For NON-decoder architectures
(e.g. the ``bert`` diffusion encoder, MoE, dual-encoder) write your own
``BaseCheckpointConverter`` under ``converters/`` — this one covers dense decoder-only LMs only.
"""
from __future__ import annotations

import json
import os

import torch

from alphaapollo.learning.off_policy.pretrain.base import BaseCheckpointConverter
from alphaapollo.learning.off_policy.pretrain.converters import CONVERTERS
from alphaapollo.learning.off_policy.pretrain.converters.qwen2 import (
    _latest_iter_dir,
    _load_mcore_state_dict,
)

_HF_PRESETS = {
    "qwen2": ("Qwen2ForCausalLM", "qwen2"),
    "llama": ("LlamaForCausalLM", "llama"),
    "mistral": ("MistralForCausalLM", "mistral"),
}


def _mcore_to_decoder(sd, num_layers, hidden, num_heads, num_kv_groups, ffn_hidden):
    """Map a flat Megatron GPT state dict to the standard HF decoder-only state dict.

    Handles GQA (num_kv_groups), optional q/k/v bias (auto), and tied vs untied lm_head (auto).
    Layout (mcore BLOCK [Q|K|V] and [gate|up], per attention.py / mlp.py):
      linear_qkv[i, 0:q]            -> q_proj ; [q:q+kv] -> k_proj ; [q+kv:q+2kv] -> v_proj
      linear_fc1[i, 0:ffn]          -> gate_proj ; [ffn:2ffn] -> up_proj
    """
    head_dim = hidden // num_heads
    q_dim = num_heads * head_dim
    kv_dim = num_kv_groups * head_dim
    out = {}

    emb = sd["embedding.word_embeddings.weight"].float()
    out["model.embed_tokens.weight"] = emb
    # lm_head: emit only if untied (mcore keeps a separate output_layer). If tied, transformers
    # re-ties lm_head from embed_tokens via config (tie_word_embeddings=True) — emit nothing.
    if "output_layer.weight" in sd:
        out["lm_head.weight"] = sd["output_layer.weight"].float()

    out["model.norm.weight"] = sd["decoder.final_layernorm.weight"].float()

    qkv_w = sd["decoder.layers.self_attention.linear_qkv.weight"]
    qkv_b = sd.get("decoder.layers.self_attention.linear_qkv.bias")  # (L, q+2kv) or None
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
        # Emit q/k/v bias ONLY when the arch actually has it (Llama: none; Qwen2-0.5B: has).
        if qkv_b is not None:
            b = qkv_b[i]
            out[p + "self_attn.q_proj.bias"] = b[0:q_dim].contiguous().clone()
            out[p + "self_attn.k_proj.bias"] = b[q_dim:q_dim + kv_dim].contiguous().clone()
            out[p + "self_attn.v_proj.bias"] = b[q_dim + kv_dim:q_dim + 2 * kv_dim].contiguous().clone()
            # HF attention_bias=True also expects an o_proj.bias; mcore's linear_proj has none,
            # so emit zeros (faithful: the trained model had no o bias == zero bias).
            out[p + "self_attn.o_proj.bias"] = torch.zeros(hidden)
        out[p + "self_attn.o_proj.weight"] = proj_w[i].contiguous().clone()
        out[p + "input_layernorm.weight"] = qkv_ln[i].contiguous().clone()
        fc1 = fc1_w[i]
        out[p + "mlp.gate_proj.weight"] = fc1[0:ffn_hidden].contiguous().clone()
        out[p + "mlp.up_proj.weight"] = fc1[ffn_hidden:2 * ffn_hidden].contiguous().clone()
        out[p + "mlp.down_proj.weight"] = fc2_w[i].contiguous().clone()
        out[p + "post_attention_layernorm.weight"] = fc1_ln[i].contiguous().clone()
    return out


def _decoder_config(hf_model_type, num_layers, hidden, num_heads, num_kv_groups,
                    ffn_hidden, vocab_size, rope_theta, max_position_embeddings,
                    attention_bias, tie_word_embeddings):
    arch, model_type = _HF_PRESETS.get(hf_model_type, (f"{hf_model_type.title()}ForCausalLM", hf_model_type))
    return {
        "architectures": [arch], "model_type": model_type,
        "hidden_size": hidden, "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads, "num_key_value_heads": num_kv_groups,
        "intermediate_size": ffn_hidden, "vocab_size": vocab_size,
        "hidden_act": "silu", "rms_norm_eps": 1e-6,
        "rope_theta": rope_theta, "max_position_embeddings": max_position_embeddings,
        "tie_word_embeddings": tie_word_embeddings, "attention_bias": attention_bias,
        "torch_dtype": "bfloat16", "use_cache": True,
    }


@CONVERTERS.register("llama")
@CONVERTERS.register("decoder")
class DecoderConverter(BaseCheckpointConverter):
    """Generic Megatron-GPT -> HuggingFace decoder-only LM (Llama/Qwen2/Mistral layout)."""

    name = "decoder"

    def export(
        self, mcore_ckpt_dir: str, hf_out_dir: str, *,
        num_layers: int = 28, hidden_size: int = 896, num_attention_heads: int = 14,
        num_query_groups: int = 2, ffn_hidden_size: int = 4864, vocab_size: int = 151936,
        rope_theta: float = 1_000_000, max_position_embeddings: int = 32_768,
        hf_model_type: str = "qwen2",
    ) -> str:
        """Convert a Megatron-LM decoder dist-checkpoint to a HuggingFace decoder-only LM dir.

        ``hf_model_type`` picks the HF target (``qwen2`` | ``llama`` | ``mistral``). vocab,
        attention_bias, and tie_word_embeddings are auto-derived from the checkpoint.
        """
        from safetensors.torch import save_file

        iter_dir = _latest_iter_dir(mcore_ckpt_dir)
        sd = _load_mcore_state_dict(iter_dir)

        # auto-derive the things that must match the real ckpt or the HF load shape-mismatches
        actual_vocab = int(sd["embedding.word_embeddings.weight"].shape[0])
        has_bias = "decoder.layers.self_attention.linear_qkv.bias" in sd
        tied = "output_layer.weight" not in sd  # no separate output layer -> embeddings tied

        hf = _mcore_to_decoder(
            sd, num_layers, hidden_size, num_attention_heads, num_query_groups, ffn_hidden_size
        )
        hf = {k: v.contiguous() for k, v in hf.items()}
        os.makedirs(hf_out_dir, exist_ok=True)
        save_file(hf, os.path.join(hf_out_dir, "model.safetensors"), metadata={"format": "pt"})
        with open(os.path.join(hf_out_dir, "config.json"), "w") as f:
            json.dump(_decoder_config(
                hf_model_type, num_layers, hidden_size, num_attention_heads, num_query_groups,
                ffn_hidden_size, actual_vocab, rope_theta, max_position_embeddings,
                attention_bias=has_bias, tie_word_embeddings=tied,
            ), f, indent=2)
        print(f"[decoder] exported {len(hf)} tensors -> {hf_out_dir} "
              f"(hf={hf_model_type}, vocab={actual_vocab}, attn_bias={has_bias}, tied={tied})")
        return hf_out_dir
