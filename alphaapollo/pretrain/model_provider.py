"""AlphaApollo model_provider for Megatron-LM pretrain (mcore 0.18, TE or local impl).

Builds a dense ``GPTModel`` whose architecture is fully args-driven (so a Qwen2.5-
style config — GQA / SwiGLU / RMSNorm / RoPE / tied embeddings — is expressed via
torchrun CLI flags, no per-arch code). This is the AA-owned, simplified dense path
of Megatron-LM 0.18's ``gpt_builders.py`` (MoE / heterogeneous / experimental-
attention branches dropped — add them if/when needed).

Runs only in the ``alphaapollo-pretrain`` env (mcore 0.18). The 0.18 ``pretrain()``
signature requires a ``model_provider`` (0.19 folded it into the config container);
``main_pretrain`` passes ``partial(model_provider, gpt_builder)``.
"""
from __future__ import annotations

from typing import Optional

from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.training import get_args, print_rank_0
from megatron.training.arguments import core_transformer_config_from_args


def gpt_builder(args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None):
    """Build a dense mcore GPTModel. TE vs local layer-spec is chosen by --transformer-impl."""
    print_rank_0("building GPT model (AA) ...")
    if config is None:
        config = core_transformer_config_from_args(args)
    use_te = args.transformer_impl == "transformer_engine"
    transformer_layer_spec = _get_transformer_layer_spec(use_te, config)
    model = GPTModel(
        config=config,
        transformer_layer_spec=transformer_layer_spec,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        position_embedding_type=args.position_embedding_type,
        rotary_percent=args.rotary_percent,
        rotary_base=args.rotary_base,
        rope_scaling=args.use_rope_scaling,
        mtp_block_spec=None,
        vp_stage=vp_stage,
        pg_collection=pg_collection,
    )

    # Continued-pretrain: inject real HF weights into the freshly-built mcore model
    # via megatron-bridge (Qwen2 HF -> mcore mapping). Arch args must match the HF model.
    if getattr(args, "load_hf", None):
        from megatron.bridge import AutoBridge
        # mcore 0.18 TransformerConfig doesn't expose `share_embeddings_and_output_weights`,
        # but bridge.load_hf_weights reads it off model.config — set it explicitly.
        model.config.share_embeddings_and_output_weights = not args.untie_embeddings_and_output_weights
        print_rank_0(f"[AA] continued-pretrain: loading HF weights from {args.load_hf} ...")
        bridge = AutoBridge.from_hf_pretrained(args.load_hf)
        bridge.load_hf_weights([model])
        print_rank_0("[AA] HF weights loaded into mcore model.")

    return model


def _get_transformer_layer_spec(use_te, config):
    """Verbatim from Megatron-LM 0.18 gpt_builders (dense path only)."""
    if use_te:
        return get_gpt_layer_with_transformer_engine_spec(
            config.num_moe_experts,
            config.moe_grouped_gemm,
            config.qk_layernorm,
            config.multi_latent_attention,
            config.experimental_attention_variant,
            qk_l2_norm=config.qk_l2_norm,
            use_kitchen=config.use_kitchen,
            use_te_activation_func=config.use_te_activation_func,
            use_kitchen_attention=config.use_kitchen_attention,
            kitchen_attention_backend=config.kitchen_attention_backend,
            mla_down_proj_fusion=getattr(config, "mla_down_proj_fusion", False),
            use_grouped_gemm_for_dense_mlp=config.use_grouped_gemm_for_dense_mlp,
        )
    return get_gpt_layer_local_spec(
        config.num_moe_experts,
        config.moe_grouped_gemm,
        config.qk_layernorm,
        config.multi_latent_attention,
        config.experimental_attention_variant,
        normalization=config.normalization,
        use_kitchen=config.use_kitchen,
        use_kitchen_attention=config.use_kitchen_attention,
        kitchen_attention_backend=config.kitchen_attention_backend,
    )


def model_provider(
    model_builder, pre_process=True, post_process=True,
    vp_stage: Optional[int] = None, config=None, pg_collection=None,
):
    """Match Megatron's ``model_provider(model_builder, ...)`` convention.

    ``main_pretrain`` calls ``partial(model_provider, gpt_builder)`` so that
    ``pretrain()``'s model_provider(pre_process, post_process, ...) slot receives
    gpt_builder as ``model_builder`` here, and we delegate with the live args.
    """
    args = get_args()
    return model_builder(
        args, pre_process, post_process, vp_stage=vp_stage,
        config=config, pg_collection=pg_collection,
    )
