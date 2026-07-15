"""AlphaApollo pretrain entry point (Megatron-LM, verl-free).

Drives Megatron-LM's config-container pretrain path against **mcore 0.18** (the
version ``megatron-bridge`` 0.5.0 pins — see ``docs/design/pretrain-extension.md``).
Mirrors ``pretrain_gpt.py``'s ``__main__`` but lives under ``alphaapollo.learning.off_policy.pretrain``
(a verl-free leaf) and wires AlphaApollo's data/forward/model providers:

    parse_and_validate_args()                                  # megatron.training.arguments
    -> pretrain_cfg_container_from_args(args) -> PretrainConfigContainer
    -> pretrain(cfg, datasets_provider, model_provider, ModelType, forward_step)

The 0.18 ``pretrain()`` signature REQUIRES a ``model_provider`` (0.19 folded it
into the config container). We pass ``partial(model_provider, gpt_builder)`` from
``alphaapollo.learning.off_policy.pretrain.model_provider`` — it builds a dense args-driven ``GPTModel``
(TE or local layer spec from ``--transformer-impl``). Megatron uses its OWN argparse
(NOT Hydra) — launch with torchrun + CLI flags (see
``examples/pretrain/run_pretrain_qwen_smoke.sh``).

Runs in the ``alphaapollo-pretrain`` conda env (torch 2.12+cu13 + TE 2.17 +
megatron-core 0.18 clone at /home/tangyujiang/Megatron-LM-bridge). Heavy imports
are inside ``main_entry`` so the module is import-safe without a GPU.
"""
from __future__ import annotations

import time
from functools import partial

# Capture program start time BEFORE any heavy import (Megatron's timing report).
_PROGRAM_START_TIME = time.time()


def _extra_args(parser):
    """AlphaApollo-specific Megatron args."""
    group = parser.add_argument_group(title="alphaapollo")
    group.add_argument(
        "--load-hf", type=str, default=None,
        help="HuggingFace model dir to load weights from (continued-pretrain). "
             "The mcore arch args (--num-layers/--hidden-size/--add-qkv-bias/...) "
             "MUST match this HF model or the weight mapping will shape-mismatch.",
    )
    group.add_argument(
        "--arch", type=str, default="gpt",
        help="Model architecture for from-scratch pretrain. 'gpt' (default) = the "
             "args-driven dense GPT (Qwen/Llama-style). 'custom:<module>:<function>' "
             "= import that function as the model builder (your custom layer spec / "
             "modules). See alphaapollo/learning/off_policy/pretrain/archs/.",
    )
    return parser


def main_entry() -> None:
    # Heavy / Megatron imports are deferred so `import alphaapollo.learning.off_policy.pretrain.main_pretrain`
    # works without a GPU (and without verl, since this is a verl-free leaf).
    from megatron.core.enums import ModelType
    from megatron.training import inprocess_restart, pretrain, set_startup_timestamps
    from megatron.training.argument_utils import pretrain_cfg_container_from_args
    from megatron.training.arguments import parse_and_validate_args

    from alphaapollo.learning.off_policy.pretrain.archs import get_model_builder
    from alphaapollo.learning.off_policy.pretrain.data import train_valid_test_datasets_provider
    from alphaapollo.learning.off_policy.pretrain.forward_step import forward_step
    from alphaapollo.learning.off_policy.pretrain.model_provider import model_provider

    _main_entry_time = time.time()
    set_startup_timestamps(program_start=_PROGRAM_START_TIME, main_entry=_main_entry_time)

    # Megatron parses its own (large) argparse namespace. Default tokenizer is
    # HF-compatible (Qwen-friendly); override any flag on the torchrun CLI.
    args = parse_and_validate_args(
        extra_args_provider=_extra_args,
        args_defaults={"tokenizer_type": "HuggingFaceTokenizer"},
    )
    full_config = pretrain_cfg_container_from_args(args)

    # TODO(pretrain → real Qwen weights): for true Qwen2.5-0.5B continued-pretrain,
    # load HF weights via ``megatron.bridge.AutoBridge.from_hf_pretrained`` and feed
    # them through gpt_builder's ``config=`` override, or convert HF->mcore separately.
    # The args-driven dense GPTModel above is validated for from-scratch mock pretrain.

    setattr(train_valid_test_datasets_provider, "is_distributed", True)
    pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    # 0.18 signature: pretrain(cfg, datasets_provider, model_provider, ModelType, forward_step).
    # The model_builder is resolved from --arch (default 'gpt'; or 'custom:<module>:<fn>').
    model_builder = get_model_builder(getattr(args, "arch", "gpt"))
    pretrain(
        full_config,
        train_valid_test_datasets_provider,
        partial(model_provider, model_builder),
        ModelType.encoder_or_decoder,
        forward_step,
        store=store,
    )


if __name__ == "__main__":
    main_entry()
