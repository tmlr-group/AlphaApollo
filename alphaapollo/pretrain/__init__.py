"""AlphaApollo pretrain — Megatron-LM-backed pretraining extension.

Verl-free leaf package: this package imports nothing from ``verl`` and nothing
from the verl-coupled parts of ``alphaapollo`` (trainer / workflows), so it is
importable in a runtime that does not have verl on the path. The user-facing
entry point is ``alphaapollo.trainer.main_pretrain``.

Design contract (see ``docs/design/pretrain-extension.md``):
  * Pretrain runs on standalone Megatron-LM (``megatron-core``), driven by
    Megatron's own argparse + ``PretrainConfigContainer`` — *not* Hydra.
  * The only interface to the RL/SFT side is a HuggingFace-format checkpoint
    on disk (see :mod:`alphaapollo.pretrain.checkpoint_bridge`).
  * Additive only — zero edits to ``third_party/verl`` or existing trainer files.

NOTE: written against megatron-core 0.19.0 source (clone at
``/home/tangyujiang/Megatron-LM``, commit ``4828d65``). Runtime-verify every
module once the GPU env (``alphaapollo-v3``) is installed.
"""

__all__: list[str] = []
