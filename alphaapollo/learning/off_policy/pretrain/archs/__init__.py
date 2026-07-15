"""Pluggable architecture framework for multi-GPU from-scratch pretrain.

Select the model architecture with ``--arch`` (an AlphaApollo arg added in
``main_pretrain``):

* ``--arch gpt`` (default): the standard args-driven dense GPT (Qwen/Llama-style)
  via the TE or local layer spec — :func:`alphaapollo.learning.off_policy.pretrain.model_provider.gpt_builder`.
* ``--arch custom:<module>:<function>``: import ``<module>.<function>`` and use it
  as the model builder. The function must have the signature::

      fn(args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None)
        -> megatron.core.models.gpt.GPTModel  (or any Megatron model)

  It builds YOUR custom architecture (custom layer spec / custom modules) and
  returns it. Megatron then trains it multi-GPU from scratch exactly like the
  default — no other changes needed. See ``example_custom.py`` for a skeleton.

Built-in named archs can be added to :data:`ARCH_REGISTRY` below (each entry is a
zero-arg callable returning a builder, to keep imports lazy).

This framework covers the PRETRAIN side only. Converting a custom arch's mcore
checkpoint to HuggingFace (for the RL env) is a separate, per-arch step — see
``checkpoint_bridge.py`` (currently Qwen2-specific); a custom arch will need its
own converter (deferred).
"""
from __future__ import annotations

import importlib
from typing import Callable


def _default_gpt_builder():
    """Lazy import to avoid any import cycle with model_provider."""
    from alphaapollo.learning.off_policy.pretrain.model_provider import gpt_builder
    return gpt_builder


# Built-in named architectures. Add a name -> zero-arg-callable(builder) here to
# register a first-class arch (callable kept lazy so heavy imports stay deferred).
ARCH_REGISTRY = {
    "gpt": _default_gpt_builder,
}


def get_model_builder(arch: str) -> Callable:
    """Resolve ``--arch`` to a model-builder callable.

    The returned callable has the gpt_builder signature:
    ``fn(args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None)``.
    """
    if arch is None:
        arch = "gpt"
    if arch.startswith("custom:"):
        spec = arch[len("custom:"):]
        mod_path, sep, attr = spec.rpartition(":")
        if not sep or not mod_path or not attr:
            raise ValueError(
                f"--arch custom: needs '<module>:<function>', got {arch!r} "
                f"(e.g. 'custom:alphaapollo.learning.off_policy.pretrain.archs.example_custom:build')"
            )
        mod = importlib.import_module(mod_path)
        if not hasattr(mod, attr):
            raise AttributeError(f"--arch custom: {mod_path} has no attribute {attr!r}")
        return getattr(mod, attr)
    if arch in ARCH_REGISTRY:
        return ARCH_REGISTRY[arch]()
    raise ValueError(
        f"unknown --arch {arch!r}; use 'gpt' or 'custom:<module>:<function>', "
        f"or register a named arch in alphaapollo.learning.off_policy.pretrain.archs.ARCH_REGISTRY"
    )
