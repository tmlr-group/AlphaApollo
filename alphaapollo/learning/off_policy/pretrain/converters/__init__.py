"""mcore -> HuggingFace checkpoint converters (registry + selection).

Three paths to convert a Megatron-LM ``torch_dist`` checkpoint to a HuggingFace model dir:

- **A — ``bridge``** : automatic, via ``megatron.bridge.AutoBridge``. Any of bridge's ~50
  supported families (Qwen2/3, Llama, Mistral, Gemma, Deepseek, MoE, MLA, ...) converts with
  bridge's maintained mappings (GQA/MoE/MLA layouts handled correctly for you). Best for any
  STANDARD architecture family. Pass the target HF config via ``hf_config=``.
- **B — ``mapping``** : declarative JSON rules (no Python). Any architecture you can describe as
  tensor-rename/split/per-layer/zero-fill rules, incl. GQA QKV via ``"split": "qkv_grouped"``. Best
  when bridge has no spec and you want a config-driven, no-code path.
- **D — ``custom:<module>:<Cls>``** : a user converter subclassing
  :class:`BaseCheckpointConverter` and implementing ``export(mcore_ckpt_dir, hf_out_dir, **opts)``.
  Best for novel architectures needing custom logic. Reusable helpers for D authors:
  ``_split_qkv_grouped``, ``_load_mcore_state_dict``, ``_latest_iter_dir``
  (from :mod:`...converters.qwen2`).

Resolve any of the above with ``get_converter(name)`` or the CLI ``--converter <name|custom:...>``.
The HF directory on disk is the only crossing from pretrain to the RL/SFT side.
"""
from __future__ import annotations

from alphaapollo.learning.off_policy.pretrain.base import BaseCheckpointConverter, Registry

CONVERTERS = Registry("converter")


def get_converter(name: str) -> BaseCheckpointConverter:
    """Resolve a converter by name (or ``custom:<mod>:<Cls>``), e.g. ``get_converter('bridge')``."""
    return CONVERTERS.get_or_custom(name)


# Side-effect registration — MUST follow the CONVERTERS definition above.
from alphaapollo.learning.off_policy.pretrain.converters import (  # noqa: E402,F401
    bridge,
    decoder,
    mapping,
    qwen2,
)

__all__ = ["CONVERTERS", "get_converter"]
