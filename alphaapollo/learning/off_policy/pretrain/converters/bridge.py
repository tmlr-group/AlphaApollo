"""Bridge-based mcore -> HuggingFace converter (automatic, ~50 model families).

Uses ``megatron.bridge.AutoBridge`` so any of bridge's supported families (Qwen2/3, Llama,
Mistral, Gemma, Deepseek, MoE, MLA, ...) converts out-of-the-box with bridge's battle-tested
mappings — which get GQA per-group QKV / MoE expert / MLA layouts right automatically, with no
hand-written tensor math on our side.

Works on **native** mcore ``torch_dist`` checkpoints (those saved by Megatron-LM ``pretrain``,
which carry ``args``): bridge's checkpoint loader is hardwired to a bridge/legacy-MLM format and
``AutoBridge.load_megatron_model`` can't forward ``model_type`` (it asserts ``model_type in
("gpt","mamba")`` with None for a bare config). So we use bridge's **training** loader
``megatron.bridge.training.model_load_save.load_megatron_model(path, model_type="gpt")`` — it
builds the GPTModel from the ckpt's saved ``args`` and loads the weights — then
``AutoBridge.save_hf_pretrained(model, out)`` exports from the model's parameters (this direction
has NO mcore-0.18 drift; the known drift is HF->mcore only).

This is the recommended path for any STANDARD architecture family. For a novel architecture bridge
has no spec for (e.g. CausalMLP), use ``--converter mapping`` (B, JSON rules) or a custom
converter (D, ``--converter custom:<module>:<Cls>``).
"""
from __future__ import annotations

from alphaapollo.learning.off_policy.pretrain.base import BaseCheckpointConverter
from alphaapollo.learning.off_policy.pretrain.converters import CONVERTERS


@CONVERTERS.register("bridge")
class BridgeConverter(BaseCheckpointConverter):
    """Convert a Megatron-LM torch_dist checkpoint to HuggingFace via megatron-bridge AutoBridge.

    ``hf_config`` (passed to :meth:`export`) identifies the target HF architecture and so the
    conversion mapping bridge applies. Pass a ``transformers.PretrainedConfig`` or anything
    ``AutoConfig.from_pretrained`` accepts (path / dir / hub id).
    """

    name = "bridge"

    def export(self, mcore_ckpt_dir: str, hf_out_dir: str, *, hf_config, **opts) -> str:
        """Convert ``mcore_ckpt_dir`` -> ``hf_out_dir`` via AutoBridge.

        Args:
            mcore_ckpt_dir: Megatron-LM ``torch_dist`` checkpoint dir (must carry ``args``).
            hf_out_dir: output HuggingFace model dir.
            hf_config: target HF architecture — a ``PretrainedConfig`` or a path/dir/model-id.
        """
        import transformers
        from megatron.bridge import AutoBridge
        from megatron.bridge.training.model_load_save import load_megatron_model

        from alphaapollo.learning.off_policy.pretrain.converters.qwen2 import _latest_iter_dir

        if isinstance(hf_config, str):
            hf_config = transformers.AutoConfig.from_pretrained(hf_config)
        if not AutoBridge.supports(hf_config):
            raise ValueError(
                f"[bridge] AutoBridge has no spec for model_type="
                f"{getattr(hf_config, 'model_type', '?')!r}. For a novel architecture use "
                f"`--converter mapping` (B) or a custom converter (D).")

        bridge = AutoBridge.from_hf_config(hf_config)
        # Resolve the iteration dir (the actual dist checkpoint with common.pt=args + .distcp).
        # bridge's load_megatron_model passes the path straight to load_common_state_dict without
        # resolving parent->iter, so we hand it the iter dir (same _latest_iter_dir the other
        # converters use).
        iter_dir = _latest_iter_dir(mcore_ckpt_dir)
        # Build + load the mcore model. bridge's TRAINING loader (NOT AutoBridge.load_megatron_model,
        # which can't forward model_type) builds the model from the ckpt's saved `args` + loads
        # weights. It accepts model_type in {"gpt", "mamba"}: transformer-family / MoE / MLA arches
        # are GPT-representable; Mamba needs "mamba".
        mt = (getattr(hf_config, "model_type", "") or "").lower()
        model_type = "mamba" if "mamba" in mt else "gpt"
        model = load_megatron_model(iter_dir, model_type=model_type)
        bridge.save_hf_pretrained(model, hf_out_dir)
        print(f"[bridge] exported via AutoBridge ({getattr(hf_config, 'model_type', '?r')}, "
              f"model_type={model_type!r}) -> {hf_out_dir}")
        return hf_out_dir
