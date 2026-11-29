"""Additional checkpoint and HF model regressions retained by Apollo."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")


pytest.importorskip("safetensors")


import torch  # noqa: E402


def _synth_decoder_sd(num_layers, hidden=4, heads=2, kv_groups=1, ffn=3, vocab=5):
    """Minimal flat-Megatron-GPT state dict with ``num_layers`` layers (tiny dims; kv_groups=1 so
    the grouped QKV split is degenerate==flat — this test is about LAYER COUNT, not QKV layout)."""
    head_dim = hidden // heads
    q, kv = heads * head_dim, kv_groups * head_dim

    def t(*shape):
        n = 1
        for s in shape:
            n *= s
        return torch.arange(n, dtype=torch.float).reshape(*shape)

    return {
        "embedding.word_embeddings.weight": t(vocab, hidden),
        "output_layer.weight": t(vocab, hidden),
        "decoder.final_layernorm.weight": t(hidden),
        "decoder.layers.self_attention.linear_qkv.weight": t(num_layers, q + 2 * kv, hidden),
        "decoder.layers.self_attention.linear_qkv.bias": t(num_layers, q + 2 * kv),
        "decoder.layers.self_attention.linear_proj.weight": t(num_layers, hidden, hidden),
        "decoder.layers.self_attention.linear_qkv.layer_norm_weight": t(num_layers, hidden),
        "decoder.layers.mlp.linear_fc1.weight": t(num_layers, 2 * ffn, hidden),
        "decoder.layers.mlp.linear_fc1.layer_norm_weight": t(num_layers, hidden),
        "decoder.layers.mlp.linear_fc2.weight": t(num_layers, hidden, ffn),
    }


def test_causal_mlp_generation_is_padding_independent():
    """Teeth-check: the causal Conv1d has a bias, so pad positions become non-zero
    after a conv layer and leak into neighbouring real tokens' causal conv windows -> the same
    prompt yields a different greedy decode when run alone vs left-padded in a batch. Per-layer
    re-masking (pad -> 0 at every conv input) makes batched == unbatched. Without the fix, the
    assert fails (solo != batched)."""
    import importlib
    import os
    import sys

    import torch

    fixture_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "fixtures", "causal_mlp_hf")
    )
    if fixture_dir not in sys.path:
        sys.path.insert(0, fixture_dir)
    modeling = importlib.import_module("modeling_causal_mlp")

    torch.manual_seed(0)
    cfg = modeling.CausalMLPConfig(
        vocab_size=64,
        hidden_size=24,
        num_hidden_layers=4,
        intermediate_size=48,
        conv_kernel=4,
        eos_token_id=63,
        pad_token_id=0,
    )
    model = modeling.CausalMLPForCausalLM(cfg).eval()

    prompt_a = [5, 6, 7]
    prompt_b = [10, 11, 12, 13, 14]
    max_p = max(len(prompt_a), len(prompt_b))  # 5
    new = 6

    # Unbatched A (no padding).
    solo = model.generate(
        input_ids=torch.tensor([prompt_a]),
        attention_mask=torch.ones(1, len(prompt_a), dtype=torch.long),
        max_new_tokens=new,
        do_sample=False,
        use_cache=False,
    )[0].tolist()
    resp_solo = solo[len(prompt_a) :]

    # Batched: A left-padded to max_p alongside B; A's real tokens are NOT at the sequence start.
    def left_pad(ids):
        return [0] * (max_p - len(ids)) + ids

    batch = model.generate(
        input_ids=torch.tensor([left_pad(prompt_a), prompt_b]),
        attention_mask=torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long),
        max_new_tokens=new,
        do_sample=False,
        use_cache=False,
    )
    resp_batched = batch[0].tolist()[max_p:]

    assert resp_solo == resp_batched, (
        f"CausalMLP generation is NOT padding-isolated: solo={resp_solo} batched={resp_batched}"
    )


def test_normalization_eps_materially_changes_logits():
    """Demonstration: normalization eps is NOT weight-preserved — identical weights with
    eps=1e-5 vs 1e-6 yield DIFFERENT logits. Hence the converter must emit the TRAINING eps, not a
    hard-coded constant. (Uses the CausalMLP fixture's LayerNorm; the principle is identical for the
    RMSNorm in the qwen2/decoder targets.)"""
    import importlib
    import os
    import sys

    import torch

    fixture_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "fixtures", "causal_mlp_hf")
    )
    if fixture_dir not in sys.path:
        sys.path.insert(0, fixture_dir)
    modeling = importlib.import_module("modeling_causal_mlp")

    def build(eps):
        torch.manual_seed(1)
        cfg = modeling.CausalMLPConfig(
            vocab_size=64, hidden_size=24, num_hidden_layers=3, intermediate_size=48, conv_kernel=4
        )
        cfg.layer_norm_eps = eps
        return modeling.CausalMLPForCausalLM(cfg).eval()

    m5, m6 = build(1e-5), build(1e-6)
    m6.load_state_dict(m5.state_dict(), strict=False)  # identical weights; only eps differs
    ids = torch.tensor([[5, 6, 7, 8]])
    with torch.no_grad():
        logits_5 = m5(ids).logits
        logits_6 = m6(ids).logits
    assert not torch.allclose(logits_5, logits_6, atol=1e-5), (
        "normalization eps did not change logits — then the F1 fix would be a no-op"
    )


def test_causal_mlp_converter_round_trip(tmp_path, monkeypatch):
    """The CausalMLP converter must (a) be registered, and (b) export a torch_dist
    checkpoint to an HF dir whose weights reload cleanly and reproduce logits. The old parity gate
    loaded an in-memory mcore state_dict DIRECTLY into the HF fixture, bypassing the export path
    entirely; this drives the converter's real read->map->write (``_load_mcore_state_dict`` is fed a
    synthetic CausalMLP sd; producing a real training torch_dist ckpt needs Megatron parallel_state
    init and is a manual GPU step, like the bridge converter)."""
    import importlib
    import os
    import sys

    import torch
    from alphahebe.backends.megatron.converters import causal_mlp as _cm
    from alphahebe.backends.megatron.converters import get_converter
    from safetensors.torch import load_file

    # (a) registered
    assert get_converter("causal_mlp").name == "causal_mlp"

    # Build a real HF fixture model; its state_dict stands in for the (synthetic) torch_dist sd.
    fixture_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "fixtures", "causal_mlp_hf")
    )
    if fixture_dir not in sys.path:
        sys.path.insert(0, fixture_dir)
    modeling = importlib.import_module("modeling_causal_mlp")

    torch.manual_seed(0)
    cfg = modeling.CausalMLPConfig(
        vocab_size=64, hidden_size=24, num_hidden_layers=3, intermediate_size=48, conv_kernel=4
    )
    cfg.layer_norm_eps = 1e-5
    src = modeling.CausalMLPForCausalLM(cfg).eval()
    synth_sd = {k: v.detach().clone() for k, v in src.state_dict().items()}

    monkeypatch.setattr(_cm, "_latest_iter_dir", lambda d: d)
    monkeypatch.setattr(_cm, "_load_mcore_state_dict", lambda d: synth_sd)

    out = str(tmp_path)
    _cm.CausalMLPConverter().export(out, out, hidden_size=24, ffn_size=48, conv_kernel=4)

    # (b) exported safetensors reload cleanly into a fresh model and reproduce
    # logits (bf16 round-trip).
    exported = load_file(os.path.join(out, "model.safetensors"))
    fresh = modeling.CausalMLPForCausalLM(cfg).eval()
    missing, unexpected = fresh.load_state_dict(exported, strict=False)
    assert not missing, f"missing keys after export: {missing[:5]}"
    assert not unexpected, f"unexpected keys after export: {unexpected[:5]}"

    ids = torch.tensor([[5, 6, 7, 8]])
    with torch.no_grad():
        src_logits = src(ids).logits.float()
        fresh_logits = fresh(ids).logits.float()
    assert torch.allclose(src_logits, fresh_logits, atol=1e-2), (
        "CausalMLP converter export did not round-trip logits"
    )


def test_qwen2_export_tie_follows_checkpoint(tmp_path, monkeypatch):
    """Untied checkpoint (output_layer.weight present) must export lm_head.weight and set
    tie_word_embeddings=False; tied checkpoint must emit no lm_head.weight and tie=True.
    The old converter hard-coded tie=True, silently discarding a trained output layer."""
    import json

    from alphahebe.backends.megatron.converters import qwen2 as _q
    from safetensors import safe_open

    monkeypatch.setattr(_q, "_latest_iter_dir", lambda d: d)
    kwargs = dict(
        num_layers=2, hidden_size=4, num_attention_heads=2, num_query_groups=1, ffn_hidden_size=3
    )

    def keys_and_cfg(sd):
        monkeypatch.setattr(_q, "_load_mcore_state_dict", lambda d: sd)
        out = str(tmp_path / ("untied" if "output_layer.weight" in sd else "tied"))
        _q.Qwen2Converter().export(out, out, **kwargs)
        with safe_open(out + "/model.safetensors", framework="pt") as f:
            keys = set(f.keys())
        return keys, json.load(open(out + "/config.json"))

    untied_sd = _synth_decoder_sd(num_layers=2)  # fixture carries output_layer.weight
    keys, cfg = keys_and_cfg(untied_sd)
    assert "lm_head.weight" in keys, "trained output layer silently dropped"
    assert cfg["tie_word_embeddings"] is False

    tied_sd = dict(untied_sd)
    del tied_sd["output_layer.weight"]
    keys, cfg = keys_and_cfg(tied_sd)
    assert "lm_head.weight" not in keys, "tied ckpt double-stores embed as lm_head"
    assert cfg["tie_word_embeddings"] is True


def test_causal_mlp_export_ships_modeling_file_and_fixture_config_shape(tmp_path, monkeypatch):
    """auto_map names modeling_causal_mlp.py — the converter must ship it (from the package,
    not tests/) so trust_remote_code resolves at RL load. The config must mirror the validated
    fixture: architectures TransformersForCausalLM (vLLM generic-wrapper fallback) and the
    transformers-5 `dtype` key."""
    import importlib
    import json
    import os
    import sys

    from alphahebe.backends.megatron.converters import causal_mlp as _cm

    fixture_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "fixtures", "causal_mlp_hf")
    )
    if fixture_dir not in sys.path:
        sys.path.insert(0, fixture_dir)
    modeling = importlib.import_module("modeling_causal_mlp")
    cfg = modeling.CausalMLPConfig(
        vocab_size=64, hidden_size=24, num_hidden_layers=2, intermediate_size=48, conv_kernel=4
    )
    synth_sd = {
        k: v.detach().clone() for k, v in modeling.CausalMLPForCausalLM(cfg).state_dict().items()
    }
    monkeypatch.setattr(_cm, "_latest_iter_dir", lambda d: d)
    monkeypatch.setattr(_cm, "_load_mcore_state_dict", lambda d: synth_sd)

    out = str(tmp_path)
    _cm.CausalMLPConverter().export(
        out, out, hidden_size=24, ffn_size=48, conv_kernel=4, eos_token_id=63
    )

    assert os.path.exists(os.path.join(out, "modeling_causal_mlp.py")), (
        "converter wrote an auto_map it does not satisfy"
    )
    shipped = open(os.path.join(out, "modeling_causal_mlp.py")).read()
    fixture = open(os.path.join(fixture_dir, "modeling_causal_mlp.py")).read()
    assert shipped == fixture, "shipped modeling file drifted from the validated fixture"

    exported_cfg = json.load(open(out + "/config.json"))
    assert exported_cfg["architectures"] == ["TransformersForCausalLM"]
    assert "dtype" in exported_cfg and "torch_dtype" not in exported_cfg
    assert exported_cfg["eos_token_id"] == 63


def test_mistral_target_skips_qkv_bias_and_warns(tmp_path, monkeypatch, capsys):
    """MistralAttention hardcodes bias=False on q/k/v too: a biased checkpoint exported to
    mistral must not emit q/k/v biases HF would drop, and the unrepresentable-bias warning
    must fire for them."""

    from alphahebe.backends.megatron.converters import decoder as _dec
    from safetensors import safe_open

    monkeypatch.setattr(_dec, "_latest_iter_dir", lambda d: d)
    monkeypatch.setattr(_dec, "_load_mcore_state_dict", lambda d: _synth_decoder_sd(num_layers=2))
    out = str(tmp_path)
    _dec.DecoderConverter().export(
        out,
        out,
        num_layers=2,
        hidden_size=4,
        num_attention_heads=2,
        num_query_groups=1,
        ffn_hidden_size=3,
        hf_model_type="mistral",
    )
    assert "linear_qkv.bias" in capsys.readouterr().out
    with safe_open(out + "/model.safetensors", framework="pt") as f:
        assert not [k for k in f.keys() if k.endswith("_proj.bias")], (
            "mistral export emitted bias tensors the target drops at load"
        )


def test_causal_mlp_export_normalizes_string_eos(tmp_path, monkeypatch):
    """The eos param flows through _resolve_eos's int() normalization — a string "63" must
    land in config.json as the int 63, not as a string that breaks GenerationConfig at
    generate time."""
    import importlib
    import json
    import os
    import sys

    from alphahebe.backends.megatron.converters import causal_mlp as _cm

    fixture_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "fixtures", "causal_mlp_hf")
    )
    if fixture_dir not in sys.path:
        sys.path.insert(0, fixture_dir)
    modeling = importlib.import_module("modeling_causal_mlp")
    cfg = modeling.CausalMLPConfig(
        vocab_size=64, hidden_size=24, num_hidden_layers=2, intermediate_size=48, conv_kernel=4
    )
    synth_sd = {
        k: v.detach().clone() for k, v in modeling.CausalMLPForCausalLM(cfg).state_dict().items()
    }
    monkeypatch.setattr(_cm, "_latest_iter_dir", lambda d: d)
    monkeypatch.setattr(_cm, "_load_mcore_state_dict", lambda d: synth_sd)

    out = str(tmp_path)
    _cm.CausalMLPConverter().export(
        out, out, hidden_size=24, ffn_size=48, conv_kernel=4, eos_token_id="63"
    )
    assert json.load(open(out + "/config.json"))["eos_token_id"] == 63


def test_decoder_attention_bias_follows_target_capability(tmp_path, monkeypatch):
    """attention_bias is target capability, not checkpoint state: Qwen2 slots are hardcoded
    on (and a bias-free ckpt zero-fills them so the load report stays clean); Mistral's are
    off; Llama's follow the trained flag."""
    import json

    from alphahebe.backends.megatron.converters import decoder as _dec
    from safetensors import safe_open

    monkeypatch.setattr(_dec, "_latest_iter_dir", lambda d: d)
    kwargs = dict(
        num_layers=2, hidden_size=4, num_attention_heads=2, num_query_groups=1, ffn_hidden_size=3
    )

    # qwen2 target, bias-FREE checkpoint: flag True + zero-filled bias tensors
    sd = _synth_decoder_sd(num_layers=2)
    del sd["decoder.layers.self_attention.linear_qkv.bias"]
    monkeypatch.setattr(_dec, "_load_mcore_state_dict", lambda d: sd)
    out = str(tmp_path / "q2")
    _dec.DecoderConverter().export(out, out, hf_model_type="qwen2", **kwargs)
    cfg = json.load(open(out + "/config.json"))
    assert cfg["attention_bias"] is True
    with safe_open(out + "/model.safetensors", framework="pt") as f:
        assert f.get_tensor("model.layers.0.self_attn.q_proj.bias") is not None

    # mistral target, biased checkpoint: flag False, no bias tensors
    monkeypatch.setattr(_dec, "_load_mcore_state_dict", lambda d: _synth_decoder_sd(num_layers=2))
    out = str(tmp_path / "ms")
    _dec.DecoderConverter().export(out, out, hf_model_type="mistral", **kwargs)
    cfg = json.load(open(out + "/config.json"))
    assert cfg["attention_bias"] is False
    with safe_open(out + "/model.safetensors", framework="pt") as f:
        assert not [k for k in f.keys() if k.endswith("_proj.bias")]

    # llama target, qkv-only-bias ckpt (the documented --disable-bias-linear --add-qkv-bias
    # layout; the synth sd carries qkv bias but no linear_proj.bias): attention_bias=True ties
    # q/k/v AND o_proj to the flag, so o_proj.bias must be zero-filled or the load reports
    # missing keys.
    out = str(tmp_path / "ll")
    _dec.DecoderConverter().export(out, out, hf_model_type="llama", **kwargs)
    cfg = json.load(open(out + "/config.json"))
    assert cfg["attention_bias"] is True
    with safe_open(out + "/model.safetensors", framework="pt") as f:
        o = f.get_tensor("model.layers.0.self_attn.o_proj.bias")
        assert float(o.abs().max()) == 0.0, "unbacked o_proj.bias must be zero-filled"
