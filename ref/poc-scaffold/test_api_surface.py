"""API 面 gate:把计划里「据计划/已确认」但没用代码钉死的灰色区,变成实测断言。

覆盖 V / G / N / C / B / F / H 七个灰色区,全是 import/introspection 级,无需 GPU。
任一断言变红 = verl 升级动了对应接口,迁移假设需复核。

运行:  python ref/poc-scaffold/test_api_surface.py
或:    pytest ref/poc-scaffold/test_api_surface.py -q
"""

from __future__ import annotations

import inspect
import sys
from dataclasses import fields
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- V
def test_config_schema_is_strict_struct():
    """V(🔴 硬崩):omega_conf_to_dataclass 对 dataclass 没有的 key 硬崩(非软丢)。"""
    from omegaconf import OmegaConf
    from verl.trainer.config import AlgoConfig
    from verl.utils.config import omega_conf_to_dataclass

    base = OmegaConf.to_container(OmegaConf.structured(AlgoConfig))
    base["totally_made_up_key"] = 123
    import pytest
    with pytest.raises(Exception) as ei:    # ConfigKeyError
        omega_conf_to_dataclass(OmegaConf.create(base), AlgoConfig)
    assert "totally_made_up_key" in str(ei.value)


def test_invalid_action_penalty_not_in_actor_config():
    """V:自定义字段不在 ActorConfig → 必须挪到 alphaapollo.* namespace(否则 worker 初始化崩)。"""
    from verl.workers.config import FSDPActorConfig
    af = {f.name for f in fields(FSDPActorConfig)}
    assert "use_invalid_action_penalty" not in af
    assert "invalid_action_penalty_coef" not in af


def test_filter_groups_and_pf_ppo_are_safe():
    """V:这两个 fork 用的字段在 verl 0.9 AlgoConfig 里有 → 留在 algorithm.* 安全。"""
    from verl.trainer.config import AlgoConfig
    alf = {f.name for f in fields(AlgoConfig)}
    assert "filter_groups" in alf and "pf_ppo" in alf


# ----------------------------------------------------------------------------- G
def test_reward_manager_registry_contract():
    """G:AbstractRewardManager.__call__ 签名匹配 EpisodeRewardManager;normalize_by_length 走 reward_kwargs。"""
    from verl.workers.reward_manager.abstract import AbstractRewardManager
    from verl.trainer.ppo.reward import load_reward_manager

    sig = inspect.signature(AbstractRewardManager.__call__)
    assert list(sig.parameters) == ["self", "data", "return_dict"]
    assert sig.parameters["return_dict"].default is False
    # load_reward_manager(config, tokenizer, **reward_kwargs) → 自定义 kwarg 透传
    lsig = inspect.signature(load_reward_manager)
    assert any(p.kind == inspect.Parameter.VAR_KEYWORD for p in lsig.parameters.values()), \
        "load_reward_manager 应有 **reward_kwargs 接住 normalize_by_length"


# ----------------------------------------------------------------------------- N
def test_reward_fn_path_removed():
    """N:fork 的 compute_reward / compute_reward_async 已删;改用 extract_reward。"""
    from verl.trainer.ppo import ray_trainer as RT
    from verl.trainer.ppo import reward as RW
    assert not hasattr(RT, "compute_reward")
    assert not hasattr(RT, "compute_reward_async")
    assert hasattr(RW, "extract_reward")


# ----------------------------------------------------------------------------- C
def test_base_ppo_reward_model_gone():
    """C(决策1):BasePPORewardModel 基类已随 reward_model worker 移走/删除 → ScalarRM 去继承。"""
    import importlib
    try:
        importlib.import_module("verl.workers.reward_model")
        gone = False
    except ModuleNotFoundError:
        gone = True
    assert gone, "verl.workers.reward_model 仍在?决策1(去 BasePPORewardModel)需复核"
    importlib.import_module("verl.experimental.reward_loop")   # 新位置存在


# ----------------------------------------------------------------------------- B
def test_native_sft_available():
    """B(决策4):verl 0.9 原生 SFTTrainer + MultiTurnSFTDataset 都在 → SFT 可切原生。"""
    import importlib
    sft = importlib.import_module("verl.trainer.sft_trainer")
    assert hasattr(sft, "SFTTrainer")
    mt = importlib.import_module("verl.utils.dataset.multiturn_sft_dataset")
    assert hasattr(mt, "MultiTurnSFTDataset")


# ----------------------------------------------------------------------------- F
def test_rollout_config_keys_present():
    """F:fork 用的 rollout config keys 在 verl 0.9 RolloutConfig 都在 → 配置迁移轻。"""
    from verl.workers.config.rollout import RolloutConfig
    rf = {f.name for f in fields(RolloutConfig)}
    for k in ("gpu_memory_utilization", "enable_chunked_prefill", "free_cache_engine",
              "tensor_model_parallel_size", "log_prob_micro_batch_size_per_gpu",
              "n", "prompt_length", "response_length", "multi_turn", "val_kwargs"):
        assert k in rf, f"rollout config 缺 {k}"


# ----------------------------------------------------------------------------- H
def test_model_merger_helpers_status():
    """H(修订):两个 helper 是 Megatron-only;get_hf_config_and_tokenizer_checkpoint_path 已删。

    fork 从 verl.utils.megatron_utils import 它们(非 model_merger)。AlphaApollo 不用 Megatron,
    且 fork model_merger 整体删除改用 verl.model_merger 包 → H 整体消解。
    源码级检查(megatron_utils import 需 megatron 包,本机无,故读源文本)。
    """
    verl = REPO / "third_party/verl/verl"
    mu = (verl / "utils/megatron_utils.py").read_text()
    assert "def get_model_checkpoint_path" in mu                        # 还在(但 Megatron-only)
    assert "def get_hf_config_and_tokenizer_checkpoint_path" not in mu  # 已删
    # 替代:verl 0.9 独立 FSDPModelMerger
    fsdp_mm = (verl / "model_merger/fsdp_model_merger.py").read_text()
    assert "class FSDPModelMerger" in fsdp_mm
    # 确认 fork 确实从 megatron_utils 取(不是 model_merger)→ 印证 Megatron-only
    fork_mm = (REPO / "alphaapollo/utils/model_merger.py").read_text()
    assert "from verl.utils.megatron_utils import get_model_checkpoint_path" in fork_mm


if __name__ == "__main__":
    import pytest as _pt
    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
