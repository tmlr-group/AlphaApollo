"""迁移验证 gate:钉死 REWARD-01/02/03 的迁移假设,变成红色回归断言 (D-10)。

覆盖五个断言:(a) EpisodeRewardManager 注册到 REWARD_MANAGER_REGISTRY["episode"],
(b) normalize_by_length 经 reward_kwargs 透传,(c) rm_scores 短路返回预铺张量,
(d) ScalarRewardModel 无 BasePPORewardModel 继承,(e) scalar_rm_worker + evolving_main 导入链通畅。
无需 GPU。verl 子模块升级后若任一断言变红,说明对应接口契约被破坏,需复核迁移假设。

运行:  python tests/poc-scaffold/test_reward_migration.py
或:    pytest tests/poc-scaffold/test_reward_migration.py -q
"""

from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "third_party/verl"))
# Also insert REPO root so that top-level packages (tools/, alphaapollo/) resolve
# without requiring a `pip install -e .` in every test environment.
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


# ----------------------------------------------------------------------------- (a)
def test_episode_manager_registered():
    """(a) EpisodeRewardManager is in REWARD_MANAGER_REGISTRY under 'episode' after import."""
    import alphaapollo.core.reward_manager.episode  # noqa: F401 — side-effect: executes @register
    from verl.workers.reward_manager.registry import REWARD_MANAGER_REGISTRY
    from alphaapollo.core.reward_manager.episode import EpisodeRewardManager

    assert "episode" in REWARD_MANAGER_REGISTRY
    assert REWARD_MANAGER_REGISTRY["episode"] is EpisodeRewardManager


# ----------------------------------------------------------------------------- (b)
def test_normalize_by_length_accepted_via_kwargs():
    """(b) normalize_by_length 接受为构造参数;load_reward_manager 有 VAR_KEYWORD 证明 reward_kwargs 透传。"""
    from alphaapollo.core.reward_manager.episode import EpisodeRewardManager
    from verl.trainer.ppo.reward import load_reward_manager

    # Half 1: direct construction with normalize_by_length kwarg
    mgr = EpisodeRewardManager(None, 0, normalize_by_length=True)
    assert mgr.normalize_by_length is True

    mgr_false = EpisodeRewardManager(None, 0, normalize_by_length=False)
    assert mgr_false.normalize_by_length is False

    # Half 2: config-driven path — load_reward_manager has VAR_KEYWORD so normalize_by_length
    # flows through reward_kwargs (mirrors test_reward_manager_registry_contract in test_api_surface.py)
    lsig = inspect.signature(load_reward_manager)
    assert any(p.kind == inspect.Parameter.VAR_KEYWORD for p in lsig.parameters.values()), (
        "load_reward_manager 应有 **reward_kwargs 接住 normalize_by_length — reward_kwargs 透传契约破坏"
    )


# ----------------------------------------------------------------------------- (c)
def test_rm_scores_shortcircuit():
    """(c) rm_scores 短路:EpisodeRewardManager 返回预铺张量本身,torch.equal 确认。"""
    from tensordict import TensorDict

    from alphaapollo.core.reward_manager.episode import EpisodeRewardManager
    from verl import DataProto

    # Build a minimal DataProto carrying an rm_scores tensor — mirrors test_dataproto_format.py pattern
    rm_scores = torch.tensor([[1.0, 2.0]])
    td = TensorDict({"rm_scores": rm_scores}, batch_size=[1])
    data = DataProto(batch=td)

    mgr = EpisodeRewardManager(None, 0)

    # Default form: returns tensor directly
    result = mgr(data)
    assert torch.equal(result, data.batch["rm_scores"]), (
        f"rm_scores 短路返回的张量与预铺不一致: {result} vs {data.batch['rm_scores']}"
    )

    # return_dict=True form: returns {"reward_tensor": <same tensor>}
    result_dict = mgr(data, return_dict=True)
    assert isinstance(result_dict, dict), "return_dict=True 应返回 dict"
    assert "reward_tensor" in result_dict, "dict 缺少 'reward_tensor' 键"
    assert torch.equal(result_dict["reward_tensor"], data.batch["rm_scores"]), (
        "return_dict=True 的 reward_tensor 与预铺 rm_scores 不一致"
    )


# ----------------------------------------------------------------------------- (d)
def test_scalar_rm_no_base_ppo_inheritance():
    """(d) ScalarRewardModel 导入干净,无 BasePPORewardModel 继承 (MRO + 源码双重检验)。"""
    import alphaapollo.reward_model.scalar_rm as m

    # Source-text assertion (always reliable — robust to @ray.remote wrapping)
    src = Path(m.__file__).read_text()
    assert "BasePPORewardModel" not in src, (
        "scalar_rm.py 源码包含 'BasePPORewardModel' — D-07 去继承未完全执行"
    )

    # DataProto import preserved (functional correctness)
    assert "from verl import DataProto" in src, (
        "scalar_rm.py 缺少 'from verl import DataProto' — 功能导入被意外删除"
    )

    # MRO check (guarded by inspect.isclass — @ray.remote wraps the class as an ActorClass,
    # which is not a plain Python class; if Ray has not wrapped it, the MRO check is authoritative)
    cls = m.ScalarRewardModel
    if inspect.isclass(cls):
        assert not any(c.__name__ == "BasePPORewardModel" for c in inspect.getmro(cls)), (
            "ScalarRewardModel MRO 含 BasePPORewardModel — D-07 去继承未完全执行"
        )
    # If @ray.remote wrapped it (ActorClass), the source-text check above already covers the assertion.


# ----------------------------------------------------------------------------- (e)
def test_import_chain_resolves():
    """(e) scalar_rm_worker 和 evolving_main 导入链通畅,无 ImportError。"""
    # Part 1: tools.scalar_rm_worker re-export shim resolves (D-08)
    from alphaapollo.tools.scalar_rm_worker import ScalarRMWorker, build_rm_input, DEFAULT_RM_MODEL  # noqa: F401

    assert ScalarRMWorker is not None, "ScalarRMWorker 导入为 None"
    assert callable(build_rm_input), "build_rm_input 不是 callable"
    assert isinstance(DEFAULT_RM_MODEL, str) and DEFAULT_RM_MODEL, "DEFAULT_RM_MODEL 应为非空字符串"

    # Part 2: evolving_main.py — real import is NOT GPU-free in this environment
    # (transitively requires openai package which is not installed), so we use the
    # static fallback: ast.parse succeeds and the repointed import string is present,
    # while the old broken fork path is absent. This is the documented fallback from D-10.
    evolving_main_path = (
        REPO / "alphaapollo/core/generation/evolving/evolving_main.py"
    )
    src = evolving_main_path.read_text()

    # Static parse — proves the file is syntactically valid Python (no import-time crash in AST)
    ast.parse(src)  # raises SyntaxError if file is broken

    # New import path present (D-09 repointing done)
    assert "from alphaapollo.reward_model.scalar_rm import ScalarRewardModel" in src, (
        "evolving_main.py 缺少新路径 'from alphaapollo.reward_model.scalar_rm import ScalarRewardModel' — "
        "D-09 导入重指未完成"
    )

    # Old broken fork path absent
    old_path = "from alphaapollo.core.generation.verl.workers.reward_model import ScalarRewardModel"
    assert old_path not in src, (
        f"evolving_main.py 仍含旧的断裂导入路径 '{old_path}' — D-09 未替换"
    )


if __name__ == "__main__":
    import pytest as _pt

    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
