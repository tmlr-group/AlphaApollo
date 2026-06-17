"""灰色区 Q gate:输入数据流（dataset → _get_gen_batch → multi_turn_loop）。

验证计划 Q 的三条 + 揪出一条计划漏掉的:
  1. ✅ verl 0.9 `_get_gen_batch` 把全部 non_tensor（含 env_kwargs/ground_truth）带进 gen_batch（**运行时实测**）。
  2. ✅ verl 0.9 `RLHFDataset.__getitem__` 保留 parquet 自定义列（只 pop image/video/audio）。
  3. ✅ verl 0.9 产 `raw_prompt`（messages list），匹配 AlphaApollo rollout_loop 读的键。
  4. 🟡 **计划漏点**:verl 0.9 `__getitem__` **不再 tokenize**（移到 AgentLoop），**不产 input_ids/raw_prompt_ids**，
        只产 raw_prompt。fork dataset 是 tokenize 的 → 数据契约变了。
        好消息:AlphaApollo rollout_loop 本来就自己从 raw_prompt apply_chat_template（自给自足）。

`_get_gen_batch` 是纯 DataProto 操作（不碰 self），故可 unbound 调用，无需 GPU/Ray。

运行:  python tests/poc-scaffold/test_input_dataflow.py
或:    pytest tests/poc-scaffold/test_input_dataflow.py -q
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]

from verl import DataProto                                              # noqa: E402
from verl.utils.dataset.rl_dataset import collate_fn                    # noqa: E402
from verl.trainer.ppo.ray_trainer import RayPPOTrainer                  # noqa: E402

VERL = REPO / "third_party/verl/verl"


def _git_show(ref: str) -> str:
    """Read a file from git history by refspec (e.g., 'main:path/to/file')."""
    return subprocess.run(
        ["git", "show", ref],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


# ----------------------------------------------------------------------------- Q1（运行时）
def test_get_gen_batch_carries_env_kwargs():
    """`_get_gen_batch` 把 env_kwargs/ground_truth 等自定义 non_tensor 带进 gen_batch。

    模拟 dataset collate 后的 batch:raw_prompt(messages) + 自定义列 + dummy_tensor。
    `_get_gen_batch(self, batch)` 只用 batch → unbound 调用（self=None）。
    """
    rows = [{
        "dummy_tensor": torch.tensor([0], dtype=torch.uint8),
        "raw_prompt": [{"role": "user", "content": f"q{i}"}],   # messages list
        "env_kwargs": {"env_name": "informal_math", "seed": i},  # AlphaApollo 自定义
        "ground_truth": f"ans{i}",
        "data_source": "informal_math",
        "extra_info": {"index": i},
        "uid": f"u{i}",
    } for i in range(3)]
    batch = DataProto.from_single_dict(collate_fn(rows))

    gen_batch = RayPPOTrainer._get_gen_batch(None, batch)   # unbound,纯 batch 操作

    nt = gen_batch.non_tensor_batch
    assert "env_kwargs" in nt, "env_kwargs 没进 gen_batch → 到不了 multi_turn_loop"
    assert "raw_prompt" in nt, "raw_prompt(messages)没进 gen_batch"
    assert "data_source" in nt and "ground_truth" in nt
    # env_kwargs 内容完整(object 数组存活,非塌缩)
    assert nt["env_kwargs"][0]["env_name"] == "informal_math"
    assert nt["env_kwargs"].shape == (3,)


# ----------------------------------------------------------------------------- Q2/Q3/Q4（源码级）
def test_verl09_getitem_keeps_custom_cols_only_pops_media():
    """verl 0.9 __getitem__ 从整行 parquet 起步,只 pop image/video/audio → 自定义列保留。"""
    src = (VERL / "utils/dataset/rl_dataset.py").read_text()
    assert "row_dict: dict = self.dataframe[item]" in src        # 整行起步,保留所有列
    assert "row_dict.pop(self.image_key" in src
    assert 'row_dict["raw_prompt"] = self._build_messages' in src  # 产 raw_prompt messages


def test_verl09_getitem_no_longer_tokenizes():
    """🟡 计划漏点:verl 0.9 __getitem__ 不产 input_ids/raw_prompt_ids（tokenize 移到 AgentLoop）。"""
    src = (VERL / "utils/dataset/rl_dataset.py").read_text()
    # 在 __getitem__ 体内不给 row_dict 赋 input_ids / raw_prompt_ids
    getitem = src[src.index("def __getitem__"):]
    getitem = getitem[: getitem.index("\n    def ", 1)] if "\n    def " in getitem[10:] else getitem
    assert 'row_dict["input_ids"]' not in getitem
    assert 'row_dict["raw_prompt_ids"]' not in getitem
    assert "apply_chat_template has been moved to AgentLoop" in src   # 官方注释印证


def test_fork_dataset_DID_tokenize_contrast():
    """对照:fork dataset 当年是 tokenize 的（产 input_ids/raw_prompt_ids）→ 契约确实变了。

    fork file deleted from tree in Plan 02; recovered from git history on main.
    """
    src = _git_show("main:alphaapollo/core/generation/verl/utils/dataset/rl_dataset.py")
    assert 'row_dict["input_ids"]' in src
    assert "raw_prompt_ids" in src


def test_alphaapollo_rollout_self_tokenizes_from_raw_prompt():
    """好消息:AlphaApollo rollout_loop 自己从 raw_prompt(messages)tokenize → 不依赖 dataset tokenize。"""
    src = (REPO / "alphaapollo/core/generation/multi_turn_rollout/rollout_loop.py").read_text()
    assert "gen_batch.non_tensor_batch['raw_prompt']" in src      # 读 messages
    assert "apply_chat_template" in src                          # 自己套模板
    assert "raw_prompt_ids" in src                              # 自己 encode 出 token


if __name__ == "__main__":
    test_get_gen_batch_carries_env_kwargs()
    print("[PASS] _get_gen_batch 把 env_kwargs/ground_truth 带进 gen_batch（运行时实测）")
    test_verl09_getitem_keeps_custom_cols_only_pops_media()
    print("[PASS] verl 0.9 __getitem__ 保留自定义列 + 产 raw_prompt messages")
    test_verl09_getitem_no_longer_tokenizes()
    print("[PASS] 🟡 verl 0.9 __getitem__ 不再 tokenize（不产 input_ids/raw_prompt_ids）")
    test_fork_dataset_DID_tokenize_contrast()
    print("[PASS] 对照:fork dataset 当年 tokenize → 契约确实变了")
    test_alphaapollo_rollout_self_tokenizes_from_raw_prompt()
    print("[PASS] AlphaApollo rollout_loop 自己从 raw_prompt tokenize（自给自足）")
    print("\nQ 结论:env_kwargs 流通 ✅;但 dataset 不再 tokenize,rollout_loop 的 input_ids/raw_prompt_ids")
    print("       须自 raw_prompt 重建（代码已有），gen_batch 不应再 pop dataset 产的 input_ids。")
