"""数据契约 gate:「每step一行 + rm_scores 预铺」的 DataProto 能否原生穿过 fit() 的非训练段。

钉死精简方案的另一半地基(union 替换 + reward 预铺):
  1. step 行 batch 是合法的独立 DataProto(M 行,M≠prompt 数)→ `batch = gen_batch_output` 成立。
  2. 通过 verl 0.9 `to_tensordict()` 的全部 assert(tensordict≥0.10 / 无同名 key / non_tensor 是 ndarray)。
  3. 所有 non_tensor 形状 = (M,) —— 防 collate 2D 塌缩陷阱(计划「一·补」)。
  4. verl 原生 `extract_reward(batch)` 直接读到预铺的 rm_scores → reward 段无需 override。

无需 GPU。import verl 解析到已安装的 third_party/verl submodule。tensordict 0.11 / torch 2.10 本机已满足。

运行:  python tests/poc-scaffold/test_dataproto_format.py
或:    pytest tests/poc-scaffold/test_dataproto_format.py -q
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]

from verl import DataProto                                                    # noqa: E402
from verl.utils.dataset.rl_dataset import collate_fn                          # noqa: E402
from verl.trainer.ppo.reward import extract_reward                            # noqa: E402
from verl.trainer.ppo.ray_trainer import compute_response_mask               # noqa: E402

PROMPT_LEN, RESP_LEN = 6, 5
SEQ = PROMPT_LEN + RESP_LEN


# ----------------------------------------------------------------------------- 合成 step 行
def build_step_row_batch(n_prompt=4, k_traj=3, steps=(1, 2, 4), seed=0) -> tuple[DataProto, int]:
    """模拟 gather_rollout_data:每个 env step 攒成一行,padding 到定长后 collate。

    返回 (DataProto, M)。M = 所有轨迹步数之和(变长,故 M != n_prompt、!= n_prompt*k_traj)。
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for p in range(n_prompt):
        uid = f"prompt-{p}"
        for t in range(k_traj):
            tuid = f"{uid}-traj-{t}"
            for _s in range(steps[(p + t) % len(steps)]):
                input_ids = torch.randint(0, 1000, (SEQ,))
                attn = torch.ones(SEQ, dtype=torch.long)
                pos = torch.arange(SEQ)
                # rm_scores:EpisodeRewardManager 风格,标量奖励铺在 response 末 token
                rm = torch.zeros(RESP_LEN)
                rm[-1] = float(rng.normal())
                rows.append({
                    # ---- tensor 字段(逐行定长,collate 用 torch.stack)----
                    "input_ids": input_ids,                # prompt+response 全序列 (SEQ,)
                    "responses": input_ids[-RESP_LEN:].clone(),  # 仅 response 段 (RESP_LEN,);compute_response_mask 需要
                    "attention_mask": attn,
                    "position_ids": pos,
                    "rm_scores": rm,                       # ← 预铺奖励
                    # ---- non_tensor 字段(collate 走 np.fromiter → (M,))----
                    "uid": uid,                            # GRPO 分组键(= prompt)
                    "traj_uid": tuid,
                    "data_source": "informal_math",
                    "raw_prompt_ids": list(range(PROMPT_LEN)),  # 等长 list:专门触发 2D 塌缩陷阱
                })
    batch = DataProto.from_single_dict(collate_fn(rows))
    return batch, len(rows)


# ----------------------------------------------------------------------------- 测试
def test_step_rows_are_standalone_dataproto():
    """M 行 step batch 是合法独立 DataProto,且 M 既非 prompt 数也非 prompt*traj 数(变长证据)。"""
    batch, m = build_step_row_batch()
    assert len(batch.batch) == m
    assert m != 4 and m != 4 * 3, f"M={m} 不应等于 prompt(4) 或 prompt*traj(12),应为变长步数和"
    # union 替换契约:step 行自带 fit() 后续所需的一切,无需回接 prompt 级 batch
    for k in ("input_ids", "attention_mask", "position_ids", "rm_scores"):
        assert k in batch.batch, f"缺张量字段 {k}"
    assert "uid" in batch.non_tensor_batch


def test_to_tensordict_passes_all_asserts():
    """通过 verl 0.9 to_tensordict() 全部 assert(format gate 主体,不需 GPU)。"""
    batch, _ = build_step_row_batch()
    if "response_mask" not in batch.batch:
        batch.batch["response_mask"] = compute_response_mask(batch)  # fit() 在 union 后做的同一步
    td = batch.to_tensordict()        # assert 1/2/3:tensordict≥0.10 / 无同名 key / non_tensor=ndarray
    assert td.batch_size[0] == len(batch.batch)


def test_non_tensor_shapes_are_1d():
    """所有 non_tensor 形状 = (M,);raw_prompt_ids 等长 list 不被塌成 2D(np.fromiter 修复)。"""
    batch, m = build_step_row_batch()
    for k, v in batch.non_tensor_batch.items():
        assert v.shape == (m,), f"{k} 形状 {v.shape} != ({m},) —— 疑似 2D 塌缩,会破坏 to_tensordict"


def test_extract_reward_reads_prebaked_rm_scores():
    """verl 原生 extract_reward 直接拿预铺 rm_scores → fit() reward 段无需 override。"""
    batch, _ = build_step_row_batch()
    reward_tensor, extra = extract_reward(batch)          # 原生只读 batch.batch["rm_scores"]
    assert torch.equal(reward_tensor, batch.batch["rm_scores"])
    assert isinstance(extra, dict)
    # fit() 下一行就是 token_level_scores = reward_tensor —— 验证赋值链通畅
    batch.batch["token_level_scores"] = reward_tensor
    assert "token_level_scores" in batch.batch


if __name__ == "__main__":
    b, m = build_step_row_batch()
    print(f"构造 step 行 batch:M={m} 行(prompt=4, traj/prompt=3, 变长步数)")
    test_step_rows_are_standalone_dataproto()
    print("[PASS] step 行是合法独立 DataProto,自带 fit() 后续所需字段(union 替换成立)")
    test_to_tensordict_passes_all_asserts()
    print("[PASS] 通过 to_tensordict() 全部 assert(format gate)")
    test_non_tensor_shapes_are_1d()
    print("[PASS] non_tensor 全为 (M,),无 2D 塌缩")
    test_extract_reward_reads_prebaked_rm_scores()
    print("[PASS] extract_reward 读到预铺 rm_scores(reward 段无需 override)")
    print("\n数据契约已钉死:每step一行 + rm_scores 预铺,可原生穿过 fit() 非训练段。")
