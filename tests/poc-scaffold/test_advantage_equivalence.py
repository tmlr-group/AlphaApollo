"""数值对齐 gate:fork vs verl 0.9 的 GRPO advantage 是否等价。

钉死 DRIFT.md 的核心简化:精简 fit() 用 verl 原生 compute_advantage 取代 fork 自带版。

无需 GPU、无需安装 verl:用 ast 从两个 core_algos.py 源文件里抽出
`compute_grpo_outcome_advantage` 的函数体(跳过装饰器),在 {torch,np,defaultdict}
沙箱里 exec —— 跑的是两份**真实签入代码**,不是重写。

运行:  python tests/poc-scaffold/test_advantage_equivalence.py
或:    pytest tests/poc-scaffold/test_advantage_equivalence.py -q
"""

from __future__ import annotations

import ast
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
VERL = REPO / "third_party/verl/verl/trainer/ppo/core_algos.py"


def _git_show_path(path: str, refs: tuple[str, ...] = ("main", "origin/main")) -> str:
    """Read a file from git history, trying each ref in order.

    Falls back from a local `main` to `origin/main` so the test still resolves the
    fork baseline on a checkout that has no local `main` branch (e.g. CI's detached
    HEAD or a fresh fetch). Raises FileNotFoundError if no ref yields the path.
    """
    last_err = ""
    for ref in refs:
        result = subprocess.run(
            ["git", "show", f"{ref}:{path}"],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return result.stdout
        last_err = result.stderr.strip()
    raise FileNotFoundError(f"could not read '{path}' from any of {refs}: {last_err}")


# ----------------------------------------------------------------------------- 源码抽取
def _extract_func_from_text(src_text: str, name: str, label: str) -> str:
    """抽出顶层函数源码(从 `def` 行起,不含装饰器)。从源码字符串操作。"""
    src = src_text.splitlines(keepends=True)
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            # node.lineno = `def` 行(Py3.8+,装饰器不计入)→ 自动跳过 @register_adv_est
            return "".join(src[node.lineno - 1 : node.end_lineno])
    raise RuntimeError(f"{name} not found in {label}")


def _load_from_text(src_text: str, label: str, name: str):
    ns = {"torch": torch, "np": np, "defaultdict": defaultdict}
    exec(_extract_func_from_text(src_text, name, label), ns)  # noqa: S102 — 受控源码,沙箱命名空间
    return ns[name]


def _load_from_path(path: Path, name: str):
    ns = {"torch": torch, "np": np, "defaultdict": defaultdict}
    src_text = path.read_text()
    exec(_extract_func_from_text(src_text, name, str(path)), ns)  # noqa: S102
    return ns[name]


# fork core_algos is deleted from tree in Plan 02; recover from git history (main, or origin/main)
_FORK_PATH = "alphaapollo/core/generation/verl/trainer/ppo/core_algos.py"
try:
    FORK_SRC = _git_show_path(_FORK_PATH)
except FileNotFoundError as exc:  # neither main nor origin/main carries the fork baseline
    pytest.skip(f"fork baseline unavailable: {exc}", allow_module_level=True)

fork_grpo = _load_from_text(FORK_SRC, _FORK_PATH, "compute_grpo_outcome_advantage")
verl_grpo = _load_from_path(VERL, "compute_grpo_outcome_advantage")


# ----------------------------------------------------------------------------- 合成 step 行
def make_step_rows(n_prompt=4, k_traj=3, steps=(1, 2, 4), resp_len=5, seed=0):
    """构造「每 step 一行」的 GRPO 输入。

    n_prompt 个 prompt,每个 k_traj 条轨迹,每条轨迹步数从 steps 里轮取(变长)。
    返回 (token_level_rewards[bs,resp_len], response_mask[bs,resp_len],
          index=uid[bs], traj_index=traj_uid[bs])
    """
    rng = np.random.default_rng(seed)
    rewards_rows, index, traj_index, masks = [], [], [], []
    for p in range(n_prompt):
        uid = f"prompt-{p}"
        for t in range(k_traj):
            tuid = f"{uid}-traj-{t}"
            n_steps = steps[(p + t) % len(steps)]  # 变长步数
            for _s in range(n_steps):
                # 每个 step 一行:把该 step 的标量 reward 铺在最后一个有效 token 上
                row = np.zeros(resp_len, dtype=np.float32)
                valid = rng.integers(2, resp_len + 1)  # 该 step 有效 response 长度
                row[valid - 1] = rng.normal()          # 末 token reward(EpisodeRewardManager 风格)
                mask = np.zeros(resp_len, dtype=np.float32)
                mask[:valid] = 1.0
                rewards_rows.append(row)
                masks.append(mask)
                index.append(uid)
                traj_index.append(tuid)
    return (
        torch.tensor(np.stack(rewards_rows)),
        torch.tensor(np.stack(masks)),
        np.array(index, dtype=object),
        np.array(traj_index, dtype=object),
    )


# ----------------------------------------------------------------------------- 测试
def test_grpo_equivalent_default_config():
    """活跃配置(cross_steps=True)下,fork 与 verl 原生逐元素相等。

    这是精简方案的地基:成立 → 精简 fit() 可直接用 verl 原生 compute_advantage,
    algos.py 不必搬 GRPO advantage。
    """
    tlr, mask, index, traj_index = make_step_rows()
    for norm in (True, False):  # GRPO 与 Dr.GRPO 两种归一化都覆盖
        adv_fork, _ = fork_grpo(
            token_level_rewards=tlr.clone(), response_mask=mask, index=index,
            traj_index=traj_index, norm_adv_by_std_in_grpo=norm,
            compute_mean_std_cross_steps=True,   # ← AlphaApollo 默认
        )
        adv_verl, _ = verl_grpo(
            token_level_rewards=tlr.clone(), response_mask=mask, index=index,
            norm_adv_by_std_in_grpo=norm, config=None,   # verl 原生不收 traj_index
        )
        assert torch.allclose(adv_fork, adv_verl, atol=1e-6, rtol=0), (
            f"norm={norm} 下 fork≠verl,max|Δ|={ (adv_fork-adv_verl).abs().max():.3e }"
        )


def test_cross_steps_false_diverges_when_multistep():
    """边界证明:开 cross_steps=False(按轨迹去重)且轨迹>1步时,确实偏离原生。

    → 这正是 DRIFT.md 列的「等价失效」边界之一;若将来要这个模式,必须切回自带 algos。
    """
    tlr, mask, index, traj_index = make_step_rows(steps=(2, 3, 4))  # 全部多步
    adv_fork_dedup, _ = fork_grpo(
        token_level_rewards=tlr.clone(), response_mask=mask, index=index,
        traj_index=traj_index, norm_adv_by_std_in_grpo=True,
        compute_mean_std_cross_steps=False,
    )
    adv_verl, _ = verl_grpo(
        token_level_rewards=tlr.clone(), response_mask=mask, index=index,
        norm_adv_by_std_in_grpo=True, config=None,
    )
    assert not torch.allclose(adv_fork_dedup, adv_verl, atol=1e-6), (
        "cross_steps=False 竟与原生相等?去重逻辑可能没生效,需人工复核"
    )


def test_single_step_collapses_to_native():
    """当每条轨迹只有 1 步时,cross_steps True/False/原生 三者全等。

    说明「每 step 一行」退化成「每轨迹一行」时,与 verl 原生 GRPO 无缝重合。
    """
    tlr, mask, index, traj_index = make_step_rows(steps=(1,))  # 全部单步
    kw = dict(token_level_rewards=tlr.clone(), response_mask=mask, index=index)
    a_true, _ = fork_grpo(**kw, traj_index=traj_index, compute_mean_std_cross_steps=True)
    a_false, _ = fork_grpo(**dict(kw, token_level_rewards=tlr.clone()),
                           traj_index=traj_index, compute_mean_std_cross_steps=False)
    a_verl, _ = verl_grpo(**dict(kw, token_level_rewards=tlr.clone()), config=None)
    assert torch.allclose(a_true, a_verl, atol=1e-6)
    assert torch.allclose(a_false, a_verl, atol=1e-6)


if __name__ == "__main__":
    test_grpo_equivalent_default_config()
    print("[PASS] cross_steps=True(默认配置):fork ≡ verl 原生 GRPO advantage")
    test_cross_steps_false_diverges_when_multistep()
    print("[PASS] cross_steps=False + 多步:确实偏离原生(等价边界成立)")
    test_single_step_collapses_to_native()
    print("[PASS] 单步轨迹:三者全等(每step一行退化为每轨迹一行)")
    print("\n地基已钉死:活跃配置下精简 fit() 可直接用 verl 原生 compute_advantage。")
