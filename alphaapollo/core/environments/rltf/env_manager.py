# Copyright 2026 TMLR Group
# Apache License 2.0
"""RLTFEnvironmentManager: orchestrates the two-stage RLTF rollout.

Stage-1 observations use the standard stage-1 prompt (same as existing math/
medical envs). Stage-2 observations are built by wrapping the judge's critique
inside the RLTF stage-2 prompt so the model sees:
  [question] + [y1] + [expert critique] → generate y2

The env_manager intercepts the raw critique coming from the env's step()
observations and builds a full stage-2 prompt string. The TrajectoryCollector
then tokenises this as the next `obs['text']` going into preprocess_batch().
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from omegaconf import OmegaConf

from alphaapollo.core.environments.base import EnvironmentManagerBase, to_numpy

LOG = logging.getLogger(__name__)


class RLTFEnvironmentManager(EnvironmentManagerBase):
    """Environment manager for RLTF two-stage training.

    Handles:
    - Stage-1 prompt building (delegates to existing prompt helpers)
    - Stage-2 prompt building (wraps critique into refinement prompt)
    - Within-stage tool call continuations (builds history-aware prompts)
    - Tracking per-env turn state (turn_idx, y1_text, critique)
    """

    def __init__(self, envs, projection_f, config) -> None:
        super().__init__(envs, projection_f, config)
        self._domain: str = OmegaConf.select(config, "env.rltf.domain", default="math")
        self._enable_tools: bool = bool(
            OmegaConf.select(config, "env.rltf.max_tool_steps_per_stage", default=0) > 0
        )
        self._fmt_list: List[str] = []       # per-env format ("mcq" / "open_ended")
        self._tasks: List[str] = []          # per-env question text
        self._y1_texts: Dict[int, str] = {}  # env_idx -> y1 raw text
        self._critiques: Dict[int, str] = {} # env_idx -> critique text
        self._turn_idx: List[int] = []       # per-env turn (0=y1, 1=y2)
        # Per-env within-stage tool conversation histories
        self._y1_history: List[List[Dict]] = []  # env_idx -> [{action, tool_response}]
        self._y2_history: List[List[Dict]] = []  # env_idx -> [{action, tool_response}]

    # -----------------------------------------------------------------------
    # reset
    # -----------------------------------------------------------------------

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        n = len(obs) if isinstance(obs, list) else len(kwargs)
        self._tasks = [kw.get("question", "") for kw in kwargs]
        self._fmt_list = [kw.get("format", "open_ended") for kw in kwargs]
        self._y1_texts = {}
        self._critiques = {}
        self._turn_idx = [0] * n
        self._y1_history = [[] for _ in range(n)]
        self._y2_history = [[] for _ in range(n)]

        observations = {
            "text": self._build_stage1_obs(n),
            "image": None,
            "anchor": obs if isinstance(obs, list) else [None] * n,
        }
        return observations, infos

    # -----------------------------------------------------------------------
    # step
    # -----------------------------------------------------------------------

    def step(self, text_actions: List[str]):
        # rltf_projection is identity, so actions == text_actions
        actions, valids = self.projection_f(text_actions)
        next_obs_raw, rewards, dones, infos = self.envs.step(actions, text_actions)

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        # Build stage-2 prompt obs for envs moving from turn 0 → turn 1
        text_obs = self._build_next_obs(
            text_actions=text_actions,
            next_obs_raw=next_obs_raw,
            dones=dones,
            infos=infos,
        )

        next_observations = {
            "text": text_obs,
            "image": None,
            "anchor": next_obs_raw if isinstance(next_obs_raw, list) else [None] * len(text_actions),
        }

        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])
            # Ensure turn_idx is always present (fallback for envs that don't set it)
            if "turn_idx" not in info:
                info["turn_idx"] = self._turn_idx[i] if i < len(self._turn_idx) else 0

        return next_observations, rewards, dones, infos

    # -----------------------------------------------------------------------
    # success_evaluator (required by EnvironmentManagerBase interface)
    # -----------------------------------------------------------------------

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item["active_masks"]:
                info = total_infos[batch_idx][i]
                meta = info if isinstance(info, dict) else {}
                # y2_correct is set in env step metadata; fall back to episode_rewards>0
                if "y2_correct" in meta:
                    won = float(meta["y2_correct"])
                elif "y1_correct" in meta:
                    won = float(meta["y1_correct"])
                else:
                    won = float(batch_item.get("episode_rewards", 0.0) > 0)
                success["success_rate"].append(won)
                ds = meta.get("data_source", "unknown")
                success[f"{ds}_success_rate"].append(won)
                return

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _build_stage1_obs(self, n: int) -> List[str]:
        """Build stage-1 (initial attempt) prompts."""
        result = []
        for i in range(n):
            result.append(self._stage1_prompt(i))
        return result

    def _stage1_prompt(self, idx: int) -> str:
        domain = self._domain
        fmt = self._fmt_list[idx] if idx < len(self._fmt_list) else "open_ended"
        question = self._tasks[idx] if idx < len(self._tasks) else ""

        if domain == "math":
            from alphaapollo.core.environments.prompts.informal_math_training import (
                get_policy_training_prompt,
            )
            enable_python = bool(
                OmegaConf.select(self.config, "env.rltf.enable_python_code", default=False)
            )
            tmpl = get_policy_training_prompt(
                use_history=False,
                max_steps=2,
                tool_config={"enable_python_code": enable_python, "enable_local_rag": False},
            )
            return tmpl.format(question=question)
        elif domain == "medical":
            from alphaapollo.core.environments.prompts.medical_training import (
                get_medical_training_prompt,
            )
            if self._enable_tools:
                # Tool-aware: show tool descriptions, use max_tool_steps as step budget
                max_tool_steps = int(
                    OmegaConf.select(self.config, "env.rltf.max_tool_steps_per_stage", default=3)
                )
                tmpl = get_medical_training_prompt(fmt=fmt, use_history=False, max_steps=max_tool_steps)
            else:
                # No-tool: preserve original behavior (MCQ/OE format, env.max_steps turns)
                max_steps = int(OmegaConf.select(self.config, "env.max_steps", default=2))
                tmpl = get_medical_training_prompt(fmt=fmt, use_history=False, max_steps=max_steps)
            return tmpl.format(question=question)
        else:
            raise ValueError(f"Unknown domain {domain!r}")

    def _stage1_continuation_prompt(self, idx: int) -> str:
        """Build within-y1 continuation prompt after a tool call."""
        from alphaapollo.core.environments.prompts.rltf import (
            get_rltf_stage1_continuation_prompt,
            format_tool_history,
        )
        fmt = self._fmt_list[idx] if idx < len(self._fmt_list) else "open_ended"
        question = self._tasks[idx] if idx < len(self._tasks) else ""
        history = self._y1_history[idx]
        tmpl = get_rltf_stage1_continuation_prompt(fmt=fmt)
        return tmpl.format(
            question=question,
            step_count=len(history),
            history=format_tool_history(history),
        )

    def _stage2_continuation_prompt(self, idx: int) -> str:
        """Build within-y2 continuation prompt after a tool call."""
        from alphaapollo.core.environments.prompts.rltf import (
            get_rltf_stage2_continuation_prompt,
            format_tool_history,
        )
        fmt = self._fmt_list[idx] if idx < len(self._fmt_list) else "open_ended"
        question = self._tasks[idx] if idx < len(self._tasks) else ""
        y1 = self._y1_texts.get(idx, "")
        critique = self._critiques.get(idx, "")
        history = self._y2_history[idx]
        tmpl = get_rltf_stage2_continuation_prompt(fmt=fmt)
        return tmpl.format(
            question=question,
            y1=y1,
            critique=critique,
            step_count=len(history),
            history=format_tool_history(history),
        )

    def _build_next_obs(
        self,
        text_actions: List[str],
        next_obs_raw,
        dones: np.ndarray,
        infos: List[Dict],
    ) -> List[str]:
        """Build per-env observation strings for the next step."""
        n = len(text_actions)
        result = [""] * n

        for i in range(n):
            if dones[i]:
                result[i] = ""
                continue

            meta = infos[i] if isinstance(infos[i], dict) else {}
            turn = meta.get("turn_idx", self._turn_idx[i])
            tool_calling = bool(meta.get("tool_calling", False))

            # Extract raw content from next_obs_raw[i]
            raw_content = ""
            if isinstance(next_obs_raw, list) and i < len(next_obs_raw):
                raw = next_obs_raw[i]
                if isinstance(raw, str):
                    raw_content = raw
                elif isinstance(raw, dict):
                    raw_content = raw.get("content", "")

            if turn == 0 and tool_calling:
                # Tool call within y1 — build continuation prompt with history
                self._y1_history[i].append({
                    "action": text_actions[i],
                    "tool_response": raw_content,
                })
                result[i] = self._stage1_continuation_prompt(i)

            elif turn == 0 and not tool_calling:
                # Finished y1 (no tool call or exhausted) → advance to y2
                critique_text = raw_content
                self._y1_texts[i] = text_actions[i]
                self._critiques[i] = critique_text
                self._turn_idx[i] = 1
                result[i] = self._stage2_prompt(i, text_actions[i], critique_text)

            elif turn == 1 and tool_calling:
                # Tool call within y2 — build continuation prompt with history
                self._y2_history[i].append({
                    "action": text_actions[i],
                    "tool_response": raw_content,
                })
                result[i] = self._stage2_continuation_prompt(i)

            else:
                result[i] = ""

        return result

    def _stage2_prompt(self, idx: int, y1: str, critique: str) -> str:
        from alphaapollo.core.environments.prompts.rltf import get_rltf_stage2_prompt
        domain = self._domain
        fmt = self._fmt_list[idx] if idx < len(self._fmt_list) else "open_ended"
        question = self._tasks[idx] if idx < len(self._tasks) else ""
        enable_python = bool(
            OmegaConf.select(self.config, "env.rltf.enable_python_code", default=False)
        )
        tmpl = get_rltf_stage2_prompt(
            domain=domain,
            fmt=fmt,
            enable_python=enable_python,
            enable_tools=self._enable_tools,
        )
        return tmpl.format(question=question, y1=y1, critique=critique)
