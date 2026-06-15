# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import os
import re
from collections import defaultdict
from functools import partial
from typing import Any, Dict, List, Optional, Tuple, Union

import fire
import numpy as np
import torch
from omegaconf import OmegaConf

from alphaapollo.core.environments.base import EnvironmentManagerBase, to_numpy
from alphaapollo.core.environments.prompts import *
from alphaapollo.core.environments.memory import EvolvingMemory, NDimensionalMemory, SearchMemory, SimpleMemory

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared helper functions for compact memory representations
# ---------------------------------------------------------------------------

def _extract_tag_block(text: str, tag: str) -> str:
    if not text:
        return ""
    start = text.find(f"<{tag}>")
    end = text.find(f"</{tag}>")
    if start == -1 or end == -1 or end < start:
        return ""
    return text[start + len(tag) + 2:end].strip()


def _truncate_text(text: Any, limit: int = 700) -> str:
    text = "" if text is None else str(text)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}...<{len(text) - limit} chars omitted>"


def _parse_tool_response_json(text: str) -> Optional[Dict[str, Any]]:
    payload = _extract_tag_block(text or "", "tool_response")
    if not payload:
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def _summarize_python_result_payload(payload: Any) -> str:
    if not isinstance(payload, dict):
        return "Python tool response could not be parsed as JSON."
    status = payload.get("status", "unknown")
    result_text = payload.get("result") or ""
    stderr_text = payload.get("stderr") or ""
    lines = [
        "Python search summary:",
        f"- status: {status}",
        f"- stdout_chars: {len(result_text)}",
    ]
    if stderr_text:
        lines.append(f"- stderr: {_truncate_text(stderr_text, 500)}")
    if status != "success":
        if result_text:
            lines.append(f"- failure_output: {_truncate_text(result_text, 500)}")
        return "\n".join(lines)
    try:
        parsed = json.loads(result_text)
    except json.JSONDecodeError:
        parsed = None
    candidates = []
    if isinstance(parsed, dict) and isinstance(parsed.get("candidates"), list):
        candidates = parsed["candidates"]
    elif isinstance(parsed, dict) and isinstance(parsed.get("circles"), list):
        candidates = [parsed]
    elif isinstance(parsed, list):
        candidates = parsed
    lines.append(f"- printed_candidates: {len(candidates)}")
    names = []
    for idx, item in enumerate(candidates[:8]):
        if isinstance(item, dict):
            names.append(str(item.get("name") or item.get("family") or item.get("id") or f"candidate_{idx}"))
        else:
            names.append(f"candidate_{idx}")
    if names:
        lines.append(f"- candidate_names: {', '.join(names)}")
    lines.append("The full Python stdout is saved in the run output; use checker feedback and avoid repeating weak baselines.")
    return "\n".join(lines)


def _compact_perturbation_action_for_memory(action: str) -> str:
    action = action or ""
    plan = _extract_tag_block(action, "perturbation_plan")
    if plan:
        return f"<perturbation_plan_summary>{_truncate_text(plan, 700)}</perturbation_plan_summary>"
    python_code = _extract_tag_block(action, "python_code")
    if python_code:
        return (
            "<python_code_summary>"
            f"Python code executed. code_chars={len(python_code)}. "
            "Full code is saved in run logs; use tool summaries/checker feedback for the next step."
            "</python_code_summary>"
        )
    answer = _extract_tag_block(action, "answer")
    if answer:
        return f"<answer_summary>Submitted prediction artifact. answer_chars={len(answer)}.</answer_summary>"
    for tag in [
        "perturbation_prediction_check",
        "perturbation_data_summary",
        "perturbation_baseline",
        "perturbation_validate",
        "perturbation_model",
        "perturbation_plan",
    ]:
        block = _extract_tag_block(action, tag)
        if block:
            return f"<{tag}_summary>Called {tag}. input_chars={len(block)}.</{tag}_summary>"
    return _truncate_text(action, 500)


def _compact_perturbation_observation_for_memory(obs: str) -> str:
    payload = _parse_tool_response_json(obs or "")
    if not isinstance(payload, dict):
        return _truncate_text(obs, 900)
    compact: Dict[str, Any] = {
        "status": payload.get("status"),
        "tool_name": payload.get("tool_name"),
    }
    for key in ["prediction_file", "method_name", "split_by", "n_holdout_rows", "n_features"]:
        if key in payload:
            compact[key] = payload.get(key)
    metrics = payload.get("metrics")
    checker_result = payload.get("checker_result")
    if isinstance(checker_result, dict):
        compact["valid"] = checker_result.get("valid")
        compact["score"] = checker_result.get("score")
        compact["metrics"] = checker_result.get("metrics", {})
        compact["violations"] = (checker_result.get("violations") or [])[:5]
    elif isinstance(metrics, dict):
        compact["metrics"] = metrics
    if "train_shape" in payload:
        compact["train_shape"] = payload.get("train_shape")
        compact["test_request_shape"] = payload.get("test_request_shape")
        compact["id_map_head"] = (payload.get("id_map_head") or [])[:3]
    if "result" in payload or "stderr" in payload:
        compact["python_status"] = payload.get("status")
        compact["stdout_chars"] = len(payload.get("result") or "")
        if payload.get("stderr"):
            compact["stderr"] = _truncate_text(payload.get("stderr"), 500)
    if payload.get("error"):
        compact["error"] = _truncate_text(payload.get("error"), 500)
    return "<tool_response>" + json.dumps(compact, ensure_ascii=False) + "</tool_response>"


def parse_gamefile(infos):
    gamefile = []
    for info in infos:
        if 'extra.gamefile' in info:
            gamefile.append(info['extra.gamefile'])
        else:
            gamefile.append(None)
    return gamefile

def set_gamefile(infos, gamefile):
    for i in range(len(infos)):
        if 'extra.gamefile' in infos[i]:
            infos[i]['extra.gamefile'] = gamefile[i]
        else:
            infos[i]['extra.gamefile'] = None
    return infos


class InformalMathEvolvingEnvironmentManager(EnvironmentManagerBase):
    """
    EnvironmentManager for InformalMathEnv.
    """
    def __init__(self, envs, projection_f, config):
        if config.env.informal_math_evolving.memory_type == "score":
            self.memory = EvolvingMemory(sort_key="score", descending=True)
        elif config.env.informal_math_evolving.memory_type == "ndimensional":
            self.memory = NDimensionalMemory(
                dimensions=["complexity", "performance"],
                performance_key="score", complexity_key="action"
            )
        elif config.env.informal_math_evolving.memory_type == "simple":
            self.memory = SimpleMemory()
        else:
            raise ValueError(f"Invalid memory type: {config.env.informal_math_evolving.memory_type}")
        super().__init__(envs, projection_f, config)

    @staticmethod
    def _sanitize_action_for_memory(action: str, reason: str | None) -> str:
        """Ensure we never persist empty actions or raw <report> blocks into memory."""
        if reason == "empty_action":
            return "[EMPTY_ACTION]"
        if reason == "report":
            return "[REPORT_REDACTED]"
        return action if action else "[UNSPECIFIED_ACTION]"

    def reset(self, kwargs, verifier: bool = False, use_previous_solutions: bool = False) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        # self.tasks = obs
        self.tasks = [k.get("question", "") for k in kwargs]

        self.memory.reset(batch_size=len(obs))

        observations = {
            "text": self.build_text_obs(
                obs, 
                init=True, 
                verifier=verifier, 
                use_previous_solutions=use_previous_solutions,
                previous_solutions=kwargs[0].get("previous_solutions", "")
            ),
            "image": None,
            "anchor": obs.copy()
        }
        
        return observations, infos

    def step(
        self, 
        text_actions: List[str], 
        store_full_action: bool = False,
        verifier: bool = False, 
        use_previous_solutions: bool = False,
        previous_solutions: str = "",
        env_dones: List[bool] | None = None,
    ):
        actions, valids = self.projection_f(text_actions)

        # Track illegal actions so we can force termination and keep memory clean.
        force_done = [False] * len(actions)
        done_reasons: List[str | None] = [None] * len(actions)
        sanitized_proj_actions: List[str] = []
        sanitized_full_actions: List[str] = []

        for idx, (projected, raw) in enumerate(zip(actions, text_actions)):
            projected_str = projected or ""
            has_report = ("<report>" in projected_str.lower() and "</report>" in projected_str.lower())
            is_empty = not projected_str.strip()

            if is_empty:
                force_done[idx] = True
                done_reasons[idx] = "empty_action"
                valids[idx] = 0  # mark as invalid step
            elif has_report:
                force_done[idx] = True
                done_reasons[idx] = "report"

            sanitized_proj_actions.append(
                self._sanitize_action_for_memory(projected_str, done_reasons[idx])
            )
            sanitized_full_actions.append(
                self._sanitize_action_for_memory(raw or "", done_reasons[idx])
            )

        next_obs, rewards, dones, infos = self.envs.step(actions, text_actions)

        # If caller says an env is already done, keep it done and avoid changing its obs/reward.
        if env_dones is not None:
            for i, already_done in enumerate(env_dones):
                if already_done:
                    dones[i] = True
                    rewards[i] = 0
                    infos[i]["already_done"] = True
                    # Keep previous observation for that env (no new text)
                    if i < len(next_obs):
                        next_obs[i] = ""  # placeholder; upstream should ignore for done envs

        # Force termination for empty actions or report responses from verifier.
        for i in range(len(dones)):
            if force_done[i]:
                dones[i] = True
                infos[i]["forced_done"] = True
                infos[i]["done_reason"] = done_reasons[i]

        if self.config.env.informal_math_evolving.memory_type == "score" or self.config.env.informal_math_evolving.memory_type == "ndimensional":
            self.memory.store({
                "text_obs": next_obs,
                "action": sanitized_full_actions if store_full_action else sanitized_proj_actions,
                "meta_info": {
                    "score": rewards
                },
            })
        else:
            self.memory.store({
                "text_obs": next_obs,
                "action": sanitized_full_actions if store_full_action else sanitized_proj_actions,
            })

        next_observations = {
            "text": self.build_text_obs(next_obs, verifier=verifier, use_previous_solutions=use_previous_solutions, previous_solutions=previous_solutions),
            "image": None,
            "anchor": next_obs.copy()
        }
        
        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def build_text_obs(
        self,
        text_obs: List[str],
        init: bool = False,
        verifier: bool = False,
        use_previous_solutions: bool = False,
        previous_solutions: str = ""
    ) -> List[str]:
        postprocess_text_obs: List[str] = []
        history_length = 0
        if hasattr(self.config, 'env') and hasattr(self.config.env, 'history_length'):
            history_length = self.config.env.history_length

        memory_ctx = None
        if not init and history_length > 0:
            memory_ctx, _ = self.memory.fetch(
                history_length,
                obs_key="text_obs",
                action_key="action"
            )
        elif not init:
            memory_ctx = ["" for _ in range(len(text_obs))]
        
        # Set python code and local_rag flags
        enable_python_code = bool(OmegaConf.select(self.config, "env.informal_math_evolving.enable_python_code") or False)
        enable_local_rag = bool(OmegaConf.select(self.config, "env.informal_math_evolving.enable_local_rag") or False)

        for i in range(len(text_obs)):
            if init:
                if verifier:
                    # prompt for verifier agent
                    template = get_verifier_prompt(enable_python_code, use_history=False)
                    obs_i = template.format(
                        question=self.tasks[i],
                        policy_solution=text_obs[i],
                    )
                    # Store policy solution for subsequent steps
                    if not hasattr(self, 'policy_solutions'):
                        self.policy_solutions = {}
                    self.policy_solutions[i] = text_obs[i]
                else:
                    # prompt for policy agent
                    template = get_policy_prompt(enable_python_code, use_history=False, use_previous_solutions=use_previous_solutions, enable_local_rag=enable_local_rag)
                    # DEBUG: Check if template contains local_rag
                    has_local_rag_in_prompt = "<local_rag>" in template
                    obs_i = template.format(question=self.tasks[i], previous_solutions=previous_solutions)
            else:
                memory_entry = "" if not memory_ctx else memory_ctx[i]
                if verifier:
                    template = get_verifier_prompt(enable_python_code, use_history=True)
                    # Use stored policy solution
                    policy_sol = self.policy_solutions.get(i, "") if hasattr(self, 'policy_solutions') else ""
                    obs_i = template.format(
                        question=self.tasks[i],
                        policy_solution=policy_sol,
                        memory_context=memory_entry,
                        step_count=len(self.memory[i]),
                    )
                else:
                    # default prompt
                    template = get_policy_prompt(enable_python_code, use_history=True, use_previous_solutions=use_previous_solutions, enable_local_rag=enable_local_rag)
                    # DEBUG: Check if template contains local_rag
                    has_local_rag_in_prompt = "<local_rag>" in template
                    obs_i = template.format(
                        question=self.tasks[i],
                        memory_context=memory_entry,
                        step_count=len(self.memory[i]),
                        previous_solutions=previous_solutions
                    )
                    
            postprocess_text_obs.append(obs_i)

        return postprocess_text_obs


    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        # Find the last entry with active masks
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                
                data_source = info.get("data_source")
                if data_source is None:
                    tool_infos = info.get("tool_infos")
                    if isinstance(tool_infos, dict):
                        data_source = tool_infos.get("data_source", "unknown")
                    else:
                        data_source = "unknown"
                success[f"{data_source}_success_rate"].append(won_value)
                return  # Exit after finding the first active mask


class InformalMathTrainingEnvironmentManager(EnvironmentManagerBase):
    """
    EnvironmentManager for InformalMathEnv.
    """
    def __init__(self, envs, projection_f, config):
        if config.env.informal_math.memory_type == "score":
            self.memory = EvolvingMemory(sort_key="score", descending=True)
        elif config.env.informal_math.memory_type == "ndimensional":
            self.memory = NDimensionalMemory(
                dimensions=["complexity", "performance"],
                performance_key="score", complexity_key="action"
            )
        elif config.env.informal_math.memory_type == "simple":
            self.memory = SimpleMemory()
        else:
            raise ValueError(f"Invalid memory type: {config.env.informal_math.memory_type}")
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = obs

        self.memory.reset(batch_size=len(obs))

        observations = {
            "text": self.build_text_obs(obs, init=True),
            "image": None,
            "anchor": obs.copy()
        }
        
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions, text_actions)
        if self.config.env.informal_math.memory_type == "score" or self.config.env.informal_math.memory_type == "ndimensional":
            self.memory.store({
                "text_obs": next_obs,
                "action": text_actions,
                "meta_info": {
                    "score": rewards
                },
            })
        else:
            self.memory.store({
                "text_obs": next_obs,
                "action": text_actions,
            })

        next_observations = {
            "text": self.build_text_obs(next_obs),
            "image": None,
            "anchor": next_obs.copy()
        }
        
        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def build_text_obs(
        self,
        text_obs: List[str],
        init: bool = False,
        verifier: bool = False
    ) -> List[str]:
        postprocess_text_obs: List[str] = []
        history_length = 0
        if hasattr(self.config, 'env') and hasattr(self.config.env, 'history_length'):
            history_length = self.config.env.history_length

        memory_ctx = None
        if not init and history_length > 0:
            memory_ctx, _ = self.memory.fetch(
                history_length,
                obs_key="text_obs",
                action_key="action"
            )
        elif not init:
            memory_ctx = ["" for _ in range(len(text_obs))]
        
        # Set python code flag
        enable_python_code = bool(OmegaConf.select(self.config, "env.informal_math.enable_python_code") or False)
        # Set rag system flag
        enable_local_rag = bool(OmegaConf.select(self.config, "env.informal_math.enable_local_rag") or False)
        # Get execution mode (default to agentic)
        execution_mode = str(OmegaConf.select(self.config, "env.informal_math.execution_mode") or "agentic")
        
        # Build tool_config dict for prompt generation (easier to extend with more tools)
        tool_config = {
            "enable_python_code": enable_python_code,
            "enable_local_rag": enable_local_rag,
        }
        
        for i in range(len(text_obs)):
            if init:
                template = get_policy_training_prompt(use_history=False, max_steps=self.config.env.max_steps, tool_config=tool_config)
                obs_i = template.format(question=self.tasks[i])
            else:
                memory_entry = "" if not memory_ctx else memory_ctx[i]
                template = get_policy_training_prompt(use_history=True, max_steps=self.config.env.max_steps, tool_config=tool_config)
                obs_i = template.format(question=self.tasks[i], memory_context=memory_entry, step_count=len(self.memory[i]))
                    
            postprocess_text_obs.append(obs_i)
        return postprocess_text_obs


    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        # Find the last entry with active masks
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)

                data_source = info.get("data_source")
                if data_source is None:
                    tool_infos = info.get("tool_infos")
                    if isinstance(tool_infos, dict):
                        data_source = tool_infos.get("data_source", "unknown")
                    else:
                        data_source = "unknown"
                success[f"{data_source}_success_rate"].append(won_value)
                return  # Exit after finding the first active mask


class MedicalTrainingEnvironmentManager(EnvironmentManagerBase):
    """EnvironmentManager for MedicalTrainingEnv."""

    def __init__(self, envs, projection_f, config):
        memory_type = getattr(
            getattr(getattr(config, "env", None), "medical_training", None),
            "memory_type", "simple"
        )
        if memory_type == "score":
            self.memory = EvolvingMemory(sort_key="score", descending=True)
        elif memory_type == "simple":
            self.memory = SimpleMemory()
        else:
            raise ValueError(f"Invalid memory type for medical_training: {memory_type!r}")
        self.formats: List[str] = []  # per-episode format ("mcq" or "open_ended")
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = obs
        # Store format per episode for prompt selection
        self.formats = [kw.get("format", "open_ended") for kw in kwargs]
        self.memory.reset(batch_size=len(obs))
        observations = {
            "text": self.build_text_obs(obs, init=True),
            "image": None,
            "anchor": obs.copy(),
        }
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions, text_actions)
        self.memory.store({"text_obs": next_obs, "action": text_actions})
        next_observations = {
            "text": self.build_text_obs(next_obs),
            "image": None,
            "anchor": next_obs.copy(),
        }
        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)
        return next_observations, rewards, dones, infos

    def build_text_obs(self, text_obs: List[str], init: bool = False) -> List[str]:
        from alphaapollo.core.environments.prompts.medical_training import get_medical_training_prompt

        history_length = getattr(getattr(self.config, "env", None), "history_length", 0)
        memory_ctx = None
        if not init and history_length > 0:
            memory_ctx, _ = self.memory.fetch(history_length, obs_key="text_obs", action_key="action")
        elif not init:
            memory_ctx = ["" for _ in range(len(text_obs))]

        # Detect no-tool single-turn mode: all three medical tools explicitly disabled
        _mt = "env.medical_training"
        enable_med   = bool(OmegaConf.select(self.config, f"{_mt}.enable_med_search",       default=True))
        enable_drug  = bool(OmegaConf.select(self.config, f"{_mt}.enable_drug_kb",          default=True))
        enable_guide = bool(OmegaConf.select(self.config, f"{_mt}.enable_guideline_search", default=True))
        no_tool_mode = not enable_med and not enable_drug and not enable_guide

        max_steps = self.config.env.max_steps
        postprocess_text_obs = []
        for i in range(len(text_obs)):
            fmt = self.formats[i] if i < len(self.formats) else "open_ended"
            if no_tool_mode:
                fmt = "single_turn"  # Override: single-turn no-tool baseline for OE pass@k eval
            if init:
                template = get_medical_training_prompt(fmt=fmt, use_history=False, max_steps=max_steps)
                obs_i = template.format(question=self.tasks[i])
            else:
                memory_entry = "" if not memory_ctx else memory_ctx[i]
                template = get_medical_training_prompt(fmt=fmt, use_history=True, max_steps=max_steps)
                obs_i = template.format(
                    question=self.tasks[i],
                    memory_context=memory_entry,
                    step_count=len(self.memory[i]),
                )
            postprocess_text_obs.append(obs_i)
        return postprocess_text_obs


class SearchR1EnvironmentManager(EnvironmentManagerBase):
    """EnvironmentManager for SearchR1TrainingEnv.

    Mirrors MedicalTrainingEnvironmentManager but omits the MCQ / OE / single-turn
    format plumbing -- Search-R1 is always open-ended. Tool-response text is
    produced by the env inside ``<information>...</information>`` tags.
    """

    def __init__(self, envs, projection_f, config):
        memory_type = getattr(
            getattr(getattr(config, "env", None), "search_r1", None),
            "memory_type", "simple"
        )
        if memory_type == "score":
            self.memory = EvolvingMemory(sort_key="score", descending=True)
        elif memory_type == "simple":
            self.memory = SimpleMemory()
        else:
            raise ValueError(f"Invalid memory type for search_r1: {memory_type!r}")
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = obs
        self.memory.reset(batch_size=len(obs))
        observations = {
            "text": self.build_text_obs(obs, init=True),
            "image": None,
            "anchor": obs.copy(),
        }
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions, text_actions)
        self.memory.store({"text_obs": next_obs, "action": text_actions})
        next_observations = {
            "text": self.build_text_obs(next_obs),
            "image": None,
            "anchor": next_obs.copy(),
        }
        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)
        return next_observations, rewards, dones, infos

    def build_text_obs(self, text_obs: List[str], init: bool = False) -> List[str]:
        from alphaapollo.core.environments.prompts.search_r1 import get_search_r1_prompt

        history_length = getattr(getattr(self.config, "env", None), "history_length", 0)
        memory_ctx = None
        if not init and history_length > 0:
            memory_ctx, _ = self.memory.fetch(history_length, obs_key="text_obs", action_key="action")
        elif not init:
            memory_ctx = ["" for _ in range(len(text_obs))]

        max_steps = self.config.env.max_steps
        postprocess_text_obs = []
        for i in range(len(text_obs)):
            if init:
                template = get_search_r1_prompt(use_history=False, max_steps=max_steps)
                obs_i = template.format(question=self.tasks[i])
            else:
                memory_entry = "" if not memory_ctx else memory_ctx[i]
                template = get_search_r1_prompt(use_history=True, max_steps=max_steps)
                obs_i = template.format(
                    question=self.tasks[i],
                    memory_context=memory_entry,
                    step_count=len(self.memory[i]),
                )
            postprocess_text_obs.append(obs_i)
        return postprocess_text_obs


class CLISandboxEnvironmentManager(EnvironmentManagerBase):
    """EnvironmentManager for CLI sandbox (SWE-bench) RL training."""

    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = obs
        self.memory.reset(batch_size=len(obs))
        observations = {
            "text": self.build_text_obs(obs, init=True),
            "image": None,
            "anchor": obs.copy(),
        }
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions, text_actions)
        self.memory.store({"text_obs": next_obs, "action": text_actions})
        next_observations = {
            "text": self.build_text_obs(next_obs),
            "image": None,
            "anchor": next_obs.copy(),
        }
        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)
        return next_observations, rewards, dones, infos

    def build_text_obs(self, text_obs: List[str], init: bool = False) -> List[str]:
        from alphaapollo.core.environments.prompts import get_cli_benchmark_policy_prompt

        postprocess_text_obs: List[str] = []
        history_length = getattr(self.config.env, 'history_length', 0)

        memory_ctx = None
        if not init and history_length > 0:
            memory_ctx, _ = self.memory.fetch(history_length, obs_key="text_obs", action_key="action")
        elif not init:
            memory_ctx = ["" for _ in range(len(text_obs))]

        for i in range(len(text_obs)):
            if init:
                template = get_cli_benchmark_policy_prompt(use_history=False, max_steps=self.config.env.max_steps)
                obs_i = template.format(question=self.tasks[i])
            else:
                memory_entry = "" if not memory_ctx else memory_ctx[i]
                template = get_cli_benchmark_policy_prompt(use_history=True, max_steps=self.config.env.max_steps)
                obs_i = template.format(question=self.tasks[i], memory_context=memory_entry, step_count=len(self.memory[i]))
            postprocess_text_obs.append(obs_i)
        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                data_source = info.get("data_source", "cli_sandbox")
                success[f"{data_source}_success_rate"].append(won_value)
                return


class TerminalBenchEnvironmentManager(EnvironmentManagerBase):
    """EnvironmentManager for TerminalBench RL training."""

    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = obs
        self.memory.reset(batch_size=len(obs))
        observations = {
            "text": self.build_text_obs(obs, init=True),
            "image": None,
            "anchor": obs.copy(),
        }
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions, text_actions)
        self.memory.store({"text_obs": next_obs, "action": text_actions})
        next_observations = {
            "text": self.build_text_obs(next_obs),
            "image": None,
            "anchor": next_obs.copy(),
        }
        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)
        return next_observations, rewards, dones, infos

    def build_text_obs(self, text_obs: List[str], init: bool = False) -> List[str]:
        from alphaapollo.core.environments.prompts import get_terminalbench_policy_prompt

        postprocess_text_obs: List[str] = []
        history_length = getattr(self.config.env, 'history_length', 0)

        memory_ctx = None
        if not init and history_length > 0:
            memory_ctx, _ = self.memory.fetch(history_length, obs_key="text_obs", action_key="action")
        elif not init:
            memory_ctx = ["" for _ in range(len(text_obs))]

        for i in range(len(text_obs)):
            if init:
                template = get_terminalbench_policy_prompt(use_history=False, max_steps=self.config.env.max_steps)
                obs_i = template.format(question=self.tasks[i])
            else:
                memory_entry = "" if not memory_ctx else memory_ctx[i]
                template = get_terminalbench_policy_prompt(use_history=True, max_steps=self.config.env.max_steps)
                obs_i = template.format(question=self.tasks[i], memory_context=memory_entry, step_count=len(self.memory[i]))
            postprocess_text_obs.append(obs_i)
        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                data_source = info.get("data_source", "terminalbench")
                success[f"{data_source}_success_rate"].append(won_value)
                return


class PinchBenchEnvironmentManager(EnvironmentManagerBase):
    """EnvironmentManager for PinchBench RL training."""

    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = obs
        self.memory.reset(batch_size=len(obs))
        observations = {
            "text": self.build_text_obs(obs, init=True),
            "image": None,
            "anchor": obs.copy(),
        }
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions, text_actions)
        self.memory.store({"text_obs": next_obs, "action": text_actions})
        next_observations = {
            "text": self.build_text_obs(next_obs),
            "image": None,
            "anchor": next_obs.copy(),
        }
        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)
        return next_observations, rewards, dones, infos

    def build_text_obs(self, text_obs: List[str], init: bool = False) -> List[str]:
        from alphaapollo.core.environments.prompts import get_pinchbench_policy_prompt

        postprocess_text_obs: List[str] = []
        history_length = getattr(self.config.env, 'history_length', 0)

        memory_ctx = None
        if not init and history_length > 0:
            memory_ctx, _ = self.memory.fetch(history_length, obs_key="text_obs", action_key="action")
        elif not init:
            memory_ctx = ["" for _ in range(len(text_obs))]

        for i in range(len(text_obs)):
            if init:
                template = get_pinchbench_policy_prompt(use_history=False, max_steps=self.config.env.max_steps)
                obs_i = template.format(question=self.tasks[i])
            else:
                memory_entry = "" if not memory_ctx else memory_ctx[i]
                template = get_pinchbench_policy_prompt(use_history=True, max_steps=self.config.env.max_steps)
                obs_i = template.format(question=self.tasks[i], memory_context=memory_entry, step_count=len(self.memory[i]))
            postprocess_text_obs.append(obs_i)
        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                data_source = info.get("data_source", "pinchbench")
                success[f"{data_source}_success_rate"].append(won_value)
                return

def make_envs(config):
    """
    Create enviroments
    """
    # check if config.env.rollout.n is an integer
    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")
    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)

    # ======================= 
    # InformalMath Training
    # ======================= 
    if "informal_math_training" in config.env.env_name.lower():
        from .informal_math_training import (
            build_informal_math_training_envs,
            informal_math_training_projection)
        _envs = build_informal_math_training_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_config=config.env)
        _val_envs = build_informal_math_training_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_config=config.env)

        projection_f = partial(informal_math_training_projection)
        envs = InformalMathTrainingEnvironmentManager(_envs, projection_f, config)
        val_envs = InformalMathTrainingEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    
    # ======================= 
    # InformalMath Evolving
    # ======================= 
    elif "informal_math_evolving" in config.env.env_name.lower():
        from .informal_math_evolving import (
            build_informal_math_evolving_envs,
            informal_math_evolving_projection)
        _envs = build_informal_math_evolving_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_config=config.env)
        _val_envs = build_informal_math_evolving_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_config=config.env)

        projection_f = partial(informal_math_evolving_projection)
        envs = InformalMathEvolvingEnvironmentManager(_envs, projection_f, config)
        val_envs = InformalMathEvolvingEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs

    # =======================
    # Medical Training
    # =======================
    elif "medical_training" in config.env.env_name.lower():
        from .medical_training import (
            build_medical_training_envs,
            medical_training_projection)
        _envs = build_medical_training_envs(
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            is_train=True,
            env_config=config.env)
        _val_envs = build_medical_training_envs(
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            is_train=False,
            env_config=config.env)
        projection_f = partial(medical_training_projection)
        envs = MedicalTrainingEnvironmentManager(_envs, projection_f, config)
        val_envs = MedicalTrainingEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs

    # =======================
    # Search-R1 Training (Wikipedia retrieval, open-ended QA)
    # =======================
    elif "search_r1" in config.env.env_name.lower():
        from .search_r1 import (
            build_search_r1_envs,
            search_r1_projection)
        _envs = build_search_r1_envs(
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            is_train=True,
            env_config=config.env)
        _val_envs = build_search_r1_envs(
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            is_train=False,
            env_config=config.env)
        projection_f = partial(search_r1_projection)
        envs = SearchR1EnvironmentManager(_envs, projection_f, config)
        val_envs = SearchR1EnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs

    # =======================
    # RLTF (two-stage y1 → critique → y2)
    # =======================
    elif "rltf" in config.env.env_name.lower():
        from .rltf import build_rltf_envs, rltf_projection, RLTFEnvironmentManager
        domain = OmegaConf.select(config, "env.rltf.domain", default="math")
        _envs = build_rltf_envs(
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            env_config=config.env.rltf,
            domain=domain,
        )
        _val_envs = build_rltf_envs(
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            env_config=config.env.rltf,
            domain=domain,
        )
        projection_f = partial(rltf_projection)
        envs = RLTFEnvironmentManager(_envs, projection_f, config)
        val_envs = RLTFEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs

    # =======================
    # CLI Sandbox (SWE-bench)
    # =======================
    elif "cli_sandbox" in config.env.env_name.lower():
        from .cli_sandbox import build_cli_sandbox_envs, cli_sandbox_projection
        _envs = build_cli_sandbox_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_config=config.env)
        _val_envs = build_cli_sandbox_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_config=config.env)
        projection_f = partial(cli_sandbox_projection)
        envs = CLISandboxEnvironmentManager(_envs, projection_f, config)
        val_envs = CLISandboxEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs

    # =======================
    # TerminalBench
    # =======================
    elif "terminalbench" in config.env.env_name.lower():
        from .terminalbench import build_terminalbench_envs, terminalbench_projection
        _envs = build_terminalbench_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_config=config.env)
        _val_envs = build_terminalbench_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_config=config.env)
        projection_f = partial(terminalbench_projection)
        envs = TerminalBenchEnvironmentManager(_envs, projection_f, config)
        val_envs = TerminalBenchEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs

    # =======================
    # PinchBench
    # =======================
    elif "pinchbench" in config.env.env_name.lower():
        from .pinchbench import build_pinchbench_envs, pinchbench_projection
        _envs = build_pinchbench_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_config=config.env)
        _val_envs = build_pinchbench_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_config=config.env)
        projection_f = partial(pinchbench_projection)
        envs = PinchBenchEnvironmentManager(_envs, projection_f, config)
        val_envs = PinchBenchEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs

    else:
        raise ValueError(f"Environment {config.env.env_name} not supported")


# ---------------------------------------------------------------------------
# PerturbationPredictionEvolvingEnvironmentManager
# ---------------------------------------------------------------------------

class PerturbationPredictionEvolvingEnvironmentManager(EnvironmentManagerBase):
    """EnvironmentManager for OpenProblems perturbation prediction evolution."""

    STAGE_NAMES = {
        0: "understand_plan",
        1: "validate_select",
        2: "generate_check",
        3: "commit_reflect",
    }

    ACTION_TAGS = [
        "python_code",
        "perturbation_plan",
        "perturbation_prediction_check",
        "perturbation_data_summary",
        "perturbation_baseline",
        "perturbation_validate",
        "perturbation_model",
        "answer",
        "report",
    ]

    STAGE_ALLOWED_TAGS = {
        0: {"perturbation_plan", "perturbation_data_summary"},
        1: {"perturbation_validate"},
        2: {"perturbation_model", "perturbation_baseline", "perturbation_prediction_check", "python_code"},
        3: {"answer"},
    }

    def __init__(self, envs, projection_f, config):
        task_cfg = config.env.perturbation_prediction_evolving
        if task_cfg.memory_type == "score":
            self.memory = EvolvingMemory(sort_key="score", descending=True)
        elif task_cfg.memory_type == "ndimensional":
            self.memory = NDimensionalMemory(
                dimensions=["complexity", "performance"],
                performance_key="score",
                complexity_key="action",
            )
        elif task_cfg.memory_type == "simple":
            self.memory = SimpleMemory()
        else:
            raise ValueError(f"Invalid memory type: {task_cfg.memory_type}")
        self.best_checked_candidates: List[Optional[Dict[str, Any]]] = []
        super().__init__(envs, projection_f, config)

        stage_policy_on = bool(
            OmegaConf.select(
                config,
                "env.perturbation_prediction_evolving.stage_policy",
                default=True,
            )
        )
        if stage_policy_on:
            configured_max_steps = int(OmegaConf.select(config, "env.max_steps") or 0)
            if configured_max_steps < 4:
                raise ValueError(
                    f"stage_policy requires max_steps >= 4 (got {configured_max_steps}). "
                    "Set env.perturbation_prediction_evolving.stage_policy=false to disable, "
                    "or set policy_env.max_steps >= 4."
                )

    @staticmethod
    def _candidate_from_checker_result(
        checker_result: Optional[Dict[str, Any]],
        *,
        source: str,
        tool_input: Any = None,
        method_name: Optional[str] = None,
        result_payload: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(checker_result, dict):
            return None
        result_payload = result_payload if isinstance(result_payload, dict) else {}
        score_raw = checker_result.get("score", 0.0)
        score = float(score_raw) if isinstance(score_raw, (int, float)) else 0.0
        prediction_file = checker_result.get("prediction_file") or result_payload.get("prediction_file")
        return {
            "source": source,
            "tool_input": tool_input,
            "prediction_file": prediction_file,
            "method_name": (
                method_name
                or result_payload.get("method_name")
                or result_payload.get("tool_name")
                or source
            ),
            "valid": bool(checker_result.get("valid", False)),
            "score": score,
            "checker_result": checker_result,
        }

    @classmethod
    def _choose_best_candidate(
        cls,
        current: Optional[Dict[str, Any]],
        candidate: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        if candidate is None:
            return current
        if current is None:
            return candidate
        current_valid = bool(current.get("valid", False))
        candidate_valid = bool(candidate.get("valid", False))
        if candidate_valid != current_valid:
            return candidate if candidate_valid else current
        current_score = float(current.get("score", 0.0) or 0.0)
        candidate_score = float(candidate.get("score", 0.0) or 0.0)
        return candidate if candidate_score > current_score else current

    def _update_best_checked_candidate(self, env_idx: int, info: Dict[str, Any]) -> None:
        if env_idx >= len(self.best_checked_candidates):
            return

        candidates: List[Optional[Dict[str, Any]]] = []
        tool_infos = info.get("tool_infos")
        if isinstance(tool_infos, dict):
            tool_entries = [tool_infos]
        elif isinstance(tool_infos, list):
            tool_entries = tool_infos
        else:
            tool_entries = []

        for tool_info in tool_entries:
            if not isinstance(tool_info, dict):
                continue
            result_payload = tool_info.get("result")
            checker_result = tool_info.get("checker_result")
            if not isinstance(checker_result, dict) and isinstance(result_payload, dict):
                checker_result = result_payload.get("checker_result")
            candidates.append(
                self._candidate_from_checker_result(
                    checker_result,
                    source=str(tool_info.get("tool_name") or "tool"),
                    tool_input=tool_info.get("tool_input"),
                    method_name=(
                        result_payload.get("method_name")
                        if isinstance(result_payload, dict)
                        else None
                    ),
                    result_payload=result_payload if isinstance(result_payload, dict) else None,
                )
            )

        if isinstance(info.get("checker_result"), dict):
            candidates.append(
                self._candidate_from_checker_result(
                    info.get("checker_result"),
                    source="policy_step",
                    method_name="policy_step_candidate",
                )
            )

        best = self.best_checked_candidates[env_idx]
        for candidate in candidates:
            best = self._choose_best_candidate(best, candidate)
        self.best_checked_candidates[env_idx] = best

    def _candidate_commit_context(self, env_idx: int) -> str:
        candidate = (
            self.best_checked_candidates[env_idx]
            if env_idx < len(self.best_checked_candidates)
            else None
        )
        if not candidate:
            return (
                "No checked prediction candidate has been generated in this round yet. "
                "Stage 3 should submit a valid prediction_file from Stage 2 if one appears."
            )

        checker = candidate.get("checker_result") or {}
        metrics = checker.get("metrics") if isinstance(checker.get("metrics"), dict) else {}
        answer = {
            "prediction_file": candidate.get("prediction_file"),
            "method_name": candidate.get("method_name") or candidate.get("source") or "candidate",
            "notes": (
                f"Selected from Stage 2 checker result; valid={candidate.get('valid')}, "
                f"score={candidate.get('score')}, source={candidate.get('source')}."
            ),
            "next_round_suggestion": "Try one concrete mutation that changes alpha, feature set, or ensemble weighting.",
        }
        lines = [
            "Best checked Stage 2 candidate available for submission:",
            f"- prediction_file: {candidate.get('prediction_file')}",
            f"- method_name: {candidate.get('method_name')}",
            f"- source: {candidate.get('source')}",
            f"- valid: {candidate.get('valid')}",
            f"- score: {candidate.get('score')}",
        ]
        if metrics:
            lines.append(f"- metrics: {json.dumps(metrics, ensure_ascii=False)}")
        violations = checker.get("violations") or []
        if violations:
            lines.append(f"- violations: {violations[:5]}")
        if candidate.get("valid") and candidate.get("prediction_file"):
            lines.append("Stage 3 must submit exactly this prediction_file unless memory contains a strictly better valid checked candidate.")
            lines.append("<answer>" + json.dumps(answer, ensure_ascii=False) + "</answer>")
        else:
            lines.append("This candidate is not valid. Prefer a previous valid solution if available; otherwise submit it only as a failed attempt.")
        return "\n".join(lines)

    def _stage_policy_enabled(self) -> bool:
        return bool(
            OmegaConf.select(
                self.config,
                "env.perturbation_prediction_evolving.stage_policy",
                default=True,
            )
        )

    def _force_checker_enabled(self) -> bool:
        return bool(
            OmegaConf.select(
                self.config,
                "env.perturbation_prediction_evolving.force_checker_for_candidates",
                default=True,
            )
        )

    def _stage_index(self, env_idx: int) -> int:
        step_count = len(self.memory[env_idx]) if self.memory is not None else 0
        max_steps = int(OmegaConf.select(self.config, "env.max_steps") or 4)
        if max_steps <= 1 or step_count >= max_steps - 1:
            return 3
        return min(max(step_count, 0), 2)

    _TOOL_CALL_ROUTABLE = {
        "python_code",
        "perturbation_plan",
        "perturbation_data_summary",
        "perturbation_baseline",
        "perturbation_validate",
        "perturbation_model",
        "perturbation_prediction_check",
    }

    @classmethod
    def _peek_tool_call_routed_name(cls, action: str) -> Optional[str]:
        if not action or "<tool_call>" not in action:
            return None
        match = re.search(r"<tool_call>(.*?)</tool_call>", action, re.DOTALL | re.IGNORECASE)
        if not match:
            return None
        try:
            payload = json.loads(match.group(1).strip())
        except (json.JSONDecodeError, TypeError):
            return None
        if not isinstance(payload, dict):
            return None
        routed = payload.get("tool_name") or payload.get("name") or payload.get("function")
        if isinstance(routed, str) and routed in cls._TOOL_CALL_ROUTABLE:
            return routed
        return None

    @classmethod
    def _action_tags(cls, action: str) -> List[str]:
        tags: List[str] = []
        action = action or ""
        for tag in cls.ACTION_TAGS:
            if re.search(rf"<{tag}\b[^>]*>.*?</{tag}>", action, re.IGNORECASE | re.DOTALL):
                tags.append(tag)
        if not tags:
            routed = cls._peek_tool_call_routed_name(action)
            if routed is not None:
                tags.append(routed)
        return tags

    @staticmethod
    def _invalid_stage_observation(stage_idx: int, tags: List[str]) -> str:
        payload = {
            "status": "invalid_stage_action",
            "stage": stage_idx,
            "stage_name": PerturbationPredictionEvolvingEnvironmentManager.STAGE_NAMES.get(stage_idx),
            "received_tags": tags,
            "allowed_tags": sorted(
                PerturbationPredictionEvolvingEnvironmentManager.STAGE_ALLOWED_TAGS.get(stage_idx, set())
            ),
            "notes": "Action was rejected before execution. Follow the current stage protocol.",
        }
        return "\n<tool_response>" + json.dumps(payload, ensure_ascii=False) + "</tool_response>\n"

    @staticmethod
    def _force_run_checker(action: str) -> str:
        for tag in ("perturbation_model", "perturbation_baseline"):
            block = _extract_tag_block(action, tag)
            if not block:
                continue
            try:
                payload = json.loads(block)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            payload["run_checker"] = True
            tag_open = f"<{tag}>"
            tag_close = f"</{tag}>"
            prefix = action[: action.find(tag_open)]
            suffix = action[action.find(tag_close) + len(tag_close):]
            return (
                prefix
                + tag_open
                + json.dumps(payload, ensure_ascii=False)
                + tag_close
                + suffix
            )
        block = _extract_tag_block(action, "tool_call")
        if block:
            try:
                payload = json.loads(block)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                routed = (
                    payload.get("tool_name")
                    or payload.get("name")
                    or payload.get("function")
                )
                if routed in ("perturbation_model", "perturbation_baseline"):
                    target = payload
                    for nested_key in ("arguments", "parameters", "args"):
                        nested = payload.get(nested_key)
                        if isinstance(nested, dict):
                            target = nested
                            break
                    target["run_checker"] = True
                    prefix = action[: action.find("<tool_call>")]
                    suffix = action[action.find("</tool_call>") + len("</tool_call>"):]
                    return (
                        prefix
                        + "<tool_call>"
                        + json.dumps(payload, ensure_ascii=False)
                        + "</tool_call>"
                        + suffix
                    )
        return action

    def _build_auto_answer(self, env_idx: int) -> Optional[str]:
        if env_idx >= len(self.best_checked_candidates):
            return None
        candidate = self.best_checked_candidates[env_idx]
        if not isinstance(candidate, dict):
            return None
        if not candidate.get("valid"):
            return None
        prediction_file = candidate.get("prediction_file")
        if not prediction_file:
            return None
        score = candidate.get("score")
        source = candidate.get("source")
        answer_payload = {
            "prediction_file": prediction_file,
            "method_name": candidate.get("method_name") or source or "auto_commit",
            "notes": (
                f"auto-committed from best Stage 2 candidate "
                f"(source={source}, score={score})"
            ),
            "next_round_suggestion": "Try one concrete mutation (alpha, feature set, or ensemble weighting).",
        }
        return "<answer>" + json.dumps(answer_payload, ensure_ascii=False) + "</answer>"

    def _apply_stage_constraints(self, actions: List[str], valids: List[int]) -> Tuple[List[str], List[int], List[Optional[str]]]:
        if not self._stage_policy_enabled():
            return actions, valids, [None] * len(actions)

        constrained_actions = list(actions)
        invalid_observations: List[Optional[str]] = [None] * len(actions)

        for idx, action in enumerate(constrained_actions):
            stage_idx = self._stage_index(idx)
            tags = self._action_tags(action)
            allowed = self.STAGE_ALLOWED_TAGS.get(stage_idx, set())
            if len(tags) != 1 or tags[0] not in allowed:
                valids[idx] = 0
                invalid_observations[idx] = self._invalid_stage_observation(stage_idx, tags)
                auto_answer = (
                    self._build_auto_answer(idx) if stage_idx == 3 else None
                )
                if auto_answer is not None:
                    constrained_actions[idx] = auto_answer
                else:
                    constrained_actions[idx] = (
                        "<perturbation_plan>"
                        + json.dumps(
                            {
                                "invalid_stage_action": True,
                                "stage": stage_idx,
                                "received_tags": tags,
                            },
                            ensure_ascii=False,
                        )
                        + "</perturbation_plan>"
                    )
                continue

            if stage_idx == 2 and self._force_checker_enabled():
                constrained_actions[idx] = self._force_run_checker(action)

        return constrained_actions, valids, invalid_observations

    @staticmethod
    def _sanitize_action_for_memory(action: str, reason: Optional[str]) -> str:
        if reason == "empty_action":
            return "[EMPTY_ACTION]"
        if reason == "report":
            return "[REPORT_REDACTED]"
        return action if action else "[UNSPECIFIED_ACTION]"

    def reset(self, kwargs, verifier: bool = False, use_previous_solutions: bool = False) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = [k.get("question", "") for k in kwargs]
        self.problem_kwargs = list(kwargs)

        self.memory.reset(batch_size=len(obs))
        self.best_checked_candidates = [None for _ in range(len(obs))]

        observations = {
            "text": self.build_text_obs(
                obs,
                init=True,
                verifier=verifier,
                use_previous_solutions=use_previous_solutions,
                previous_solutions=kwargs[0].get("previous_solutions", ""),
            ),
            "image": None,
            "anchor": obs.copy(),
        }

        return observations, infos

    def step(
        self,
        text_actions: List[str],
        store_full_action: bool = False,
        verifier: bool = False,
        use_previous_solutions: bool = False,
        previous_solutions: str = "",
        env_dones: Optional[List[bool]] = None,
    ):
        actions, valids = self.projection_f(text_actions)
        actions, valids, stage_invalid_observations = self._apply_stage_constraints(actions, valids)

        env_text_actions: List[str] = list(text_actions)
        for i, invalid_obs in enumerate(stage_invalid_observations):
            if invalid_obs is None:
                continue
            if i < len(env_text_actions) and i < len(actions):
                env_text_actions[i] = actions[i] or ""

        force_done = [False] * len(actions)
        done_reasons: List[Optional[str]] = [None] * len(actions)
        sanitized_proj_actions: List[str] = []
        sanitized_full_actions: List[str] = []

        for idx, (projected, raw) in enumerate(zip(actions, text_actions)):
            projected_str = projected or ""
            raw_str = raw or ""
            has_report = ("<report>" in projected_str.lower() and "</report>" in projected_str.lower())
            is_empty = not projected_str.strip()

            if is_empty:
                force_done[idx] = True
                done_reasons[idx] = "empty_action"
                valids[idx] = 0
            elif has_report:
                force_done[idx] = True
                done_reasons[idx] = "report"

            sanitized_proj_actions.append(
                self._sanitize_action_for_memory(projected_str, done_reasons[idx])
            )
            sanitized_full_actions.append(
                self._sanitize_action_for_memory(
                    raw_str if raw_str == projected_str else projected_str,
                    done_reasons[idx],
                )
            )

        next_obs, rewards, dones, infos = self.envs.step(actions, env_text_actions)

        for i, invalid_obs in enumerate(stage_invalid_observations):
            if invalid_obs is None:
                continue
            if i < len(next_obs):
                next_obs[i] = invalid_obs
            if i < len(rewards):
                rewards[i] = 0.0
            if i < len(dones):
                dones[i] = False
            if i < len(infos):
                infos[i]["stage_policy_violation"] = True
                infos[i]["stage_policy_observation"] = invalid_obs
            if i < len(sanitized_proj_actions):
                sanitized_proj_actions[i] = "[STAGE_POLICY_REJECTED]"
            if i < len(sanitized_full_actions):
                sanitized_full_actions[i] = "[STAGE_POLICY_REJECTED]"

        if env_dones is not None:
            for i, already_done in enumerate(env_dones):
                if already_done:
                    dones[i] = True
                    rewards[i] = 0
                    infos[i]["already_done"] = True
                    if i < len(next_obs):
                        next_obs[i] = ""

        for i in range(len(dones)):
            if force_done[i]:
                dones[i] = True
                infos[i]["forced_done"] = True
                infos[i]["done_reason"] = done_reasons[i]

        for i, info in enumerate(infos):
            if isinstance(info, dict):
                self._update_best_checked_candidate(i, info)

        compact_proj_actions = [
            _compact_perturbation_action_for_memory(action) for action in sanitized_proj_actions
        ]
        compact_full_actions = [
            _compact_perturbation_action_for_memory(action) for action in sanitized_full_actions
        ]
        compact_next_obs = [
            _compact_perturbation_observation_for_memory(obs) for obs in next_obs
        ]

        task_cfg = self.config.env.perturbation_prediction_evolving
        if task_cfg.memory_type in ["score", "ndimensional"]:
            self.memory.store({
                "text_obs": compact_next_obs,
                "action": compact_full_actions if store_full_action else compact_proj_actions,
                "raw_text_obs": next_obs,
                "raw_action": sanitized_full_actions if store_full_action else sanitized_proj_actions,
                "meta_info": {
                    "score": rewards,
                },
            })
        else:
            self.memory.store({
                "text_obs": compact_next_obs,
                "action": compact_full_actions if store_full_action else compact_proj_actions,
                "raw_text_obs": next_obs,
                "raw_action": sanitized_full_actions if store_full_action else sanitized_proj_actions,
            })

        next_observations = {
            "text": self.build_text_obs(
                next_obs,
                verifier=verifier,
                use_previous_solutions=use_previous_solutions,
                previous_solutions=previous_solutions,
            ),
            "image": None,
            "anchor": next_obs.copy(),
        }

        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])
            if isinstance(info, dict):
                if i < len(self.best_checked_candidates):
                    info["best_checked_candidate"] = self.best_checked_candidates[i]

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def build_text_obs(
        self,
        text_obs: List[str],
        init: bool = False,
        verifier: bool = False,
        use_previous_solutions: bool = False,
        previous_solutions: str = "",
    ) -> List[str]:
        from alphaapollo.core.environments.prompts import perturbation_prediction_evolving as pp_prompts

        postprocess_text_obs: List[str] = []
        history_length = 0
        if hasattr(self.config, "env") and hasattr(self.config.env, "history_length"):
            history_length = self.config.env.history_length

        memory_ctx = None
        if not init and history_length > 0:
            memory_ctx, _ = self.memory.fetch(
                history_length,
                obs_key="text_obs",
                action_key="action",
            )
        elif not init:
            memory_ctx = ["" for _ in range(len(text_obs))]

        task_cfg = self.config.env.perturbation_prediction_evolving
        enable_python_code = bool(OmegaConf.select(self.config, "env.perturbation_prediction_evolving.enable_python_code") or False)
        checker_cfg = OmegaConf.select(self.config, "env.perturbation_prediction_evolving.enable_checker")
        enable_checker = True if checker_cfg is None else bool(checker_cfg)
        use_stage_policy = self._stage_policy_enabled() and not verifier

        for i in range(len(text_obs)):
            problem = self.problem_kwargs[i] if hasattr(self, "problem_kwargs") and i < len(self.problem_kwargs) else {}
            if init:
                if verifier:
                    template = pp_prompts.get_verifier_prompt(
                        enable_python_code,
                        use_history=False,
                        enable_checker=enable_checker,
                    )
                    obs_i = template.format(
                        question=self.tasks[i],
                        policy_solution=text_obs[i],
                    )
                    if not hasattr(self, "policy_solutions"):
                        self.policy_solutions = {}
                    self.policy_solutions[i] = text_obs[i]
                else:
                    if use_stage_policy:
                        template, stage_block = pp_prompts.get_stage_policy_prompt(
                            stage_index=0,
                            total_stages=int(OmegaConf.select(self.config, "env.max_steps") or 4),
                        )
                    else:
                        template = pp_prompts.get_policy_prompt(
                            enable_python_code,
                            use_history=False,
                            use_previous_solutions=use_previous_solutions,
                            enable_checker=enable_checker,
                        )
                        stage_block = ""
                    obs_i = pp_prompts.format_policy_prompt(
                        template,
                        question=self.tasks[i],
                        train_h5ad=problem.get("train_h5ad", ""),
                        id_map_csv=problem.get("id_map_csv", ""),
                        dataset_summary_path=problem.get("dataset_summary_path", ""),
                        output_dir=problem.get("output_dir", ""),
                        target_layer=problem.get("target_layer", getattr(task_cfg, "target_layer", "clipped_sign_log10_pval")),
                        prediction_layer=problem.get("prediction_layer", getattr(task_cfg, "prediction_layer", "prediction")),
                        use_debug=bool(problem.get("use_debug", False)),
                        n_train_obs=int(problem.get("n_train_obs", 0) or 0),
                        n_test_obs=int(problem.get("n_test_obs", 0) or 0),
                        n_genes=int(problem.get("n_genes", 0) or 0),
                        previous_solutions=problem.get("previous_solutions", previous_solutions),
                        stage_block=stage_block,
                        candidate_commit_context=self._candidate_commit_context(i),
                    )
            else:
                memory_entry = "" if not memory_ctx else memory_ctx[i]
                if verifier:
                    template = pp_prompts.get_verifier_prompt(
                        enable_python_code,
                        use_history=True,
                        enable_checker=enable_checker,
                    )
                    policy_sol = self.policy_solutions.get(i, "") if hasattr(self, "policy_solutions") else ""
                    obs_i = template.format(
                        question=self.tasks[i],
                        policy_solution=policy_sol,
                        memory_context=memory_entry,
                        step_count=len(self.memory[i]),
                    )
                else:
                    if use_stage_policy:
                        stage_idx = self._stage_index(i)
                        template, stage_block = pp_prompts.get_stage_policy_prompt(
                            stage_index=stage_idx,
                            total_stages=int(OmegaConf.select(self.config, "env.max_steps") or 4),
                        )
                    else:
                        template = pp_prompts.get_policy_prompt(
                            enable_python_code,
                            use_history=True,
                            use_previous_solutions=use_previous_solutions,
                            enable_checker=enable_checker,
                        )
                        stage_block = ""
                    obs_i = pp_prompts.format_policy_prompt(
                        template,
                        question=self.tasks[i],
                        train_h5ad=problem.get("train_h5ad", ""),
                        id_map_csv=problem.get("id_map_csv", ""),
                        dataset_summary_path=problem.get("dataset_summary_path", ""),
                        output_dir=problem.get("output_dir", ""),
                        target_layer=problem.get("target_layer", getattr(task_cfg, "target_layer", "clipped_sign_log10_pval")),
                        prediction_layer=problem.get("prediction_layer", getattr(task_cfg, "prediction_layer", "prediction")),
                        use_debug=bool(problem.get("use_debug", False)),
                        n_train_obs=int(problem.get("n_train_obs", 0) or 0),
                        n_test_obs=int(problem.get("n_test_obs", 0) or 0),
                        n_genes=int(problem.get("n_genes", 0) or 0),
                        previous_solutions=previous_solutions,
                        memory_context=memory_entry,
                        step_count=len(self.memory[i]),
                        stage_block=stage_block,
                        candidate_commit_context=self._candidate_commit_context(i),
                    )

            postprocess_text_obs.append(obs_i)

        return postprocess_text_obs

