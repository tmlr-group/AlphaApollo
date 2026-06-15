# Copyright 2026 TMLR Group
# Apache License 2.0
"""RLTF two-stage environments (y1 -> critique -> y2).

Two concrete classes:
  RLTFMathEnv    — informal math, with optional python_code tool in y2
  RLTFMedicalEnv — medical MCQ / open-ended, with optional medical tools

Stage logic (shared):
  Step 0 (turn_idx=0): model generates y1.
      - If tools enabled and model calls a tool → execute tool, return response,
        stay in turn_idx=0 (tool_calling=True in metadata).
      - Otherwise judge evaluates y1 and generates critique.
      - If early_termination=True and y1 is CORRECT → episode ends, reward=1.0.
      - Otherwise → return critique as next observation (turn_idx=1).
  Step 1 (turn_idx=1): model generates y2.
      - If tools enabled and model calls a tool → execute tool, return response,
        stay in turn_idx=1 (tool_calling=True in metadata).
      - Otherwise judge evaluates y2.
      - Episode ends, reward = 1.0 if y2 correct, else 0.0.

'tool_calling=True' in metadata signals the env_manager to build a
within-stage continuation prompt rather than a stage transition prompt.
'turn_idx' is preserved during tool turns so the reward manager can
still correctly attribute y1 vs y2 tokens.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from omegaconf import DictConfig

from alphaapollo.core.environments.informal_math_training.base_text_env import (
    BaseTextEnv,
    BaseTextEnvStepOutput,
)

# Medical tool tags — same as MedicalTrainingEnv
_MEDICAL_TOOL_PATTERNS = [
    ("med_search",       r"<med_search>(.*?)</med_search>"),
    ("drug_kb",          r"<drug_kb>(.*?)</drug_kb>"),
    ("guideline_search", r"<guideline_search>(.*?)</guideline_search>"),
]
_MEDICAL_TOOL_GROUP_NAME = "MedicalToolGroup"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_answer_segment(text: str) -> Optional[str]:
    matches = list(re.finditer(r"<answer>(.*?)</answer>", text, re.DOTALL))
    if not matches:
        return None
    return matches[-1].group(1).strip()


# ---------------------------------------------------------------------------
# Base two-stage env
# ---------------------------------------------------------------------------

class RLTFBaseEnv(BaseTextEnv):
    """Abstract two-stage env. Subclasses implement _rule_score and _build_judge.

    When max_tool_steps_per_stage > 0, each stage (y1 and y2) allows that many
    intermediate tool-call turns before the judge is invoked.
    """

    def __init__(self, env_config: DictConfig) -> None:
        super().__init__()
        self._env_config = env_config
        self.early_termination: bool = getattr(env_config, "early_termination", True)
        self.max_tool_steps_per_stage: int = int(
            getattr(env_config, "max_tool_steps_per_stage", 0)
        )
        # judge is built lazily in reset() because it needs domain/fmt info
        self._judge = None

    # -- subclass interface --------------------------------------------------

    def _build_judge(self):
        """Return an RLTFJudge instance (called once per reset)."""
        raise NotImplementedError

    def _rule_score(self, answer: str) -> float:
        """Quick rule-based score without calling judge (optional fast path)."""
        raise NotImplementedError

    def _parse_tool_calls(self, raw: str) -> List[Tuple[str, str]]:
        """Parse tool calls from model output. Returns list of (tool_name, tool_input).

        Returns empty list when tools are not supported or no tool call found.
        Subclasses override this to add tool support.
        """
        return []

    def _call_tool(self, tool_name: str, tool_input: str) -> str:
        """Execute a tool and return the response string wrapped in <tool_response>.

        Subclasses that support tools must override this.
        """
        raise NotImplementedError(f"Tool calling not supported in {type(self).__name__}")

    # -- common reset --------------------------------------------------------

    def reset(self, extras: Optional[Dict[str, Any]] = None) -> None:
        extras = extras or {}
        for key in ("question", "ground_truth"):
            assert key in extras, f"RLTFBaseEnv.reset requires '{key}' in extras"

        self.question: str = extras["question"]
        self.ground_truth: str = extras["ground_truth"]
        self.data_source: str = extras.get("data_source", "unknown")
        self.domain: str = extras.get("domain", "math")
        self.fmt: str = extras.get("format", "open_ended")

        self.turn_idx: int = 0        # 0 = y1, 1 = y2
        self.y1_text: str = ""        # raw model output from stage 1 (last action)
        self.critique: str = ""       # judge critique from stage 1
        self.done: bool = False

        # Tool-step counters and conversation logs per stage
        self.y1_tool_steps: int = 0
        self.y2_tool_steps: int = 0
        # Each entry: {"action": str, "tool_response": str}
        self.y1_history: List[Dict[str, str]] = []
        self.y2_history: List[Dict[str, str]] = []

        self._judge = self._build_judge()

    # -- main step -----------------------------------------------------------

    def step(self, action: Any, text_actions: Any = None) -> BaseTextEnvStepOutput:
        raw = text_actions if isinstance(text_actions, str) else action

        if self.turn_idx == 0:
            return self._step_y1(raw)
        else:
            return self._step_y2(raw)

    def _step_y1(self, raw: str) -> BaseTextEnvStepOutput:
        # Check for tool calls if tools are enabled and steps remain
        if self.max_tool_steps_per_stage > 0 and self.y1_tool_steps < self.max_tool_steps_per_stage:
            tool_calls = self._parse_tool_calls(raw)
            if tool_calls:
                tool_name, tool_input = tool_calls[0]
                try:
                    tool_response = self._call_tool(tool_name, tool_input)
                except Exception as exc:
                    tool_response = f"\n<tool_response>Error: {exc}</tool_response>\n"
                self.y1_tool_steps += 1
                self.y1_history.append({"action": raw, "tool_response": tool_response})
                return BaseTextEnvStepOutput(
                    observations=[{"role": "user", "content": tool_response}],
                    reward=0.0,
                    done=False,
                    metadata={
                        "turn_idx": 0,
                        "data_source": self.data_source,
                        "tool_calling": True,
                        "tool_name": tool_name,
                    },
                    postprocessed_action=raw,
                )

        # No tool call (or tools disabled / steps exhausted) → judge y1
        self.y1_text = raw

        is_correct, critique = self._judge.judge(
            question=self.question,
            answer=raw,
            ground_truth=self.ground_truth,
        )
        self.critique = critique

        metadata = {
            "turn_idx": 0,
            "data_source": self.data_source,
            "tool_calling": False,
            "y1_correct": is_correct,
        }

        if self.early_termination and is_correct:
            self.done = True
            return BaseTextEnvStepOutput(
                observations=[],
                reward=1.0,
                done=True,
                metadata=metadata,
                postprocessed_action=raw,
            )

        # Not done — advance to stage 2, pass critique as observation
        self.turn_idx = 1
        obs_text = critique  # env_manager will wrap this into a stage-2 prompt
        return BaseTextEnvStepOutput(
            observations=[{"role": "user", "content": obs_text}],
            reward=0.0,
            done=False,
            metadata=metadata,
            postprocessed_action=raw,
        )

    def _step_y2(self, raw: str) -> BaseTextEnvStepOutput:
        # Check for tool calls if tools are enabled and steps remain
        if self.max_tool_steps_per_stage > 0 and self.y2_tool_steps < self.max_tool_steps_per_stage:
            tool_calls = self._parse_tool_calls(raw)
            if tool_calls:
                tool_name, tool_input = tool_calls[0]
                try:
                    tool_response = self._call_tool(tool_name, tool_input)
                except Exception as exc:
                    tool_response = f"\n<tool_response>Error: {exc}</tool_response>\n"
                self.y2_tool_steps += 1
                self.y2_history.append({"action": raw, "tool_response": tool_response})
                return BaseTextEnvStepOutput(
                    observations=[{"role": "user", "content": tool_response}],
                    reward=0.0,
                    done=False,
                    metadata={
                        "turn_idx": 1,
                        "data_source": self.data_source,
                        "tool_calling": True,
                        "tool_name": tool_name,
                    },
                    postprocessed_action=raw,
                )

        # No tool call → judge y2 and end episode
        is_correct, _ = self._judge.judge(
            question=self.question,
            answer=raw,
            ground_truth=self.ground_truth,
        )
        reward = 1.0 if is_correct else 0.0
        self.done = True

        metadata = {
            "turn_idx": 1,
            "data_source": self.data_source,
            "tool_calling": False,
            "y2_correct": is_correct,
        }

        return BaseTextEnvStepOutput(
            observations=[],
            reward=reward,
            done=True,
            metadata=metadata,
            postprocessed_action=raw,
        )


# ---------------------------------------------------------------------------
# Math variant
# ---------------------------------------------------------------------------

class RLTFMathEnv(RLTFBaseEnv):
    """RLTF two-stage env for informal math."""

    def _build_judge(self):
        from alphaapollo.core.environments.rltf.judge import RLTFJudge
        vllm_cfg = getattr(self._env_config, "vllm", None)
        assert vllm_cfg is not None, "RLTFMathEnv requires env_config.vllm to be set"
        return RLTFJudge(vllm_cfg=vllm_cfg, domain="math")

    def _rule_score(self, answer: str) -> float:
        from alphaapollo.core.environments.informal_math_training.utils.qwen_math import compute_score
        return compute_score(solution_str=answer, ground_truth=self.ground_truth)


# ---------------------------------------------------------------------------
# Medical variant
# ---------------------------------------------------------------------------

class RLTFMedicalEnv(RLTFBaseEnv):
    """RLTF two-stage env for medical QA (MCQ and open-ended).

    When env_config.max_tool_steps_per_stage > 0, the three medical tools
    (med_search, drug_kb, guideline_search) are available in both y1 and y2.
    Tool index paths are read from env_config (same keys as MedicalTrainingEnv).
    """

    def __init__(self, env_config: DictConfig) -> None:
        super().__init__(env_config)
        self._tool_group = None
        if self.max_tool_steps_per_stage > 0:
            self._init_medical_tools(env_config)

    def _init_medical_tools(self, env_config: DictConfig) -> None:
        from alphaapollo.core.tools.medical.medical_tools import MedicalToolGroup
        tool_config = {
            "enable_med_search":           getattr(env_config, "enable_med_search",           True),
            "enable_drug_kb":              getattr(env_config, "enable_drug_kb",              True),
            "enable_guideline_search":     getattr(env_config, "enable_guideline_search",     True),
            "med_search_index_path":       getattr(env_config, "med_search_index_path",       "data/medical/indexes/med_search"),
            "guideline_search_index_path": getattr(env_config, "guideline_search_index_path", "data/medical/indexes/guideline_search"),
            "drug_kb_path":                getattr(env_config, "drug_kb_path",                "data/medical/sample_drugbank.json"),
        }
        self._tool_group = MedicalToolGroup(tool_config=tool_config)
        self.init_tool_groups([self._tool_group])

    def reset(self, extras: Optional[Dict[str, Any]] = None) -> None:
        super().reset(extras)
        self.fmt = extras.get("format", "open_ended") if extras else "open_ended"

    def _build_judge(self):
        from alphaapollo.core.environments.rltf.judge import RLTFJudge
        vllm_cfg = getattr(self._env_config, "vllm", None)
        assert vllm_cfg is not None, "RLTFMedicalEnv requires env_config.vllm to be set"
        return RLTFJudge(vllm_cfg=vllm_cfg, domain="medical", fmt=self.fmt)

    def _rule_score(self, answer: str) -> float:
        from alphaapollo.core.environments.medical_training.verifier import MedicalAnswerVerifier
        v = MedicalAnswerVerifier(fmt=self.fmt, enable_llm_judge=False)
        return v.score(answer, self.ground_truth)

    def _parse_tool_calls(self, raw: str) -> List[Tuple[str, str]]:
        """Parse the first medical tool call found in model output."""
        for tool_name, pattern in _MEDICAL_TOOL_PATTERNS:
            if f"<{tool_name}>" in raw and f"</{tool_name}>" in raw:
                match = re.search(pattern, raw, re.DOTALL)
                if match:
                    return [(tool_name, match.group(1).strip())]
        return []

    def _call_tool(self, tool_name: str, tool_input: str) -> str:
        """Execute a medical tool and return response wrapped in <tool_response>."""
        tool_output = super()._execute_tool(
            _MEDICAL_TOOL_GROUP_NAME, tool_name, {"query": tool_input}
        )
        text_result = tool_output.get("text_result", "") if isinstance(tool_output, dict) else str(tool_output)
        return "\n<tool_response>" + text_result + "</tool_response>\n"
