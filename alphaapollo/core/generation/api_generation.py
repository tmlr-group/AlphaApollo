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

"""API-based generation test runner for all AlphaApollo environments.

Runs multi-turn inference using an OpenAI-compatible API endpoint instead of
local vLLM rollout. Works with ALL environments registered in make_envs():
  - informal_math_training / informal_math_evolving
  - cli_sandbox / terminalbench / pinchbench

No GPU or Ray required — purely CPU + API calls.

Usage:
    python -m alphaapollo.core.generation.api_generation \
        --config examples/configs/generation_api.yaml

    # Override env and API endpoint:
    python -m alphaapollo.core.generation.api_generation \
        --config examples/configs/generation_api.yaml \
        --env-name cli_sandbox \
        --base-url https://api.openai.com/v1 \
        --api-key sk-xxx \
        --model gpt-4.1-mini
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from omegaconf import OmegaConf, DictConfig

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alphaapollo.common.generation import (  # noqa: E402 - path bootstrap above
    GenerationRequest,
    OpenAICompatibleBackend,
    SamplingOptions,
)

logger = logging.getLogger(__name__)


class APIAgent:
    """Lightweight LLM agent using OpenAI-compatible API.

    Mirrors the pattern from evolving/utils/agent.py but generalized
    for all environment types.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        model_name: str = "qwen2.5-7b-instruct",
        temperature: float = 0.4,
        max_tokens: int = 4096,
        system_prompt: Optional[str] = None,
    ) -> None:
        try:
            self._backend = OpenAICompatibleBackend(
                api_key=api_key,
                base_url=base_url,
            )
        except ImportError as exc:
            raise ImportError("openai package required: pip install openai") from exc
        # Preserve the public attribute used by legacy callers.
        self.client = self._backend.client
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt

    def get_action(self, observation: str) -> str:
        """Call LLM API with observation, return action text."""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": observation})

        response = self._backend.generate(
            GenerationRequest(
                model=self.model_name,
                messages=messages,
                sampling=SamplingOptions(
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    n=1,
                ),
            )
        )

        # Handle reasoning models (e.g., o1, deepseek-r1)
        reasoning_text = ""
        candidate = response.first
        if candidate.reasoning_content:
            reasoning_text = "<think>\n" + candidate.reasoning_content + "\n</think>\n"

        return reasoning_text + candidate.content


def load_config(config_path: str, cli_overrides: Optional[Dict[str, Any]] = None) -> DictConfig:
    """Load YAML config and apply CLI overrides."""
    if not os.path.isabs(config_path):
        config_path = str(PROJECT_ROOT / config_path)
    cfg = OmegaConf.load(config_path)

    # Apply CLI overrides
    if cli_overrides:
        for key, value in cli_overrides.items():
            OmegaConf.update(cfg, key, value)

    return cfg


def build_env_config(cfg: DictConfig) -> DictConfig:
    """Build a config object compatible with make_envs().

    make_envs() expects config.env.env_name, config.env.seed, config.env.max_steps,
    config.env.rollout.n, config.env.resources_per_worker, config.data.train_batch_size,
    config.data.val_batch_size, plus env-specific sub-configs.
    """
    env_cfg = cfg.get("env", {})
    data_cfg = cfg.get("data", {})

    # Build the nested config that make_envs() expects
    full_config = OmegaConf.create({
        "env": OmegaConf.to_container(env_cfg, resolve=True),
        "data": {
            "train_batch_size": data_cfg.get("batch_size", 1),
            "val_batch_size": data_cfg.get("batch_size", 1),
        },
    })

    # Ensure required env fields
    if "rollout" not in full_config.env:
        full_config.env.rollout = {"n": 1}
    if "resources_per_worker" not in full_config.env:
        full_config.env.resources_per_worker = {"num_cpus": 0.5}

    return full_config


def run_generation(
    cfg: DictConfig,
    agent: APIAgent,
) -> Dict[str, Any]:
    """Run API-based generation test across all tasks.

    Returns dict with per-task results and aggregate metrics.
    """
    from alphaapollo.core.environments import make_envs
    from alphaapollo.core.environments.base import EnvironmentManagerBase, to_numpy

    env_config = build_env_config(cfg)
    env_name = env_config.env.env_name
    max_steps = env_config.env.get("max_steps", 4)
    batch_size = cfg.data.get("batch_size", 1)

    logger.info("Creating environments: %s (batch_size=%d, max_steps=%d)", env_name, batch_size, max_steps)

    # Create validation envs only (no training needed)
    _, val_envs = make_envs(env_config)

    # Load task data
    data_path = cfg.data.get("path", None)
    if data_path is None:
        logger.warning("No data.path specified — using dummy task data")
        tasks = [{"question": "Solve: 2+2", "ground_truth": "4", "data_source": env_name}]
    else:
        import pandas as pd
        if data_path.endswith(".parquet"):
            df = pd.read_parquet(data_path)
        elif data_path.endswith(".jsonl") or data_path.endswith(".json"):
            df = pd.read_json(data_path, lines=data_path.endswith(".jsonl"))
        else:
            raise ValueError(f"Unsupported data format: {data_path}")
        tasks = df.to_dict(orient="records")

    logger.info("Loaded %d tasks", len(tasks))

    # Run inference
    results = []
    total_solved = 0
    total_tasks = 0

    # Process in batches
    for batch_start in range(0, len(tasks), batch_size):
        batch_tasks = tasks[batch_start:batch_start + batch_size]
        batch_kwargs = []
        for task in batch_tasks:
            kw = dict(task)
            if "question" not in kw:
                # Try common field names
                kw["question"] = kw.get("prompt", kw.get("problem_statement", kw.get("instruction", "")))
            kw.setdefault("data_source", env_name)
            batch_kwargs.append(kw)

        # Reset environments
        observations, infos = val_envs.reset(batch_kwargs)

        # Multi-turn loop
        trajectories = [[] for _ in range(len(batch_tasks))]
        dones_mask = [False] * len(batch_tasks)

        for step in range(max_steps):
            # Build text observations
            text_obs = observations["text"]

            # Get actions from API for non-done envs
            actions = []
            for i, obs in enumerate(text_obs):
                if dones_mask[i]:
                    actions.append("")  # Placeholder for done envs
                else:
                    try:
                        action = agent.get_action(obs)
                        actions.append(action)
                    except Exception as e:
                        logger.error("API call failed for task %d step %d: %s", batch_start + i, step, e)
                        actions.append("")

            # Step environment
            next_observations, rewards, dones, step_infos = val_envs.step(actions)

            # Record trajectories
            for i in range(len(batch_tasks)):
                if not dones_mask[i]:
                    trajectories[i].append({
                        "step": step,
                        "action": actions[i][:500],  # Truncate for storage
                        "reward": float(rewards[i]) if isinstance(rewards[i], (int, float, np.floating)) else float(rewards[i].item()) if hasattr(rewards[i], 'item') else 0.0,
                        "done": bool(dones[i]) if isinstance(dones[i], (bool, np.bool_)) else bool(dones[i].item()) if hasattr(dones[i], 'item') else False,
                    })

                # Update done mask
                done_val = dones[i]
                if isinstance(done_val, np.ndarray):
                    done_val = done_val.item()
                if done_val:
                    dones_mask[i] = True

            observations = next_observations

            # Early stop if all done
            if all(dones_mask):
                break

        # Evaluate success
        for i, task in enumerate(batch_tasks):
            # Check if solved from last step info
            solved = False
            if trajectories[i]:
                last_reward = trajectories[i][-1]["reward"]
                solved = last_reward > 0.0

            task_id = task.get("task_id", task.get("instance_id", f"task_{batch_start + i}"))
            result = {
                "task_id": task_id,
                "solved": solved,
                "steps": len(trajectories[i]),
                "trajectory": trajectories[i],
            }
            results.append(result)
            total_tasks += 1
            if solved:
                total_solved += 1

        logger.info("Batch %d-%d: %d/%d solved", batch_start, batch_start + len(batch_tasks),
                     sum(1 for r in results[batch_start:] if r["solved"]), len(batch_tasks))

    # Compute metrics
    pass_at_1 = total_solved / total_tasks if total_tasks > 0 else 0.0
    avg_steps = np.mean([r["steps"] for r in results]) if results else 0.0

    metrics = {
        "pass@1": pass_at_1,
        "total_tasks": total_tasks,
        "total_solved": total_solved,
        "avg_steps": float(avg_steps),
        "env_name": env_name,
        "model_name": agent.model_name,
    }

    return {"results": results, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description="API-based generation test for AlphaApollo environments")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--env-name", type=str, default=None, help="Override env.env_name")
    parser.add_argument("--base-url", type=str, default=None, help="Override llm.base_url")
    parser.add_argument("--api-key", type=str, default=None, help="Override llm.api_key")
    parser.add_argument("--model", type=str, default=None, help="Override llm.model_name")
    parser.add_argument("--max-steps", type=int, default=None, help="Override env.max_steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override data.batch_size")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path (default: results_{env_name}.json)")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Load config
    cfg = load_config(args.config)

    # Apply CLI overrides
    if args.env_name:
        OmegaConf.update(cfg, "env.env_name", args.env_name)
    if args.base_url:
        OmegaConf.update(cfg, "llm.base_url", args.base_url)
    if args.api_key:
        OmegaConf.update(cfg, "llm.api_key", args.api_key)
    if args.model:
        OmegaConf.update(cfg, "llm.model_name", args.model)
    if args.max_steps:
        OmegaConf.update(cfg, "env.max_steps", args.max_steps)
    if args.batch_size:
        OmegaConf.update(cfg, "data.batch_size", args.batch_size)

    # Create agent
    llm_cfg = cfg.get("llm", {})
    agent = APIAgent(
        base_url=llm_cfg.get("base_url", "http://localhost:8000/v1"),
        api_key=llm_cfg.get("api_key", os.environ.get("OPENAI_API_KEY", "EMPTY")),
        model_name=llm_cfg.get("model_name", "qwen2.5-7b-instruct"),
        temperature=llm_cfg.get("temperature", 0.4),
        max_tokens=llm_cfg.get("max_tokens", 4096),
        system_prompt=llm_cfg.get("system_prompt", None) or None,
    )

    env_name = cfg.env.env_name
    logger.info("Starting API generation test: env=%s model=%s endpoint=%s",
                env_name, agent.model_name, llm_cfg.get("base_url"))

    start_time = time.time()
    output = run_generation(cfg, agent)
    elapsed = time.time() - start_time

    metrics = output["metrics"]

    # Print results
    print("\n" + "=" * 70)
    print("API Generation Test Results")
    print("=" * 70)
    print(f"  Environment:  {metrics['env_name']}")
    print(f"  Model:        {metrics['model_name']}")
    print(f"  Tasks:        {metrics['total_tasks']}")
    print(f"  Solved:       {metrics['total_solved']}")
    print(f"  pass@1:       {metrics['pass@1']:.4f}")
    print(f"  Avg steps:    {metrics['avg_steps']:.1f}")
    print(f"  Time:         {elapsed:.1f}s")
    print("=" * 70)

    # Save results
    output_path = args.output or f"results_{env_name}.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
