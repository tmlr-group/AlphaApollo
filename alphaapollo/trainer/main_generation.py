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

"""N-samples env-driven multi-turn eval entry extending api_generation (WORK-03 / D-03).

Extends ``alphaapollo.core.generation.api_generation`` with two additions:
  1. **n_samples**: repeat each eval task n times so pass@n and avg_solved_per_task
     can be computed (each original task yields n independent trajectories).
  2. **env_kwargs**: a config/CLI block that is merged into every task's reset kwargs
     before ``val_envs.reset(batch_kwargs)`` — lets static overrides (e.g. tool-toggle
     flags, data_source) thread through ``make_envs``/``reset`` uniformly.

No GPU or Ray required — purely CPU + API calls (env-driven multi-turn loop only).
The ``--mock`` flag replaces ``APIAgent`` with a built-in ``_MockAgent`` that needs
neither the ``openai`` package nor a live endpoint, making SC3 fully CPU-verifiable
without any external service.

Usage::

    # Normal run against a real OpenAI-compatible endpoint:
    python -m alphaapollo.trainer.main_generation \\
        --config examples/configs/generation_eval.yaml --n-samples 4

    # GPU-free dependency-free smoke (SC3 / D-06):
    python -m alphaapollo.trainer.main_generation \\
        --config examples/configs/generation_eval.yaml --mock

    # GPU-free n-samples smoke with explicit output path:
    python -m alphaapollo.trainer.main_generation \\
        --config examples/configs/generation_eval.yaml --mock --n-samples 2 \\
        --output /tmp/aa_gen_eval.json

Note
----
Real-endpoint eval and eval-quality/throughput parity vs the fork are deferred to
Phase 7 (GPU End-to-End Regression).  This entry wires + structurally verifies the
n_samples × env_kwargs threading path only (D-06 / SC3).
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

# Reuse helpers from api_generation — do NOT fork / reimplement (D-03).
from alphaapollo.core.generation.api_generation import APIAgent, load_config, build_env_config

# Ensure project root on path (mirrors api_generation.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)


class _MockAgent:
    """Dependency-free mock agent for GPU-free / no-endpoint smoke runs (D-06 / SC3).

    Returns a deterministic placeholder action so the n_samples × env_kwargs threading
    path is exercisable without the ``openai`` package or a live inference endpoint.
    """

    model_name = "mock"

    def get_action(self, observation: str) -> str:  # noqa: ARG002
        """Return a deterministic placeholder answer."""
        return "\\boxed{4}"


def run_n_sample_eval(
    cfg: DictConfig,
    agent: Any,
    n_samples: int = 1,
    env_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run env-driven n-samples multi-turn eval.

    Extends ``api_generation.run_generation`` with:
    - task repetition (each task is evaluated ``n_samples`` independent times), and
    - ``env_kwargs`` merge (a static dict of overrides threaded into every
      ``val_envs.reset()`` call).

    Args:
        cfg: OmegaConf config (loaded via ``load_config``).
        agent: An object with a ``get_action(observation: str) -> str`` method.
            Use ``APIAgent`` for real runs or ``_MockAgent`` for smoke runs.
        n_samples: Number of independent rollout samples per eval task.
        env_kwargs: Optional static overrides merged into each task's reset kwargs.

    Returns:
        Dict with keys ``results`` (per-sample records) and ``metrics`` (aggregate).
    """
    from alphaapollo.core.environments import make_envs

    env_config = build_env_config(cfg)
    env_name = env_config.env.env_name
    max_steps = env_config.env.get("max_steps", 4)
    batch_size = cfg.data.get("batch_size", 1)

    logger.info(
        "Creating environments: %s (batch_size=%d, max_steps=%d, n_samples=%d)",
        env_name,
        batch_size,
        max_steps,
        n_samples,
    )

    # Create validation envs only (env-driven eval uses val_envs)
    _, val_envs = make_envs(env_config)

    # ------------------------------------------------------------------
    # Load task data (same logic as api_generation)
    # ------------------------------------------------------------------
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

    logger.info("Loaded %d tasks; expanding to %d samples (n_samples=%d)", len(tasks), len(tasks) * n_samples, n_samples)

    # ------------------------------------------------------------------
    # n_samples expansion: each original task yields n trajectories.
    # _sample_idx is appended so results are groupable by original task_id.
    # ------------------------------------------------------------------
    expanded = [dict(t, _sample_idx=s) for t in tasks for s in range(n_samples)]

    # ------------------------------------------------------------------
    # Batched multi-turn loop (replicates api_generation.py:203-262)
    # ------------------------------------------------------------------
    results: List[Dict[str, Any]] = []
    total_solved = 0
    total_tasks_expanded = 0

    for batch_start in range(0, len(expanded), batch_size):
        batch_tasks = expanded[batch_start:batch_start + batch_size]
        batch_kwargs = []
        for task in batch_tasks:
            # Build per-env reset kwargs (fill-only semantics for env_kwargs):
            # start from the static env_kwargs defaults, then let per-task / dataset
            # fields take precedence so real per-row data is never silently masked
            # (WR-01). env_kwargs therefore only fills keys the task does not provide
            # (e.g. the built-in dummy task lacks gt_traj/data_source, which the
            # generation_eval.yaml env_kwargs supplies).
            kw = dict(env_kwargs or {})
            kw.update(task)
            # Fill question from common field names (mirrors api_generation)
            if "question" not in kw:
                kw["question"] = kw.get("prompt", kw.get("problem_statement", kw.get("instruction", "")))
            kw.setdefault("data_source", env_name)
            batch_kwargs.append(kw)

        # Reset environments with per-task kwargs
        observations, infos = val_envs.reset(batch_kwargs)

        # Multi-turn loop with done-mask early-stop
        trajectories = [[] for _ in range(len(batch_tasks))]
        dones_mask = [False] * len(batch_tasks)

        for step in range(max_steps):
            text_obs = observations["text"]

            # Get actions for non-done environments
            actions = []
            for i, obs in enumerate(text_obs):
                if dones_mask[i]:
                    actions.append("")  # placeholder for already-done envs
                else:
                    try:
                        action = agent.get_action(obs)
                        actions.append(action)
                    except Exception as exc:  # noqa: BLE001
                        logger.error("API call failed for task %d step %d: %s", batch_start + i, step, exc)
                        actions.append("")

            # Step all environments
            next_observations, rewards, dones, step_infos = val_envs.step(actions)

            # Record trajectory steps
            for i in range(len(batch_tasks)):
                if not dones_mask[i]:
                    trajectories[i].append({
                        "step": step,
                        "action": actions[i][:500],  # truncate for storage
                        "reward": float(rewards[i]) if isinstance(rewards[i], (int, float, np.floating)) else float(rewards[i].item()) if hasattr(rewards[i], "item") else 0.0,
                        "done": bool(dones[i]) if isinstance(dones[i], (bool, np.bool_)) else bool(dones[i].item()) if hasattr(dones[i], "item") else False,
                    })

                # Update done mask
                done_val = dones[i]
                if isinstance(done_val, np.ndarray):
                    done_val = done_val.item()
                if done_val:
                    dones_mask[i] = True

            observations = next_observations

            if all(dones_mask):
                break

        # Collect per-sample results
        for i, task in enumerate(batch_tasks):
            solved = False
            if trajectories[i]:
                last_reward = trajectories[i][-1]["reward"]
                solved = last_reward > 0.0  # matches api_generation semantics exactly

            # Compute the original task ordinal: global expanded index / n_samples.
            # (batch_start + i) is the global index in the expanded list.
            global_expanded_idx = batch_start + i
            original_task_ordinal = global_expanded_idx // n_samples
            # group_key is guaranteed unique per original task (contiguous expansion
            # at line ~154). The dataset task_id/instance_id may be non-unique or
            # missing, so it is kept only as a display label, NOT as the grouping
            # key, to keep pass@n denominators correct (WR-02).
            group_key = original_task_ordinal
            display_id = task.get("task_id", task.get("instance_id", f"task_{original_task_ordinal}"))
            sample_idx = task.get("_sample_idx", 0)
            result = {
                "task_id": display_id,
                "group_key": group_key,
                "sample_idx": sample_idx,
                "solved": solved,
                "steps": len(trajectories[i]),
                "trajectory": trajectories[i],
            }
            results.append(result)
            total_tasks_expanded += 1
            if solved:
                total_solved += 1

        logger.info(
            "Batch %d-%d: %d/%d solved",
            batch_start,
            batch_start + len(batch_tasks),
            sum(1 for r in results[len(results) - len(batch_tasks):] if r["solved"]),
            len(batch_tasks),
        )

    # ------------------------------------------------------------------
    # Per-sample aggregation: group by (task_id) across n_samples
    # ------------------------------------------------------------------
    # pass@1 = fraction of expanded samples that are solved
    pass_at_1 = total_solved / total_tasks_expanded if total_tasks_expanded > 0 else 0.0

    # pass@n = fraction of original tasks where ANY sample solved.
    # Aggregate on the guaranteed-unique group_key, not the (possibly non-unique
    # or missing) dataset task_id, so denominators/numerators stay consistent (WR-02).
    task_solved_any: Dict[int, bool] = defaultdict(bool)
    task_solved_counts: Dict[int, int] = defaultdict(int)
    for r in results:
        gkey = r["group_key"]
        task_solved_any[gkey] = task_solved_any[gkey] or r["solved"]
        task_solved_counts[gkey] += int(r["solved"])

    n_original_tasks = len(tasks)
    tasks_with_any_solved = sum(1 for v in task_solved_any.values() if v)
    pass_at_n = tasks_with_any_solved / n_original_tasks if n_original_tasks > 0 else 0.0
    avg_solved_per_task = (
        sum(task_solved_counts.values()) / n_original_tasks if n_original_tasks > 0 else 0.0
    )

    avg_steps = np.mean([r["steps"] for r in results]) if results else 0.0

    metrics = {
        "pass@1": pass_at_1,
        f"pass@{n_samples}": pass_at_n,
        "avg_solved_per_task": avg_solved_per_task,
        "n_samples": n_samples,
        "total_tasks": n_original_tasks,
        "total_expanded": total_tasks_expanded,
        "total_solved": total_solved,
        "avg_steps": float(avg_steps),
        "env_name": env_name,
        "model_name": agent.model_name,
    }

    return {"results": results, "metrics": metrics}


def main() -> None:
    """CLI entry for n-samples env-driven multi-turn eval (WORK-03 / D-03).

    Mirrors ``api_generation.main()`` and adds ``--n-samples`` and ``--mock``.
    """
    parser = argparse.ArgumentParser(
        description="N-samples env-driven multi-turn eval for AlphaApollo environments"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--env-name", type=str, default=None, help="Override env.env_name")
    parser.add_argument("--base-url", type=str, default=None, help="Override llm.base_url")
    parser.add_argument("--api-key", type=str, default=None, help="Override llm.api_key")
    parser.add_argument("--model", type=str, default=None, help="Override llm.model_name")
    parser.add_argument("--max-steps", type=int, default=None, help="Override env.max_steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override data.batch_size")
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSON path (default: results_{env_name}_n{n_samples}.json)"
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    # New flags relative to api_generation
    parser.add_argument(
        "--n-samples", type=int, default=None,
        help="Number of independent samples per eval task (overrides eval.n_samples in config)"
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="Use built-in _MockAgent — runs without openai package or live endpoint (GPU-free smoke)"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Load config (reuse load_config from api_generation — do NOT reimplement)
    cfg = load_config(args.config)

    # Apply CLI overrides (same pattern as api_generation.main)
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

    # Resolve n_samples: CLI wins over config
    n_samples = args.n_samples
    if n_samples is None:
        n_samples = int(OmegaConf.select(cfg, "eval.n_samples", default=1))
    if n_samples < 1:
        raise ValueError(f"--n-samples must be >= 1, got {n_samples}")

    # Read optional env_kwargs block from config (OmegaConf → plain dict)
    raw_env_kwargs = OmegaConf.select(cfg, "env_kwargs", default=None)
    env_kwargs: Optional[Dict[str, Any]] = (
        OmegaConf.to_container(raw_env_kwargs, resolve=True) if raw_env_kwargs is not None else None
    )

    # Build agent: _MockAgent for --mock (no openai/endpoint needed), else real APIAgent
    if args.mock:
        agent: Any = _MockAgent()
        logger.info("Using _MockAgent (GPU-free / no-endpoint smoke run)")
    else:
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
    logger.info(
        "Starting n-samples eval: env=%s model=%s n_samples=%d env_kwargs=%s",
        env_name,
        agent.model_name,
        n_samples,
        env_kwargs,
    )

    start_time = time.time()
    output = run_n_sample_eval(cfg, agent, n_samples=n_samples, env_kwargs=env_kwargs)
    elapsed = time.time() - start_time

    metrics = output["metrics"]

    # Print results summary
    print("\n" + "=" * 70)
    print("N-Samples Eval Results")
    print("=" * 70)
    print(f"  Environment:         {metrics['env_name']}")
    print(f"  Model:               {metrics['model_name']}")
    print(f"  Tasks (original):    {metrics['total_tasks']}")
    print(f"  n_samples:           {metrics['n_samples']}")
    print(f"  Total expanded:      {metrics['total_expanded']}")
    print(f"  Total solved:        {metrics['total_solved']}")
    print(f"  pass@1:              {metrics['pass@1']:.4f}")
    print(f"  pass@{n_samples}:              {metrics[f'pass@{n_samples}']:.4f}")
    print(f"  avg_solved_per_task: {metrics['avg_solved_per_task']:.4f}")
    print(f"  Avg steps:           {metrics['avg_steps']:.1f}")
    print(f"  Time:                {elapsed:.1f}s")
    print("=" * 70)

    # Save results as JSON
    output_path = args.output or f"results_{env_name}_n{n_samples}.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
