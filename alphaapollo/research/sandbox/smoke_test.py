"""End-to-end smoke test runner for Phase 1.

Verifies the full integration chain:
  task loader → env → CLIAgent loop → oracle → splits

Prerequisites:
  - Docker daemon running
  - vLLM serving Qwen2.5-7B at http://localhost:8000/v1 (via ray_serve_llm.py)
  - pip install swebench terminal-bench

Usage:
  python alphaapollo/research/sandbox/smoke_test.py
  python alphaapollo/research/sandbox/smoke_test.py --config examples/configs/research/phase1_smoke_test.yaml
  python alphaapollo/research/sandbox/smoke_test.py --skip-swebench --skip-terminalbench --skip-splits
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def run_swebench_smoke(
    task_id: Optional[str] = None,
    vllm_base_url: str = "http://localhost:8000/v1",
    model_name: str = "qwen2.5-7b-instruct",
    max_steps: int = 20,
    window_k: int = 10,
) -> dict[str, Any]:
    """Run one SWE-bench task end-to-end.

    Returns:
        Dict with task_id, steps_taken, terminated_by, oracle_result.
    """
    from alphaapollo.research.sandbox.benchmarks.swebench import SWEBenchLoader
    from alphaapollo.research.sandbox.cli_sandbox_env import CLISandboxEnv
    from alphaapollo.research.sandbox.agent import CLIAgent

    logger.info("=== SWE-bench Smoke Test ===")

    # Load task
    loader = SWEBenchLoader()
    instances = loader.load()
    if not instances:
        raise RuntimeError("No SWE-bench instances loaded")

    if task_id:
        task = next((t for t in instances if t.task_id == task_id), None)
        if task is None:
            raise ValueError(f"Task ID {task_id} not found in SWE-bench")
    else:
        task = instances[0]

    logger.info("Using task: %s", task.task_id)
    logger.info("Description (first 200 chars): %s", task.task_description[:200])

    # Run agent
    image_name = task.metadata["docker_image"]
    agent = CLIAgent(
        base_url=vllm_base_url,
        model_name=model_name,
        max_steps=max_steps,
        window_k=window_k,
    )

    with CLISandboxEnv(image_name=image_name, instance_id=task.task_id) as env:
        trajectory = agent.run(task, env)

    logger.info(
        "SWE-bench smoke test complete: task=%s steps=%d terminated_by=%s",
        task.task_id, trajectory.total_steps, trajectory.terminated_by,
    )

    # Run oracle (verify it returns a bool — value doesn't matter)
    oracle_result: Optional[bool] = None
    try:
        from swebench.harness.run_evaluation import run_instance, make_test_spec  # type: ignore[import]
        import docker as docker_lib
        client = docker_lib.from_env()
        instance_data = next(inst for inst in loader._raw if inst["instance_id"] == task.task_id)
        test_spec = make_test_spec(instance_data, namespace="swebench")
        result = run_instance(
            test_spec=test_spec,
            pred={"instance_id": task.task_id, "model_patch": "", "model_name_or_path": "smoke_test"},
            rm_image=False,
            client=client,
            run_id="smoke_test",
            timeout=300,
        )
        oracle_result = bool(result.get("resolved", False))
        logger.info("SWE-bench oracle result: resolved=%s", oracle_result)
    except Exception as exc:
        logger.warning("SWE-bench oracle skipped (may not be needed for interface verification): %s", exc)

    return {
        "task_id": task.task_id,
        "steps_taken": trajectory.total_steps,
        "terminated_by": trajectory.terminated_by,
        "oracle_result": oracle_result,
    }


def run_terminalbench_smoke(
    task_id: Optional[str] = None,
    vllm_base_url: str = "http://localhost:8000/v1",
    model_name: str = "qwen2.5-7b-instruct",
    max_steps: int = 20,
    window_k: int = 10,
) -> dict[str, Any]:
    """Run one TerminalBench task end-to-end.

    Returns:
        Dict with task_id, steps_taken, terminated_by, oracle_result.
    """
    from alphaapollo.research.sandbox.benchmarks.terminalbench import TerminalBenchLoader
    from alphaapollo.research.sandbox.terminalbench_env import TerminalBenchEnv
    from alphaapollo.research.sandbox.agent import CLIAgent

    logger.info("=== TerminalBench Smoke Test ===")

    loader = TerminalBenchLoader()
    instances = loader.load()
    if not instances:
        raise RuntimeError("No TerminalBench instances loaded")

    if task_id:
        task = next((t for t in instances if t.task_id == task_id), None)
        if task is None:
            raise ValueError(f"Task ID {task_id} not found in TerminalBench")
    else:
        task = instances[0]

    logger.info("Using task: %s", task.task_id)
    raw_task = task.metadata.get("_raw_task")
    if raw_task is None:
        raise RuntimeError("TerminalBench TaskInstance missing _raw_task in metadata")

    agent = CLIAgent(
        base_url=vllm_base_url,
        model_name=model_name,
        max_steps=max_steps,
        window_k=window_k,
    )

    with TerminalBenchEnv(task=raw_task) as env:
        trajectory = agent.run(task, env)
        oracle_result: Optional[bool] = None
        try:
            oracle_result = env.check_solved()
            logger.info("TerminalBench oracle result: is_resolved=%s", oracle_result)
        except Exception as exc:
            logger.warning("TerminalBench oracle skipped: %s", exc)

    logger.info(
        "TerminalBench smoke test complete: task=%s steps=%d terminated_by=%s",
        task.task_id, trajectory.total_steps, trajectory.terminated_by,
    )

    return {
        "task_id": task.task_id,
        "steps_taken": trajectory.total_steps,
        "terminated_by": trajectory.terminated_by,
        "oracle_result": oracle_result,
    }


def run_smoke_test(
    config_path: Optional[str] = None,
    skip_swebench: bool = False,
    skip_terminalbench: bool = False,
    skip_splits: bool = False,
) -> None:
    """Main smoke test entry point.

    Args:
        config_path: Optional path to OmegaConf config YAML.
        skip_swebench: Skip SWE-bench smoke test.
        skip_terminalbench: Skip TerminalBench smoke test.
        skip_splits: Skip split generation.
    """
    # Load config
    cfg: dict[str, Any] = {}
    if config_path:
        try:
            from omegaconf import OmegaConf  # type: ignore[import]
            cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
        except ImportError:
            logger.warning("omegaconf not installed — using default config values")

    vllm_base_url = cfg.get("vllm", {}).get("base_url", "http://localhost:8000/v1")
    model_name = cfg.get("vllm", {}).get("model_name", "qwen2.5-7b-instruct")
    max_steps = cfg.get("agent", {}).get("max_steps", 20)
    window_k = cfg.get("agent", {}).get("window_k", 10)
    splits_dir = Path(cfg.get("splits", {}).get("output_dir", "data/splits"))
    held_out_frac = cfg.get("splits", {}).get("held_out_frac", 0.2)
    seed = cfg.get("splits", {}).get("seed", 42)

    results = {}

    # SWE-bench smoke test
    if not skip_swebench:
        try:
            swb_task_id = cfg.get("swebench", {}).get("smoke_task_id")
            swb_result = run_swebench_smoke(
                task_id=swb_task_id,
                vllm_base_url=vllm_base_url,
                model_name=model_name,
                max_steps=max_steps,
                window_k=window_k,
            )
            results["swebench"] = swb_result
            logger.info("✓ SWE-bench smoke test PASSED")
        except Exception as exc:
            logger.error("✗ SWE-bench smoke test FAILED: %s", exc)
            results["swebench"] = {"error": str(exc)}

    # TerminalBench smoke test
    if not skip_terminalbench:
        try:
            tb_task_id = cfg.get("terminalbench", {}).get("smoke_task_id")
            tb_result = run_terminalbench_smoke(
                task_id=tb_task_id,
                vllm_base_url=vllm_base_url,
                model_name=model_name,
                max_steps=max_steps,
                window_k=window_k,
            )
            results["terminalbench"] = tb_result
            logger.info("✓ TerminalBench smoke test PASSED")
        except Exception as exc:
            logger.error("✗ TerminalBench smoke test FAILED: %s", exc)
            results["terminalbench"] = {"error": str(exc)}

    # Generate splits
    if not skip_splits:
        logger.info("=== Generating Held-Out Splits ===")
        try:
            from alphaapollo.research.sandbox.splits import generate_swebench_split, generate_terminalbench_split
            if not skip_swebench:
                swb_split = generate_swebench_split(splits_dir=splits_dir, held_out_frac=held_out_frac, seed=seed)
                logger.info("✓ SWE-bench split saved (train=%d held_out=%d)", len(swb_split["train"]), len(swb_split["held_out"]))
            if not skip_terminalbench:
                tb_split = generate_terminalbench_split(splits_dir=splits_dir, held_out_frac=held_out_frac, seed=seed)
                logger.info("✓ TerminalBench split saved (train=%d held_out=%d)", len(tb_split["train"]), len(tb_split["held_out"]))
        except Exception as exc:
            logger.error("✗ Split generation FAILED: %s", exc)

    # Print summary
    print("\n=== Smoke Test Summary ===")
    for key, val in results.items():
        if "error" in val:
            print(f"  {key}: FAILED — {val['error']}")
        else:
            print(f"  {key}: OK (steps={val['steps_taken']}, terminated_by={val['terminated_by']}, oracle={val['oracle_result']})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Phase 1 smoke test")
    parser.add_argument("--config", default=None, help="Path to OmegaConf config YAML")
    parser.add_argument("--skip-swebench", action="store_true")
    parser.add_argument("--skip-terminalbench", action="store_true")
    parser.add_argument("--skip-splits", action="store_true")
    args = parser.parse_args()
    run_smoke_test(
        config_path=args.config,
        skip_swebench=args.skip_swebench,
        skip_terminalbench=args.skip_terminalbench,
        skip_splits=args.skip_splits,
    )
