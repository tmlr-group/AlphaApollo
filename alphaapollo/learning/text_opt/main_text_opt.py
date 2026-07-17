# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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

"""Unified entry for text_opt (F3): one command runs a Stage-1 optimization.

    python -m alphaapollo.learning.text_opt.main_text_opt --config <cfg.yaml>

All AA-custom knobs live under ``alphaapollo.learning.text_opt.*`` (the package
runs outside verl, so the namespace follows the package path, not codapo's flat
``alphaapollo.codapo.*``). Heavy imports (optimizers, openai) are deferred into
``main_entry`` so ``--help`` and config-resolve stay import-light.

Stage 1 dispatches ``optimizer: textgrad`` only; ``gepa`` / ``skillopt`` are
Stage 2 and raise until their adapters land.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _cfg(root: dict[str, Any]) -> dict[str, Any]:
    node = root
    for key in ("alphaapollo", "learning", "text_opt"):
        node = node.get(key, {})
    if not node:
        raise ValueError("config has no alphaapollo.learning.text_opt.* block")
    return node


def _load_split(spec: Any) -> list[dict[str, Any]]:
    """A split is either a jsonl path or an inline list of {problem, gold}."""
    if isinstance(spec, str):
        with open(spec, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    if isinstance(spec, list):
        return list(spec)
    raise ValueError(f"data split must be a jsonl path or a list, got {type(spec)}")


def main_entry(config_path: str) -> dict[str, Any]:
    import time

    import yaml

    from alphaapollo.learning.text_opt.budget import Budget
    from alphaapollo.learning.text_opt.fitness import aime_score_fn
    from alphaapollo.reasoning.session_llm import OpenAISessionLLM

    with open(config_path, encoding="utf-8") as fh:
        root = yaml.safe_load(fh)
    cfg = _cfg(root)

    optimizer_name = cfg.get("optimizer", "textgrad")
    budget = Budget.from_config(cfg.get("budget"))

    ep = cfg["endpoint"]

    def _build_llm(spec: dict[str, Any]) -> OpenAISessionLLM:
        return OpenAISessionLLM(
            model=spec["model"],
            base_url=spec["base_url"],
            api_key=spec.get("api_key", "EMPTY"),
            temperature=spec.get("temperature", 0.7),
            max_tokens=budget.max_tokens,
            enable_thinking=spec.get("enable_thinking", False),
        )

    task_llm = _build_llm(ep)
    reflection_llm = _build_llm(cfg.get("reflection_endpoint") or ep)

    data = cfg["data"]
    trainset = _load_split(data["train"])
    valset = _load_split(data["val"])

    if optimizer_name == "textgrad":
        from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text
    elif optimizer_name in ("gepa", "skillopt"):
        raise NotImplementedError(f"optimizer '{optimizer_name}' is Stage 2 (deferred)")
    else:
        raise ValueError(f"unknown optimizer '{optimizer_name}'")

    started = time.time()
    best_text, extras = optimize_text(
        seed_text=cfg["seed_text"],
        trainset=trainset,
        valset=valset,
        task_llm=task_llm,
        reflection_llm=reflection_llm,
        score_fn=aime_score_fn,
        budget=budget,
        steps=cfg.get("steps", 4),
    )
    return {
        "optimizer": optimizer_name,
        "model": ep["model"],
        "seed_text": cfg["seed_text"],
        "best_text": best_text,
        "n_train": len(trainset),
        "n_val": len(valset),
        "budget": budget.__dict__,
        "wall_time_s": round(time.time() - started, 1),
        **extras,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="text_opt Stage-1 entry")
    parser.add_argument("--config", required=True, help="path to a text_opt yaml config")
    parser.add_argument("--out", default=None, help="write the result JSON here")
    args = parser.parse_args()

    result = main_entry(args.config)
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
