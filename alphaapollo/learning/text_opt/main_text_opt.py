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

"""Unified entry for text_opt (F3): one command runs a text optimization.

    python -m alphaapollo.learning.text_opt.main_text_opt --config <cfg.yaml>

All AA-custom knobs live under ``alphaapollo.learning.text_opt.*`` (the package
runs outside verl, so the namespace follows the package path, not codapo's flat
``alphaapollo.codapo.*``). Heavy imports (optimizers, openai) are deferred into
``main_entry`` so ``--help`` and config-resolve stay import-light.

``optimizer`` selects an official TextGrad, GEPA, or SkillOpt adapter. All
three share the same task/reflection model, fitness, budget, and result seams.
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


def _normalize_row(row: Any, index: int) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ValueError(f"data row {index} must be an object, got {type(row)}")
    normalized = dict(row)
    if "gold" not in normalized and "answer" in normalized:
        normalized["gold"] = normalized["answer"]
    for field in ("problem", "gold"):
        if field not in normalized:
            raise ValueError(f"data row {index} is missing required field '{field}'")
    return normalized


def _load_split(spec: Any, *, base_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load jsonl/inline rows, optionally slice, and normalize AIME fields."""
    slice_start: int | None = None
    slice_stop: int | None = None
    if isinstance(spec, dict):
        if "path" not in spec:
            raise ValueError("data split object is missing required field 'path'")
        unknown = set(spec) - {"path", "start", "stop"}
        if unknown:
            raise ValueError(f"unknown data split fields: {sorted(unknown)}")
        slice_start = spec.get("start")
        slice_stop = spec.get("stop")
        spec = spec["path"]

    if isinstance(spec, str):
        path = Path(spec)
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        with path.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    elif isinstance(spec, list):
        rows = spec
    else:
        raise ValueError(f"data split must be a jsonl path, path/slice object, or list, got {type(spec)}")

    if slice_start is not None or slice_stop is not None:
        start = 0 if slice_start is None else slice_start
        stop = len(rows) if slice_stop is None else slice_stop
        if not isinstance(start, int) or not isinstance(stop, int):
            raise ValueError("data split start/stop must be integers")
        if start < 0 or stop < start or stop > len(rows):
            raise ValueError(f"invalid data split range [{start}, {stop}) for {len(rows)} rows")
        rows = rows[start:stop]
    return [_normalize_row(row, index) for index, row in enumerate(rows)]


def _resolve_seed_text(cfg: dict[str, Any]) -> tuple[str, str]:
    seed_text = cfg.get("seed_text")
    seed_preset = cfg.get("seed_preset")
    if seed_text is not None and seed_preset is not None:
        raise ValueError("configure only one of seed_text or seed_preset")
    if seed_text is not None:
        if not isinstance(seed_text, str) or not seed_text.strip():
            raise ValueError("seed_text must be a non-empty string")
        return seed_text, "inline"
    if seed_preset == "alphaapollo_solver":
        from alphaapollo.session.workspace import default_solver_system_prompt

        return default_solver_system_prompt(), "alphaapollo_solver"
    if seed_preset is None:
        raise ValueError("config requires seed_text or seed_preset")
    raise ValueError(f"unknown seed_preset '{seed_preset}'")


def main_entry(config_path: str) -> dict[str, Any]:
    import time

    import yaml

    from alphaapollo.learning.text_opt.budget import Budget
    from alphaapollo.learning.text_opt.fitness import aime_score_fn
    from alphaapollo.reasoning.session_llm import OpenAISessionLLM

    config_file = Path(config_path).resolve()
    with config_file.open(encoding="utf-8") as fh:
        root = yaml.safe_load(fh)
    if not isinstance(root, dict):
        raise ValueError("config root must be a mapping")
    cfg = _cfg(root)

    optimizer_name = cfg.get("optimizer", "textgrad")
    budget = Budget.from_config(cfg.get("budget"))
    seed_text, seed_source = _resolve_seed_text(cfg)

    data = cfg["data"]
    trainset = _load_split(data["train"], base_dir=config_file.parent)
    valset = _load_split(data["val"], base_dir=config_file.parent)

    if optimizer_name == "textgrad":
        try:
            from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text
        except ModuleNotFoundError as exc:
            if exc.name != "textgrad":
                raise
            raise ImportError(
                "TextGrad optimizer requires the text-opt-textgrad extra: "
                "pip install -e '.[text-opt-textgrad]'"
            ) from exc
    elif optimizer_name == "gepa":
        from alphaapollo.learning.text_opt.optimizers.gepa import optimize_text
    elif optimizer_name == "skillopt":
        from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text
    else:
        raise ValueError(f"unknown optimizer '{optimizer_name}'")

    ep = cfg["endpoint"]

    def _build_llm(spec: dict[str, Any]) -> OpenAISessionLLM:
        return OpenAISessionLLM(
            model=spec["model"],
            base_url=spec["base_url"],
            api_key=spec.get("api_key", "EMPTY"),
            temperature=spec.get("temperature", 0.0),
            max_tokens=budget.max_tokens,
            enable_thinking=spec.get("enable_thinking", False),
            presence_penalty=spec.get("presence_penalty", 0.0),
            request_timeout_s=spec.get("request_timeout_s", 300.0),
        )

    reflection_ep = cfg.get("reflection_endpoint") or ep
    task_llm = _build_llm(ep)
    reflection_llm = _build_llm(reflection_ep)

    started = time.time()
    best_text, extras = optimize_text(
        seed_text=seed_text,
        trainset=trainset,
        valset=valset,
        task_llm=task_llm,
        reflection_llm=reflection_llm,
        score_fn=aime_score_fn,
        budget=budget,
        steps=cfg.get("steps", 4),
        batch_size=cfg.get("batch_size", 3),
        optimizer_config=cfg.get("optimizer_config"),
    )
    return {
        "optimizer": optimizer_name,
        "model": ep["model"],
        "model_source": ep.get("model_source"),
        "server_implementation": ep.get("server_implementation"),
        "temperature": ep.get("temperature", 0.0),
        "enable_thinking": ep.get("enable_thinking", False),
        "presence_penalty": ep.get("presence_penalty", 0.0),
        "request_timeout_s": ep.get("request_timeout_s", 300.0),
        "reflection_model": reflection_ep["model"],
        "reflection_temperature": reflection_ep.get("temperature", 0.0),
        "reflection_enable_thinking": reflection_ep.get("enable_thinking", False),
        "reflection_presence_penalty": reflection_ep.get("presence_penalty", 0.0),
        "reflection_request_timeout_s": reflection_ep.get(
            "request_timeout_s",
            300.0,
        ),
        "seed_source": seed_source,
        "seed_text": seed_text,
        "best_text": best_text,
        "n_train": len(trainset),
        "n_val": len(valset),
        "budget": budget.__dict__,
        "wall_time_s": round(time.time() - started, 1),
        **extras,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="unified text_opt entry")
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
