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

"""Learning-owned configuration and dispatch for text optimization.

Runtime sampling, trajectory persistence, and dataset scoring are injected by
the product-neutral ``alphaapollo.workflows.text_opt`` composition root. This
keeps Learning independent from Reasoning while all three optimizers continue to
use their official package APIs.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from alphaapollo.learning.text_opt.fitness import ScoreFn
from alphaapollo.learning.text_opt.sampling import MessageLLM, TaskSampler

SeedPresetResolver = Callable[[str], str | None]

_CONFIG_FIELDS = {
    "optimizer",
    "optimizer_config",
    "steps",
    "batch_size",
    "seed_text",
    "seed_preset",
    "endpoint",
    "reflection_endpoint",
    "budget",
    "data",
}


def _cfg(root: dict[str, Any]) -> dict[str, Any]:
    node = root
    for key in ("alphaapollo", "learning", "text_opt"):
        if not isinstance(node, dict):
            raise ValueError("config has no alphaapollo.learning.text_opt.* block")
        node = node.get(key, {})
    if not isinstance(node, dict) or not node:
        raise ValueError("config has no alphaapollo.learning.text_opt.* block")
    unknown = set(node) - _CONFIG_FIELDS
    if unknown:
        raise ValueError(f"unknown text_opt config fields: {sorted(unknown)}")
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
    """Load JSONL or inline rows, optionally slice, and normalize AIME fields."""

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
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    elif isinstance(spec, list):
        rows = spec
    else:
        raise ValueError(
            f"data split must be a JSONL path, path/slice object, or list, got {type(spec)}"
        )

    if slice_start is not None or slice_stop is not None:
        start = 0 if slice_start is None else slice_start
        stop = len(rows) if slice_stop is None else slice_stop
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(stop, bool)
            or not isinstance(stop, int)
        ):
            raise ValueError("data split start/stop must be integers")
        if start < 0 or stop < start or stop > len(rows):
            raise ValueError(f"invalid data split range [{start}, {stop}) for {len(rows)} rows")
        rows = rows[start:stop]
    return [_normalize_row(row, index) for index, row in enumerate(rows)]


def _resolve_seed_text(
    cfg: dict[str, Any],
    *,
    preset_resolver: SeedPresetResolver | None = None,
) -> tuple[str, str]:
    seed_text = cfg.get("seed_text")
    seed_preset = cfg.get("seed_preset")
    if seed_text is not None and seed_preset is not None:
        raise ValueError("configure only one of seed_text or seed_preset")
    if seed_text is not None:
        if not isinstance(seed_text, str) or not seed_text.strip():
            raise ValueError("seed_text must be a non-empty string")
        return seed_text, "inline"
    if seed_preset is None:
        raise ValueError("config requires seed_text or seed_preset")
    resolved = preset_resolver(seed_preset) if preset_resolver is not None else None
    if isinstance(resolved, str) and resolved.strip():
        return resolved, seed_preset
    raise ValueError(f"unknown seed_preset '{seed_preset}'")


def _optimizer(name: str):
    if name == "textgrad":
        try:
            from alphaapollo.learning.text_opt.optimizers.textgrad import optimize_text
        except ModuleNotFoundError as exc:
            if exc.name != "textgrad":
                raise
            raise ImportError(
                "TextGrad optimizer requires the text-opt-textgrad extra: "
                "pip install -e '.[text-opt-textgrad]'"
            ) from exc
        return optimize_text
    if name == "gepa":
        from alphaapollo.learning.text_opt.optimizers.gepa import optimize_text

        return optimize_text
    if name == "skillopt":
        from alphaapollo.learning.text_opt.optimizers.skillopt import optimize_text

        return optimize_text
    raise ValueError(f"unknown optimizer '{name}'")


def main_entry(
    config_path: str,
    *,
    task_llm: TaskSampler,
    reflection_llm: MessageLLM,
    score_fn: ScoreFn,
    seed_preset_resolver: SeedPresetResolver | None = None,
    run_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one configured optimizer with all cross-product seams injected."""

    import yaml

    from alphaapollo.learning.text_opt.budget import Budget

    config_file = Path(config_path).resolve()
    root = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if not isinstance(root, dict):
        raise ValueError("config root must be a mapping")
    cfg = _cfg(root)

    optimizer_name = cfg.get("optimizer", "textgrad")
    if not isinstance(optimizer_name, str):
        raise TypeError("optimizer must be a string")
    budget = Budget.from_config(cfg.get("budget"))
    seed_text, seed_source = _resolve_seed_text(
        cfg,
        preset_resolver=seed_preset_resolver,
    )
    data = cfg["data"]
    if not isinstance(data, dict):
        raise TypeError("data must be a mapping")
    unknown_data = set(data) - {"train", "val"}
    if unknown_data:
        raise ValueError(f"unknown data fields: {sorted(unknown_data)}")
    missing_data = {"train", "val"} - set(data)
    if missing_data:
        raise ValueError(f"missing data fields: {sorted(missing_data)}")
    trainset = _load_split(data["train"], base_dir=config_file.parent)
    valset = _load_split(data["val"], base_dir=config_file.parent)
    steps = cfg.get("steps", 4)
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError("steps must be an integer")
    if steps < 0:
        raise ValueError("steps must be non-negative")
    batch_size = cfg.get("batch_size", 3)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if steps > 0 and not valset:
        raise ValueError("validation set must not be empty when steps are requested")

    optimize_text = _optimizer(optimizer_name)
    endpoint = cfg["endpoint"]
    reflection_endpoint = cfg.get("reflection_endpoint")
    if reflection_endpoint is None:
        reflection_endpoint = endpoint
    started = time.time()
    best_text, extras = optimize_text(
        seed_text=seed_text,
        trainset=trainset,
        valset=valset,
        task_llm=task_llm,
        reflection_llm=reflection_llm,
        score_fn=score_fn,
        budget=budget,
        steps=steps,
        batch_size=batch_size,
        optimizer_config=cfg.get("optimizer_config"),
        run_identity=run_identity,
    )
    return {
        "optimizer": optimizer_name,
        "model": endpoint["model"],
        "model_source": endpoint.get("model_source"),
        "server_implementation": endpoint.get("server_implementation"),
        "temperature": endpoint.get("temperature", 0.0),
        "enable_thinking": endpoint.get("enable_thinking", False),
        "request_timeout_s": endpoint.get("request_timeout_s", 300.0),
        "reflection_model": reflection_endpoint["model"],
        "reflection_temperature": reflection_endpoint.get("temperature", 0.0),
        "reflection_enable_thinking": reflection_endpoint.get("enable_thinking", False),
        "reflection_request_timeout_s": reflection_endpoint.get(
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


__all__ = [
    "SeedPresetResolver",
    "_cfg",
    "_load_split",
    "_resolve_seed_text",
    "main_entry",
]
