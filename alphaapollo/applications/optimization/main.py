"""Compose AlphaHebe prompt optimization with the AlphaApollo Workflow runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.applications.optimization.adapters.prompt import (
    ConfiguredPromptSearchMethod,
    PromptArtifactAdapter,
    WorkflowPromptSampler,
)
from alphaapollo.applications.optimization.adapters.workflow import (
    WorkflowArtifactAdapter,
    WorkflowEvidenceBuilder,
    WorkflowEvidenceCollector,
)
from alphaapollo.applications.optimization.config import (
    AlphaHebeConfig,
    load_config,
    with_output_directory,
)
from alphaapollo.applications.optimization.generation_sampling import GenerationMessageLLM
from alphaapollo.common.generation import (
    CodexSubscriptionGenerationBackend,
    OpenAICompatibleGenerationBackend,
)
from alphaapollo.workflows.data import load_prepared_inputs
from alphaapollo.workflows.records import WorkflowResult
from alphahebe.control import (
    PROMPT_CONTROL_INTERFACE_VERSION,
    PromptOptimizationController,
    PromptOptimizationResult,
    RolePromptTarget,
)
from alphahebe.search.sampling import MessageLLM


def main(
    config: AlphaHebeConfig | str | Path,
    *,
    reflection_llm: MessageLLM,
    search_score_result: Callable[[WorkflowResult], tuple[float, str]] | None = None,
    promotion_evidence_builder: WorkflowEvidenceBuilder | None = None,
) -> PromptOptimizationResult:
    """Optimize one Workflow prompt and return the gate's auditable result."""

    resolved = load_config(config) if isinstance(config, (str, Path)) else config
    if resolved.search.evaluator_id == "appworld-official-v1":
        from alphaapollo.applications.optimization.appworld import (
            AppWorldOfficialScorer,
            appworld_official_evidence,
        )

        search_score_result = search_score_result or AppWorldOfficialScorer()
        promotion_evidence_builder = promotion_evidence_builder or appworld_official_evidence
    search_config = resolved.search.run_config
    promotion_config = resolved.promotion.run_config
    search_inputs = load_prepared_inputs(search_config)
    promotion_inputs = load_prepared_inputs(promotion_config)
    workflow_adapter = WorkflowArtifactAdapter(search_config)
    promotion_collector = WorkflowEvidenceCollector(
        workflow_adapter,
        promotion_config,
        output_root=promotion_config.output.directory,
        inputs=promotion_inputs,
        evaluator_id=resolved.promotion.evaluator_id,
        evidence_builder=promotion_evidence_builder,
    )
    prompt_adapter = PromptArtifactAdapter(workflow_adapter)
    sampler = WorkflowPromptSampler(
        search_config,
        role_id=resolved.mutable_role,
        inputs=search_inputs,
        output_root=resolved.output_directory / "search",
        evaluator_id=resolved.search.evaluator_id,
        score_result=search_score_result,
    )
    operator = ConfiguredPromptSearchMethod(
        str(resolved.source),
        target=RolePromptTarget(resolved.mutable_role),
        task_llm=sampler,
        reflection_llm=reflection_llm,
        score_fn=sampler.score,
        run_identity={
            "interface_version": PROMPT_CONTROL_INTERFACE_VERSION,
            "config_sha256": hashlib.sha256(resolved.source.read_bytes()).hexdigest(),
            "artifact_digest": workflow_adapter.seed_version.artifact_digest,
            "task_sha256": hashlib.sha256(search_config.dataset.path.read_bytes()).hexdigest(),
        },
    )
    controller = PromptOptimizationController(
        operator,
        prompt_adapter,
        promotion_collector=promotion_collector,
    )
    return controller.run(prompt_adapter.seed_version)


@dataclass(frozen=True, slots=True)
class _ReflectionRecipe:
    backend_type: str
    backend_options: dict[str, Any]
    model: str
    temperature: float
    max_tokens: int
    request_timeout_s: float
    max_retries: int
    max_concurrency: int


def _load_reflection_recipe(path: Path) -> _ReflectionRecipe:
    """Read the reflection settings owned by the referenced PromptSearch recipe."""

    import yaml

    root = yaml.safe_load(path.read_text(encoding="utf-8"))
    node: object = root
    for key in ("alphahebe", "prompt_search"):
        if not isinstance(node, dict):
            raise ValueError("config has no alphahebe.prompt_search.* block")
        node = node.get(key)
    if not isinstance(node, dict):
        raise ValueError("config has no alphahebe.prompt_search.* block")
    endpoint = node.get("reflection_endpoint", node.get("endpoint"))
    budget = node.get("budget")
    if not isinstance(endpoint, dict) or not isinstance(budget, dict):
        raise ValueError("PromptSearch config requires reflection endpoint and budget mappings")
    backend = endpoint.get("backend")
    if backend is None:
        backend_type = "openai_compatible"
        backend_options: dict[str, Any] = {
            "base_url": _non_empty_string(endpoint.get("base_url"), "reflection base_url"),
            "request_timeout_s": _positive_number(
                endpoint.get("request_timeout_s", 300.0),
                "reflection request_timeout_s",
            ),
            "max_retries": _non_negative_int(
                endpoint.get("max_retries", 5),
                "reflection max_retries",
            ),
            "max_concurrency": _positive_int(
                endpoint.get("max_concurrency", 1),
                "reflection max_concurrency",
            ),
        }
    else:
        if not isinstance(backend, dict):
            raise TypeError("reflection backend must be a mapping")
        unknown_backend = sorted(set(backend) - {"type", "options"})
        if unknown_backend:
            raise ValueError(f"unknown reflection backend fields: {unknown_backend}")
        backend_type = _non_empty_string(backend.get("type"), "reflection backend.type")
        if backend_type not in {"codex_subscription", "openai_compatible"}:
            raise ValueError(
                "reflection backend.type must be codex_subscription or openai_compatible"
            )
        raw_options = backend.get("options", {})
        if not isinstance(raw_options, dict):
            raise TypeError("reflection backend.options must be a mapping")
        backend_options = dict(raw_options)
        if backend_type == "codex_subscription":
            unknown_options = sorted(
                set(backend_options)
                - {"timeout_s", "max_retries", "max_concurrency", "reasoning_effort"}
            )
            if unknown_options:
                raise ValueError(f"unknown Codex backend options: {unknown_options}")
        else:
            unknown_options = sorted(
                set(backend_options) - {"base_url", "max_retries", "timeout", "max_concurrency"}
            )
            if unknown_options:
                raise ValueError(f"unknown OpenAI-compatible backend options: {unknown_options}")
            _non_empty_string(backend_options.get("base_url"), "reflection backend base_url")
    if backend_type == "codex_subscription":
        request_timeout_s = _positive_number(
            backend_options.get("timeout_s", 1200.0),
            "reflection backend timeout_s",
        )
        max_retries = _non_negative_int(
            backend_options.get("max_retries", 0),
            "reflection backend max_retries",
        )
        max_concurrency = _positive_int(
            backend_options.get("max_concurrency", 1),
            "reflection backend max_concurrency",
        )
        effort = backend_options.get("reasoning_effort", "medium")
        if effort not in {"low", "medium", "high", "xhigh", "max", "ultra"}:
            raise ValueError("reflection backend reasoning_effort is invalid")
    else:
        request_timeout_s = _positive_number(
            backend_options.get("request_timeout_s", backend_options.get("timeout", 300.0)),
            "reflection request_timeout_s",
        )
        max_retries = _non_negative_int(
            backend_options.get("max_retries", 5),
            "reflection max_retries",
        )
        max_concurrency = _positive_int(
            backend_options.get("max_concurrency", 1),
            "reflection max_concurrency",
        )
    return _ReflectionRecipe(
        backend_type=backend_type,
        backend_options=backend_options,
        model=_non_empty_string(endpoint.get("model"), "reflection model"),
        temperature=_finite_number(endpoint.get("temperature", 0.0), "temperature"),
        max_tokens=_positive_int(budget.get("max_tokens"), "budget.max_tokens"),
        request_timeout_s=request_timeout_s,
        max_retries=max_retries,
        max_concurrency=max_concurrency,
    )


def _non_empty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _finite_number(value: object, name: str) -> float:
    import math

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_number(value: object, name: str) -> float:
    result = _finite_number(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _write_result(result: PromptOptimizationResult, output_directory: Path) -> Path:
    output_directory.mkdir(parents=True, exist_ok=True)
    target = output_directory / "optimization-result.json"
    target.write_text(
        json.dumps(result.to_record(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="AlphaHebe composition YAML")
    parser.add_argument(
        "--output-directory",
        type=Path,
        help="override the configured experiment output directory",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.output_directory is not None:
        config = with_output_directory(config, args.output_directory)
    recipe = _load_reflection_recipe(config.source)
    if recipe.backend_type == "codex_subscription":
        backend = CodexSubscriptionGenerationBackend(
            timeout_s=recipe.request_timeout_s,
            max_retries=recipe.max_retries,
            max_concurrency=recipe.max_concurrency,
            reasoning_effort=recipe.backend_options.get("reasoning_effort", "medium"),
        )
    else:
        api_key = os.environ.get("ALPHAAPOLLO_API_KEY", "").strip()
        if not api_key:
            parser.error("ALPHAAPOLLO_API_KEY must be set for openai_compatible")
        configured_url = str(recipe.backend_options["base_url"])
        base_url = os.environ.get("ALPHAAPOLLO_BASE_URL", configured_url).strip()
        if not base_url:
            parser.error("ALPHAAPOLLO_BASE_URL must be non-empty")
        backend = OpenAICompatibleGenerationBackend(
            base_url=base_url,
            api_key=api_key,
            max_retries=recipe.max_retries,
            timeout=recipe.request_timeout_s,
            max_concurrency=recipe.max_concurrency,
        )
    reflection_llm = GenerationMessageLLM(
        backend,
        model=recipe.model,
        temperature=recipe.temperature,
        max_tokens=recipe.max_tokens,
        request_timeout_s=recipe.request_timeout_s,
    )
    result = main(config, reflection_llm=reflection_llm)
    result_path = _write_result(result, config.output_directory)
    print(
        json.dumps(
            {
                "selected": result.selected,
                "reason": result.reason,
                "result_path": str(result_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = ["main"]
