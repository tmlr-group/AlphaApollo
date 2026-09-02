"""Use AlphaApollo TextOpt as a text-only Stage-1 mutation operator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from alphaapollo.learning.text_opt.fitness import ScoreFn
from alphaapollo.learning.text_opt.main_text_opt import main_entry
from alphaapollo.learning.text_opt.sampling import MessageLLM, TaskSampler
from alphaloop.optimization import (
    CandidateProposal,
    ExecutionCost,
    PromptPatch,
    RolePromptTarget,
    text_digest,
)


class TextOptPromptOptimizer:
    """Delegate prompt search to the existing one-string TextOpt entry point."""

    def __init__(
        self,
        config_path: str,
        *,
        target: RolePromptTarget,
        task_llm: TaskSampler,
        reflection_llm: MessageLLM,
        score_fn: ScoreFn,
        run_identity: Mapping[str, Any] | None = None,
    ) -> None:
        self._config_path = config_path
        self._target = target
        self._task_llm = task_llm
        self._reflection_llm = reflection_llm
        self._score_fn = score_fn
        self._run_identity = run_identity

    @property
    def target(self) -> RolePromptTarget:
        return self._target

    def propose(self, incumbent_text: str) -> CandidateProposal:
        configured_seed = _configured_seed_text(self._config_path)
        if configured_seed != incumbent_text:
            raise ValueError("TextOpt seed_text does not match the incumbent role prompt")
        result = main_entry(
            self._config_path,
            task_llm=self._task_llm,
            reflection_llm=self._reflection_llm,
            score_fn=self._score_fn,
            run_identity=self._run_identity,
        )
        if result.get("seed_text") != incumbent_text:
            raise ValueError("TextOpt seed_text does not match the incumbent role prompt")

        optimizer = result.get("optimizer")
        best_text = result.get("best_text")
        if not isinstance(optimizer, str) or not isinstance(best_text, str):
            raise TypeError("TextOpt result is missing optimizer or best_text")
        search_record = {key: value for key, value in result.items() if key != "best_text"}
        execution_cost = getattr(self._task_llm, "execution_cost", None)
        if isinstance(execution_cost, ExecutionCost):
            search_record["workflow_execution_cost"] = asdict(execution_cost)
        return CandidateProposal(
            patch=PromptPatch(
                target=self._target,
                before_digest=text_digest(incumbent_text),
                after_text=best_text,
                operator=optimizer,
            ),
            search_record=search_record,
        )


def _configured_seed_text(config_path: str) -> str:
    """Read the configured seed before any paid optimizer side effect."""

    import yaml

    root = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    node: object = root
    for key in ("alphaapollo", "learning", "text_opt"):
        if not isinstance(node, dict):
            raise ValueError("config has no alphaapollo.learning.text_opt.* block")
        node = node.get(key)
    if not isinstance(node, dict):
        raise ValueError("config has no alphaapollo.learning.text_opt.* block")
    seed_text = node.get("seed_text")
    if not isinstance(seed_text, str) or not seed_text.strip():
        raise ValueError("config requires non-empty seed_text")
    return seed_text
