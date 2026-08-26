"""AlphaApollo-owned ComBEE reflection over GEPA's tagged ReflectionLM seam."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from typing import Any

from gepa.proposer.reflective_mutation.base import LanguageModel
from gepa.proposer.reflective_mutation.reflection_lm import (
    ReflectionProposal,
)
from gepa.strategies.instruction_proposal import InstructionProposalSignature

_AGGREGATION_TEMPLATE = """The current text parameter is:
```
<curr_param>
```

Independent reflection passes proposed these updates from different shards of
evaluation feedback:
```
<side_info>
```

Synthesize one complete drop-in replacement. Preserve compatible strengths,
resolve conflicts in favor of specific evidence, and return only the final
replacement within ``` blocks."""


def build_reflection_template(*, objective: str, background: str | None) -> str:
    """Build the map prompt while keeping objective and constraints visible."""

    context = f"\n\n## Domain context and constraints\n{background}" if background else ""
    return f"""You are improving one textual component in an evaluated system.

## Optimization goal
{objective}{context}

## Current component
```
<curr_param>
```

## Evaluation feedback
```
<side_info>
```

Propose a complete drop-in replacement that addresses failures and preserves
successful behavior. Return only the replacement within ``` blocks."""


class AlphaApolloComBEEReflectionLM:
    """Deterministic augmented-shuffle map/reduce reflection for one GEPA run."""

    def __init__(
        self,
        lm: LanguageModel,
        *,
        reflection_prompt_template: str,
        duplication_factor: int,
        seed: int,
        batch_reflection: bool,
    ) -> None:
        if (
            isinstance(duplication_factor, bool)
            or not isinstance(duplication_factor, int)
            or duplication_factor < 1
        ):
            raise ValueError("duplication_factor must be an integer >= 1")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        if not isinstance(batch_reflection, bool):
            raise TypeError("batch_reflection must be a boolean")
        InstructionProposalSignature.validate_prompt_template(reflection_prompt_template)
        InstructionProposalSignature.validate_prompt_template(_AGGREGATION_TEMPLATE)
        self._lm = lm
        self._reflection_prompt_template = reflection_prompt_template
        self._duplication_factor = duplication_factor
        self._seed = seed
        self._rng = random.Random(seed)
        self._batch_reflection = batch_reflection

    def reflect(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: list[str],
    ) -> tuple[ReflectionProposal, AlphaApolloComBEEReflectionLM]:
        proposal = ReflectionProposal(new_texts={})
        total_calls = 0
        for component in components_to_update:
            records = list(reflective_dataset.get(component, ()))
            if not records or component not in candidate:
                continue
            current = candidate[component]
            shard_count = max(1, int(len(records) ** 0.5))
            if shard_count == 1:
                final, prompt, raw = self._propose(
                    current,
                    records,
                    self._reflection_prompt_template,
                )
                proposal.new_texts[component] = final
                proposal.prompts[component] = prompt
                proposal.raw_lm_outputs[component] = raw
                proposal.metadata.update(
                    self._diagnostics(
                        component=component,
                        original_count=len(records),
                        shard_sizes=(len(records),),
                        map_outputs=(final,),
                        final=final,
                        mode="fallback_single_call",
                        call_count=1,
                        transport="sequential",
                    )
                )
                total_calls += 1
                continue

            augmented = records * self._duplication_factor
            self._rng.shuffle(augmented)
            shards = _balanced_shards(augmented, shard_count)
            map_prompts = [
                self._render(current, shard, self._reflection_prompt_template) for shard in shards
            ]
            raw_map = self._complete(map_prompts)
            map_outputs = tuple(_extract(raw) for raw in raw_map)
            aggregate_records = [{"Proposed Instruction Update": text} for text in map_outputs]
            final, reduce_prompt, reduce_raw = self._propose(
                current,
                aggregate_records,
                _AGGREGATION_TEMPLATE,
            )
            transport = (
                "batch"
                if self._batch_reflection
                and len(map_prompts) > 1
                and callable(getattr(self._lm, "batch_complete", None))
                else "sequential"
            )
            call_count = len(map_outputs) + 1
            proposal.new_texts[component] = final
            proposal.prompts[component] = reduce_prompt
            proposal.raw_lm_outputs[component] = reduce_raw
            proposal.metadata.update(
                self._diagnostics(
                    component=component,
                    original_count=len(records),
                    shard_sizes=tuple(len(shard) for shard in shards),
                    map_outputs=map_outputs,
                    final=final,
                    mode="map_reduce",
                    call_count=call_count,
                    transport=transport,
                )
            )
            total_calls += call_count
        proposal.metadata["combee:total_lm_calls"] = total_calls
        return proposal, self

    def _render(
        self,
        current: str,
        feedback: Sequence[Mapping[str, Any]],
        template: str,
    ) -> str | list[dict[str, Any]]:
        return InstructionProposalSignature.prompt_renderer(
            {
                "current_instruction_doc": current,
                "dataset_with_feedback": feedback,
                "prompt_template": template,
            }
        )

    def _propose(
        self,
        current: str,
        feedback: Sequence[Mapping[str, Any]],
        template: str,
    ) -> tuple[str, str | list[dict[str, Any]], str]:
        prompt = self._render(current, feedback, template)
        raw = self._lm(prompt).strip()
        return _extract(raw), prompt, raw

    def _complete(self, prompts: list[str | list[dict[str, Any]]]) -> list[str]:
        batch_complete = getattr(self._lm, "batch_complete", None)
        if self._batch_reflection and len(prompts) > 1 and callable(batch_complete):
            messages = [
                [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
                for prompt in prompts
            ]
            outputs = list(batch_complete(messages))
            if len(outputs) != len(prompts):
                raise ValueError(
                    f"ComBEE map batch returned {len(outputs)} outputs for {len(prompts)} prompts"
                )
            return [output.strip() for output in outputs]
        return [self._lm(prompt).strip() for prompt in prompts]

    def _diagnostics(
        self,
        *,
        component: str,
        original_count: int,
        shard_sizes: tuple[int, ...],
        map_outputs: tuple[str, ...],
        final: str,
        mode: str,
        call_count: int,
        transport: str,
    ) -> dict[str, Any]:
        prefix = f"combee:{component}"
        return {
            f"{prefix}:mode": mode,
            f"{prefix}:original_example_count": original_count,
            f"{prefix}:duplication_factor": self._duplication_factor,
            f"{prefix}:seed": self._seed,
            f"{prefix}:shard_count": len(shard_sizes),
            f"{prefix}:shard_sizes": list(shard_sizes),
            f"{prefix}:map_call_count": (call_count - 1 if mode == "map_reduce" else call_count),
            f"{prefix}:reduce_call_count": int(mode == "map_reduce"),
            f"{prefix}:transport": transport,
            f"{prefix}:intermediate_proposal_digests": [_digest(text) for text in map_outputs],
            f"{prefix}:final_proposal_digest": _digest(final),
            f"{prefix}:num_lm_calls": call_count,
        }


def _balanced_shards(
    records: list[Mapping[str, Any]],
    count: int,
) -> list[list[Mapping[str, Any]]]:
    base, remainder = divmod(len(records), count)
    shards = []
    offset = 0
    for index in range(count):
        size = base + (index < remainder)
        shards.append(records[offset : offset + size])
        offset += size
    return shards


def _extract(raw: str) -> str:
    return InstructionProposalSignature.output_extractor(raw)["new_instruction"]


def _digest(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = ["AlphaApolloComBEEReflectionLM", "build_reflection_template"]
