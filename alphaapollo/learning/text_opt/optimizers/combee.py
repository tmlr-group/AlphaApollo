"""AlphaApollo compatibility implementation of upstream GEPA ComBEE.

The pinned GEPA 0.1.4 release does not contain current-main ComBEE. This module
implements the current two-wave ``ReflectionLM`` behavior behind 0.1.4's public
reflection seam while AlphaApollo retains authority over budgets and transport.
Reference: gepa-ai/gepa commit 67da814e33328e6714c3636428d03c86adb66cd7.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gepa.proposer.reflective_mutation.base import LanguageModel
from gepa.proposer.reflective_mutation.reflection_lm import ReflectionProposal
from gepa.strategies.instruction_proposal import InstructionProposalSignature

from alphaapollo.common.generation import BATCH_EXECUTION_SEQUENTIAL
from alphaapollo.learning.text_opt.optimizers.combee_controller import (
    BatchTimingObservation,
    ComBEEBatchController,
)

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

_MAP_BODY = """## Current component
```
<curr_param>
```

## Evaluation feedback
```
<side_info>
```

Propose a complete drop-in replacement that addresses failures and preserves
successful behavior. Return only the replacement within ``` blocks."""

ReflectionJob = tuple[
    dict[str, str],
    Mapping[str, Sequence[Mapping[str, Any]]],
    list[str],
]
_CompletionId = tuple[int, int, str, int]


def build_reflection_template(*, objective: str, background: str | None) -> str:
    """Build the Map prompt while keeping the objective and constraints visible."""

    return contextualize_reflection_template(
        _MAP_BODY,
        objective=objective,
        background=background,
    )


def contextualize_reflection_template(
    template: str | dict[str, str],
    *,
    objective: str,
    background: str | None,
) -> str | dict[str, str]:
    """Bind run-level objective/background to configurable Map template bodies."""

    context = f"\n\n## Domain context and constraints\n{background}" if background else ""
    prefix = f"""You are improving one textual component in an evaluated system.

## Optimization goal
{objective}{context}"""
    if isinstance(template, dict):
        return {component: f"{prefix}\n\n{body}" for component, body in template.items()}
    return f"{prefix}\n\n{template}"


def validate_reflection_templates(
    map_template: str | dict[str, str],
    aggregation_template: str | None,
) -> None:
    """Validate every configured template before a persisted run is created."""

    templates = map_template.values() if isinstance(map_template, dict) else (map_template,)
    for template in templates:
        InstructionProposalSignature.validate_prompt_template(template)
    InstructionProposalSignature.validate_prompt_template(
        _AGGREGATION_TEMPLATE if aggregation_template is None else aggregation_template
    )


@dataclass(frozen=True, slots=True)
class _CachedCompletion:
    prompt_fingerprint: str
    raw_output: str


@dataclass(slots=True)
class _ReflectionAttempt:
    """Completed calls retained only for an exact retry of one failed batch."""

    batch_fingerprint: str
    completions: dict[_CompletionId, _CachedCompletion] = field(default_factory=dict)
    cache_hits: int = 0
    map_observations: list[Mapping[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class _Plan:
    job_idx: int
    component_idx: int
    component: str
    current_text: str
    original_count: int
    shard_count: int
    shard_sizes: tuple[int, ...]
    mode: str
    map_prompts: list[str | list[dict[str, Any]]] = field(default_factory=list)
    map_outputs: list[str] = field(default_factory=list)
    map_proposals: list[str] = field(default_factory=list)
    reduce_prompt: str | list[dict[str, Any]] | None = None
    reduce_output: str | None = None
    final_text: str | None = None


@dataclass(frozen=True, slots=True)
class _WaveCall:
    plan: _Plan
    prompt: str | list[dict[str, Any]]
    messages: list[dict[str, Any]]
    completion_id: _CompletionId


class AlphaApolloComBEEReflectionLM:
    """Failure-atomic, retryable two-wave ComBEE reflection."""

    def __init__(
        self,
        lm: LanguageModel,
        *,
        reflection_prompt_template: str | dict[str, str],
        duplication_factor: int,
        seed: int,
        batch_reflection: bool,
        aggregation_prompt_template: str | None = None,
        require_concurrent_transport: bool = False,
        cache_completed_calls: bool = True,
        restore_rng_on_failure: bool = True,
        batch_controller: ComBEEBatchController | None = None,
        trainset_size: int | None = None,
    ) -> None:
        if (
            isinstance(duplication_factor, bool)
            or not isinstance(duplication_factor, int)
            or duplication_factor < 1
        ):
            raise ValueError("duplication_factor must be an integer >= 1")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        for name, value in (
            ("batch_reflection", batch_reflection),
            ("require_concurrent_transport", require_concurrent_transport),
            ("cache_completed_calls", cache_completed_calls),
            ("restore_rng_on_failure", restore_rng_on_failure),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be a boolean")
        validate_reflection_templates(
            reflection_prompt_template,
            aggregation_prompt_template,
        )
        self._aggregation_template = (
            _AGGREGATION_TEMPLATE
            if aggregation_prompt_template is None
            else aggregation_prompt_template
        )

        self._lm = lm
        self._reflection_prompt_template = reflection_prompt_template
        self._duplication_factor = duplication_factor
        self._seed = seed
        self._rng = random.Random(seed)
        self._batch_reflection = batch_reflection
        self._require_concurrent_transport = require_concurrent_transport
        self._cache_completed_calls = cache_completed_calls
        self._restore_rng_on_failure = restore_rng_on_failure
        self._batch_controller = batch_controller
        self._trainset_size = trainset_size
        self._attempt: _ReflectionAttempt | None = None
        self._last_wave_dispatched = False
        self._active_phase = "idle"
        self._last_diagnostics: list[dict[str, Any]] = []

    @property
    def total_cost(self) -> float:
        return float(getattr(self._lm, "total_cost", 0.0))

    @property
    def total_tokens_in(self) -> int:
        return int(getattr(self._lm, "total_tokens_in", 0))

    @property
    def total_tokens_out(self) -> int:
        return int(getattr(self._lm, "total_tokens_out", 0))

    def supports_cost_tracking(self) -> bool:
        supported = getattr(self._lm, "supports_cost_tracking", None)
        return callable(supported) and bool(supported())

    @property
    def last_diagnostics(self) -> list[dict[str, Any]]:
        return [dict(diagnostic) for diagnostic in self._last_diagnostics]

    def reflect(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: list[str],
    ) -> tuple[ReflectionProposal, AlphaApolloComBEEReflectionLM]:
        return self.reflect_many([(candidate, reflective_dataset, components_to_update)])[0]

    def reflect_many(
        self,
        jobs: list[ReflectionJob],
    ) -> list[tuple[ReflectionProposal, AlphaApolloComBEEReflectionLM]]:
        """Reflect jobs transactionally, retaining cache state only after failure."""

        fingerprint = _batch_fingerprint(jobs)
        if self._attempt is None or self._attempt.batch_fingerprint != fingerprint:
            self._attempt = _ReflectionAttempt(batch_fingerprint=fingerprint)
        rng_state = self._rng.getstate()
        self._active_phase = "preflight"
        try:
            self._validate_transport()
            results = (
                self._reflect_two_wave(jobs)
                if self._batch_reflection and callable(getattr(self._lm, "batch_complete", None))
                else self._reflect_sequential(jobs)
            )
        except BaseException as exc:
            if self._restore_rng_on_failure:
                self._rng.setstate(rng_state)
            if not self._cache_completed_calls:
                self._attempt = None
            self._record_controller_failure(jobs, exc)
            raise
        self._attempt = None
        self._active_phase = "idle"
        return results

    def _validate_transport(self) -> None:
        if not self._require_concurrent_transport:
            return
        capabilities = getattr(self._lm, "capabilities", None)
        execution = getattr(capabilities, "batch_execution", BATCH_EXECUTION_SEQUENTIAL)
        if execution == BATCH_EXECUTION_SEQUENTIAL:
            raise RuntimeError(
                "ComBEE requires concurrent transport, but the reflection backend "
                "declares sequential batch execution"
            )

    def _reflect_two_wave(
        self,
        jobs: list[ReflectionJob],
    ) -> list[tuple[ReflectionProposal, AlphaApolloComBEEReflectionLM]]:
        plans, wave1 = self._plan_jobs(jobs)
        self._active_phase = "map"
        self._apply_wave(wave1, phase="map")
        assert self._attempt is not None
        if self._last_wave_dispatched:
            self._attempt.map_observations = self._transport_observations()
        map_observations = list(self._attempt.map_observations)
        wave2: list[_WaveCall] = []
        for plan in plans:
            if plan.mode != "map_reduce" or len(plan.map_proposals) < 2:
                continue
            records = [{"Proposed Instruction Update": proposal} for proposal in plan.map_proposals]
            prompt, messages = self._render(
                plan.current_text,
                records,
                self._aggregation_template,
            )
            wave2.append(
                _WaveCall(
                    plan=plan,
                    prompt=prompt,
                    messages=messages,
                    completion_id=(plan.job_idx, plan.component_idx, "reduce", 0),
                )
            )
        self._active_phase = "reduce"
        self._apply_wave(wave2, phase="reduce")
        self._active_phase = "controller"
        self._observe_controller(plans, map_observations, self._transport_observations())
        return self._finalize(jobs, plans)

    def _reflect_sequential(
        self,
        jobs: list[ReflectionJob],
    ) -> list[tuple[ReflectionProposal, AlphaApolloComBEEReflectionLM]]:
        plans, wave1 = self._plan_jobs(jobs)
        calls_by_plan: dict[tuple[int, int], list[_WaveCall]] = {}
        for call in wave1:
            key = (call.plan.job_idx, call.plan.component_idx)
            calls_by_plan.setdefault(key, []).append(call)
        for plan in plans:
            key = (plan.job_idx, plan.component_idx)
            self._active_phase = "map"
            self._apply_wave(calls_by_plan.get(key, []), phase="map", force_sequential=True)
            if plan.mode != "map_reduce" or len(plan.map_proposals) < 2:
                continue
            records = [{"Proposed Instruction Update": proposal} for proposal in plan.map_proposals]
            prompt, messages = self._render(
                plan.current_text,
                records,
                self._aggregation_template,
            )
            self._active_phase = "reduce"
            self._apply_wave(
                [
                    _WaveCall(
                        plan=plan,
                        prompt=prompt,
                        messages=messages,
                        completion_id=(plan.job_idx, plan.component_idx, "reduce", 0),
                    )
                ],
                phase="reduce",
                force_sequential=True,
            )
        return self._finalize(jobs, plans)

    def _record_controller_failure(
        self,
        jobs: list[ReflectionJob],
        error: BaseException,
    ) -> None:
        controller = self._batch_controller
        if controller is None or controller.config.mode != "adaptive":
            return
        sizes: set[int] = set()
        for candidate, dataset, components in jobs:
            for component in components:
                records = dataset.get(component)
                if component in candidate and records:
                    sizes.add(len(records))
        if len(jobs) != 1 or len(sizes) != 1 or self._trainset_size is None:
            return
        controller.record_failure(
            batch_size=next(iter(sizes)),
            trainset_size=self._trainset_size,
            phase=self._active_phase,
            transport_mode=self._transport_mode(),
            error_type=type(error).__name__,
        )

    def _plan_jobs(self, jobs: list[ReflectionJob]) -> tuple[list[_Plan], list[_WaveCall]]:
        plans: list[_Plan] = []
        wave1: list[_WaveCall] = []
        for job_idx, (candidate, reflective_dataset, components) in enumerate(jobs):
            for component_idx, component in enumerate(components):
                records = list(reflective_dataset.get(component, ()))
                if not records or component not in candidate:
                    continue
                shard_count = max(1, int(len(records) ** 0.5))
                template = self._resolve_template(component)
                if shard_count == 1:
                    plan = _Plan(
                        job_idx=job_idx,
                        component_idx=component_idx,
                        component=component,
                        current_text=candidate[component],
                        original_count=len(records),
                        shard_count=1,
                        shard_sizes=(len(records),),
                        mode="fallback_single_call",
                    )
                    prompt, messages = self._render(candidate[component], records, template)
                    wave1.append(
                        _WaveCall(
                            plan=plan,
                            prompt=prompt,
                            messages=messages,
                            completion_id=(job_idx, component_idx, "fallback", 0),
                        )
                    )
                    plans.append(plan)
                    continue

                augmented = records * self._duplication_factor
                self._rng.shuffle(augmented)
                shards = _balanced_shards(augmented, shard_count)
                plan = _Plan(
                    job_idx=job_idx,
                    component_idx=component_idx,
                    component=component,
                    current_text=candidate[component],
                    original_count=len(records),
                    shard_count=shard_count,
                    shard_sizes=tuple(len(shard) for shard in shards),
                    mode="map_reduce",
                )
                for call_idx, shard in enumerate(shards):
                    prompt, messages = self._render(candidate[component], shard, template)
                    wave1.append(
                        _WaveCall(
                            plan=plan,
                            prompt=prompt,
                            messages=messages,
                            completion_id=(job_idx, component_idx, "map", call_idx),
                        )
                    )
                plans.append(plan)
        return plans, wave1

    def _apply_wave(
        self,
        calls: list[_WaveCall],
        *,
        phase: str,
        force_sequential: bool = False,
    ) -> None:
        outputs = self._complete_wave(calls, force_sequential=force_sequential)
        # Parse every output before mutating a plan, so a malformed result cannot
        # leave a half-applied wave visible to finalization or retry.
        parsed = [(_extract(raw), raw.strip()) for raw in outputs]
        for call, (text, raw) in zip(calls, parsed, strict=True):
            if phase == "reduce":
                call.plan.reduce_prompt = call.prompt
                call.plan.reduce_output = raw
                call.plan.final_text = text
            else:
                call.plan.map_prompts.append(call.prompt)
                call.plan.map_outputs.append(raw)
                call.plan.map_proposals.append(text)

    def _complete_wave(
        self,
        calls: list[_WaveCall],
        *,
        force_sequential: bool,
    ) -> list[str]:
        if not calls:
            self._last_wave_dispatched = False
            return []
        cached = [self._cached(call) for call in calls]
        missing = [index for index, value in enumerate(cached) if value is None]
        self._last_wave_dispatched = bool(missing)
        if missing:
            batch_complete = getattr(self._lm, "batch_complete", None)
            if not force_sequential and len(missing) > 1 and callable(batch_complete):
                fresh = list(batch_complete([calls[index].messages for index in missing]))
                if len(fresh) != len(missing):
                    raise ValueError(
                        f"ComBEE wave returned {len(fresh)} outputs for {len(missing)} calls"
                    )
                for index, raw in zip(missing, fresh, strict=True):
                    value = raw.strip()
                    self._remember(calls[index], value)
                    cached[index] = value
            else:
                for index in missing:
                    value = self._lm(calls[index].prompt).strip()
                    self._remember(calls[index], value)
                    cached[index] = value
        if any(value is None for value in cached):
            raise RuntimeError("ComBEE completion cache is incomplete after wave dispatch")
        return [value for value in cached if value is not None]

    def _cached(self, call: _WaveCall) -> str | None:
        if self._attempt is None:
            return None
        cached = self._attempt.completions.get(call.completion_id)
        if cached is None or cached.prompt_fingerprint != _prompt_fingerprint(call.prompt):
            return None
        self._attempt.cache_hits += 1
        return cached.raw_output

    def _remember(self, call: _WaveCall, raw: str) -> None:
        if self._attempt is not None and self._cache_completed_calls:
            self._attempt.completions[call.completion_id] = _CachedCompletion(
                prompt_fingerprint=_prompt_fingerprint(call.prompt),
                raw_output=raw,
            )

    def _finalize(
        self,
        jobs: list[ReflectionJob],
        plans: list[_Plan],
    ) -> list[tuple[ReflectionProposal, AlphaApolloComBEEReflectionLM]]:
        proposals = [ReflectionProposal(new_texts={}) for _ in jobs]
        for plan in plans:
            proposal = proposals[plan.job_idx]
            prefix = f"combee:{plan.component}"
            if plan.mode == "fallback_single_call":
                final = plan.map_proposals[0]
                final_prompt = plan.map_prompts[0]
                final_raw = plan.map_outputs[0]
            elif len(plan.map_proposals) == 1:
                plan.mode = "single_group"
                final = plan.map_proposals[0]
                final_prompt = plan.map_prompts[0]
                final_raw = plan.map_outputs[0]
            else:
                if (
                    plan.final_text is None
                    or plan.reduce_prompt is None
                    or plan.reduce_output is None
                ):
                    raise RuntimeError("ComBEE cannot publish a candidate before Reduce completes")
                final = plan.final_text
                final_prompt = plan.reduce_prompt
                final_raw = plan.reduce_output
            proposal.new_texts[plan.component] = final
            proposal.prompts[plan.component] = final_prompt
            proposal.raw_lm_outputs[plan.component] = final_raw
            map_count = len(plan.map_outputs)
            reduce_count = int(plan.mode == "map_reduce")
            proposal.metadata.update(
                {
                    f"{prefix}:mode": plan.mode,
                    f"{prefix}:original_example_count": plan.original_count,
                    f"{prefix}:duplication_factor": self._duplication_factor,
                    f"{prefix}:seed": self._seed,
                    f"{prefix}:k": plan.shard_count,
                    f"{prefix}:shard_count": plan.shard_count,
                    f"{prefix}:shard_sizes": list(plan.shard_sizes),
                    f"{prefix}:map_call_count": map_count,
                    f"{prefix}:reduce_call_count": reduce_count,
                    f"{prefix}:map_prompt_digests": [_digest(value) for value in plan.map_prompts],
                    f"{prefix}:map_output_digests": [_digest(value) for value in plan.map_outputs],
                    f"{prefix}:original_record_digests": [
                        _digest(record) for record in jobs[plan.job_idx][1].get(plan.component, ())
                    ],
                    f"{prefix}:intermediate_proposal_digests": [
                        _digest(value) for value in plan.map_proposals
                    ],
                    f"{prefix}:final_proposal_digest": _digest(final),
                    f"{prefix}:num_lm_calls": map_count + reduce_count,
                }
            )
        for job_idx, proposal in enumerate(proposals):
            proposal.metadata["combee:total_lm_calls"] = sum(
                int(value)
                for key, value in proposal.metadata.items()
                if key.endswith(":num_lm_calls")
            )
            proposal.metadata["combee:job_idx"] = job_idx
            proposal.metadata["combee:cache_hits"] = (
                self._attempt.cache_hits if self._attempt is not None else 0
            )
            proposal.metadata["combee:transport"] = self._transport_mode()
        self._last_diagnostics = [dict(proposal.metadata) for proposal in proposals]
        return [(proposal, self) for proposal in proposals]

    def _render(
        self,
        current: str,
        feedback: Sequence[Mapping[str, Any]],
        template: str,
    ) -> tuple[str | list[dict[str, Any]], list[dict[str, Any]]]:
        prompt = InstructionProposalSignature.prompt_renderer(
            {
                "current_instruction_doc": current,
                "dataset_with_feedback": feedback,
                "prompt_template": template,
            }
        )
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        return prompt, messages

    def _resolve_template(self, component: str) -> str:
        if isinstance(self._reflection_prompt_template, dict):
            try:
                return self._reflection_prompt_template[component]
            except KeyError as exc:
                raise ValueError(
                    f"no ComBEE reflection template configured for component {component!r}"
                ) from exc
        return self._reflection_prompt_template

    def _transport_mode(self) -> str:
        capabilities = getattr(self._lm, "capabilities", None)
        return str(getattr(capabilities, "batch_execution", BATCH_EXECUTION_SEQUENTIAL))

    def _transport_observations(self) -> list[Mapping[str, Any]]:
        observations = getattr(self._lm, "last_batch_observations", None)
        return list(observations()) if callable(observations) else []

    def _observe_controller(
        self,
        plans: list[_Plan],
        map_observations: list[Mapping[str, Any]],
        reduce_observations: list[Mapping[str, Any]],
    ) -> None:
        if self._batch_controller is None or self._batch_controller.config.mode == "fixed":
            return
        job_ids = {plan.job_idx for plan in plans}
        batch_sizes = {plan.original_count for plan in plans}
        if len(job_ids) != 1 or len(batch_sizes) != 1 or self._trainset_size is None:
            raise RuntimeError(
                "adaptive ComBEE timing requires one job with one feedback batch size"
            )
        observation = _timing_observation(
            batch_size=next(iter(batch_sizes)),
            trainset_size=self._trainset_size,
            map_observations=map_observations,
            reduce_observations=reduce_observations,
        )
        if observation is None:
            raise RuntimeError(
                "adaptive ComBEE requires truthful request and batch timing metadata"
            )
        self._batch_controller.observe(observation)


def _balanced_shards(
    records: list[Mapping[str, Any]],
    count: int,
) -> list[list[Mapping[str, Any]]]:
    base, remainder = divmod(len(records), count)
    shards: list[list[Mapping[str, Any]]] = []
    offset = 0
    for index in range(count):
        size = base + int(index < remainder)
        shards.append(records[offset : offset + size])
        offset += size
    return shards


def _extract(raw: str) -> str:
    return InstructionProposalSignature.output_extractor(raw.strip())["new_instruction"]


def _prompt_fingerprint(prompt: Any) -> str:
    return hashlib.sha256(repr(prompt).encode("utf-8")).hexdigest()


def _batch_fingerprint(jobs: list[ReflectionJob]) -> str:
    identity = tuple(
        repr((candidate, dataset, components)) for candidate, dataset, components in jobs
    )
    return hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()


def _timing_observation(
    *,
    batch_size: int,
    trainset_size: int,
    map_observations: list[Mapping[str, Any]],
    reduce_observations: list[Mapping[str, Any]],
) -> BatchTimingObservation | None:
    if not map_observations or not reduce_observations:
        return None
    intervals: list[tuple[float, float]] = []
    queue_values: list[float] = []
    service_values: list[float] = []
    for metadata in map_observations:
        timing = metadata.get("request_timing")
        if not isinstance(timing, Mapping):
            return None
        start = _finite_number(timing.get("dispatch_started_monotonic_s"))
        end = _finite_number(timing.get("completed_monotonic_s"))
        queue = _finite_number(timing.get("queue_s"))
        service = _finite_number(timing.get("service_s"))
        if None in {start, end, queue, service} or end < start:
            return None
        intervals.append((start, end))
        queue_values.append(queue)
        service_values.append(service)
    map_batch = map_observations[0].get("batch_timing")
    reduce_batch = reduce_observations[0].get("batch_timing")
    if not isinstance(map_batch, Mapping) or not isinstance(reduce_batch, Mapping):
        return None
    map_makespan = _finite_number(map_batch.get("elapsed_s"))
    reduce_s = _finite_number(reduce_batch.get("elapsed_s"))
    if map_makespan is None or reduce_s is None:
        return None
    return BatchTimingObservation(
        batch_size=batch_size,
        trainset_size=trainset_size,
        queue_s=max(queue_values, default=0.0),
        map_makespan_s=map_makespan,
        aggregate_service_s=sum(service_values),
        reduce_s=reduce_s,
        observed_concurrency=_max_overlap(intervals),
        transport_mode=str(map_observations[0].get("batch_execution", BATCH_EXECUTION_SEQUENTIAL)),
    )


def _max_overlap(intervals: list[tuple[float, float]]) -> int:
    events = [(start, 1) for start, _ in intervals] + [(end, -1) for _, end in intervals]
    active = 0
    maximum = 0
    for _, delta in sorted(events, key=lambda event: (event[0], event[1])):
        active += delta
        maximum = max(maximum, active)
    return maximum


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) and result >= 0 else None


def _digest(value: Any) -> str:
    try:
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = repr(value)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "AlphaApolloComBEEReflectionLM",
    "build_reflection_template",
    "contextualize_reflection_template",
    "validate_reflection_templates",
]
