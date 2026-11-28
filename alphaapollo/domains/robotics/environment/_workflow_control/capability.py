# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Capability-driven two-axis task profiling for Workflow V4 closed-loop orchestration.

Replaces rigid-vs-deformable lockouts with an executor-capability taxonomy along two
orthogonal axes derived purely from natural-language task requirements (no task names
or layout IDs):

1. **Symbolic / cognitive load** (``requires_symbolic_reasoning``): reading digits,
   equations, or dynamic language rules; remembering/recalling hidden state or
   demonstrations; turn-taking against an opponent; multi-category semantic sorting;
   or conveyor/temporary-slot planning. Tasks with high symbolic load stay on the
   VLM + programmatic planner (``symbolic_p1_only``) and never escalate whole-task
   control to a memoryless VLA.
2. **Continuous / contact-rich sensorimotor load**:
   - ``opening_vla``: non-symbolic deformable, fluid/granular pouring, or continuous
     tabletop surface-contact manipulation suited to closed-loop VLA from the start.
   - ``precision_contact_hybrid``: non-symbolic tight-tolerance stacking, nesting,
     insertion, mating, fastening, or handle-hanging manipulation. Starts on P1
     geometry, with bounded closed-loop VLA escalation unlocked when open-loop
     execution stalls or cycles without completing.
   - ``rigid_p1_with_severe_fallback``: non-symbolic general rigid pick-and-place.
     Stays on P1 geometry normally; only permits a short bounded VLA rescue on
     catastrophic sustained open-loop failure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from alphaapollo.domains.robotics.environment.physical_form_routing import (
    _PASSIVE_FAULT_CONDITIONAL_RE,
    _PROHIBITIVE_SPAN_RE,
    _SENTENCE_SPLIT_RE,
    _WHITESPACE_RE,
    ROUTE_VLA,
    _normalize_text,
    classify_opening_physical_form,
)

CAPABILITY_ROUTER_VERSION = "capability_profile_v4"

PROFILE_OPENING_VLA = "opening_vla"
PROFILE_PRECISION_CONTACT_HYBRID = "precision_contact_hybrid"
PROFILE_RIGID_SEVERE_FALLBACK = "rigid_p1_with_severe_fallback"
PROFILE_SYMBOLIC_P1_ONLY = "symbolic_p1_only"

_SYMBOLIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "read_instruction_or_symbol",
        re.compile(
            r"\b(?:read\s+the\s+(?:current\s+)?(?:language\s+instruction|number|equation|digit|card|text)|"
            r"digit\s+tiles?|missing\s+number|operator|equation|press\s+count|"
            r"largest\s+possible\s+number|smallest\s+possible\s+number|"
            r"descending\s+order|ascending\s+order|alphabetical)\b"
        ),
    ),
    (
        "memory_or_recall",
        re.compile(
            r"\b(?:remember\s+(?:the|its|their)|recall\s+(?:the|its|their)|"
            r"watch\s+the\s+demonstrator|remain\s+still\s+throughout\s+the\s+demonstration|"
            r"memorize|observe\s+and\s+remember)\b"
        ),
    ),
    (
        "adversary_or_turn_taking",
        re.compile(
            r"\b(?:opponent|alternate\s+turns|discard\s+a\s+|matching\s+triplet|unoccupied\s+cell)\b"
        ),
    ),
    (
        "semantic_classification_or_ordering",
        re.compile(
            r"\b(?:same\s+category|different\s+categories|assigned\s+basket|classify|classified|"
            r"compare\s+the\s+sizes|smallest\s+on\s+the\s+left|"
            r"according\s+to\s+the\s+number\s+of\s+pieces|"
            r"required\s+(?:bottom-to-top|order\s+of|color\s+order)|"
            r"designated\s+target\s+among)\b"
        ),
    ),
    (
        "dynamic_conveyor_or_temporary_swap",
        re.compile(
            r"\b(?:conveyor|display\s+board|temporary\s+position|temporarily\s+stored|exchange\s+them)\b"
        ),
    ),
)

_PRECISION_CONTACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "tight_stacking_or_nesting",
        re.compile(
            r"\b(?:assemble\s+the\s+complete\s+tower|tower\s+from\s+bottom\s+to\s+top|"
            r"stack\s+(?:all|the|every)\b[^.]{0,60}?\b(?:tower|stable|center(?:ed|ing))|"
            r"nest\s+(?:all|the|every)\b[^.]{0,60}?\b(?:stack|bowl)|"
            r"centering\s+each\s+upper|balancing\s+on\s+a\s+rim)\b"
        ),
    ),
    (
        "tight_insertion_or_fastening",
        re.compile(
            r"\b(?:insert\s+(?:the|all|every)\b[^.]{0,50}?\b"
            r"(?:lock|keyhole|socket|opening|openings|slot|rack)|"
            r"deposit\b[^.]{0,40}?\bthrough\s+the\s+slot|"
            r"prongs?\s+to\s+the\s+(?:designated\s+)?socket|"
            r"screw\s+it\s+down|seat\s+the\s+nut|threads|"
            r"hang\s+(?:every|the|all)\b[^.]{0,40}?\bby\s+its\s+handle|"
            r"toaster|bread\s+slices?\s+upright\s+into)\b"
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class CapabilityProfile:
    """Two-axis capability classification and bounded VLA escalation parameters."""

    profile: str
    physical_regime: str
    requires_symbolic_reasoning: bool
    symbolic_cues: tuple[str, ...]
    precision_contact_cues: tuple[str, ...]
    version: str = CAPABILITY_ROUTER_VERSION

    @property
    def escalation_eligible(self) -> bool:
        return self.profile != PROFILE_SYMBOLIC_P1_ONLY

    @property
    def allow_vla_completion(self) -> bool:
        """Whether an actively progressing VLA escalation may run to episode completion.

        When True (``opening_vla``, ``precision_contact_hybrid``), stagnant/errored VLA
        still hands back immediately via ``no_motion`` / ``vla_low_progress``, whereas a
        progressing closed-loop policy is not aborted mid-placement by ``handback_reserve``.
        """

        return self.profile in {PROFILE_OPENING_VLA, PROFILE_PRECISION_CONTACT_HYBRID}

    @property
    def max_escalation_chunks(self) -> int:
        if self.profile in {PROFILE_OPENING_VLA, PROFILE_PRECISION_CONTACT_HYBRID}:
            return 10
        if self.profile == PROFILE_RIGID_SEVERE_FALLBACK:
            return 2
        return 0

    @property
    def fault_trigger_threshold(self) -> int:
        if self.profile == PROFILE_OPENING_VLA:
            return 2
        if self.profile == PROFILE_PRECISION_CONTACT_HYBRID:
            return 4
        if self.profile == PROFILE_RIGID_SEVERE_FALLBACK:
            return 8
        return 999

    @property
    def stall_step_fraction_trigger(self) -> float:
        if self.profile == PROFILE_OPENING_VLA:
            return 0.08
        if self.profile == PROFILE_PRECISION_CONTACT_HYBRID:
            return 0.10
        if self.profile == PROFILE_RIGID_SEVERE_FALLBACK:
            return 0.35
        return 1.0

    @property
    def budget_cycle_fraction_trigger(self) -> float | None:
        if self.profile == PROFILE_OPENING_VLA:
            return 0.15
        if self.profile == PROFILE_PRECISION_CONTACT_HYBRID:
            return 0.35
        return None

    def to_evidence(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "profile": self.profile,
            "physical_regime": self.physical_regime,
            "requires_symbolic_reasoning": self.requires_symbolic_reasoning,
            "escalation_eligible": self.escalation_eligible,
            "symbolic_cues": list(self.symbolic_cues),
            "precision_contact_cues": list(self.precision_contact_cues),
        }


def classify_task_capability(instruction: str) -> CapabilityProfile:
    """Classify task instruction along symbolic-load and contact-precision axes."""

    if not isinstance(instruction, str) or not instruction.strip():
        return CapabilityProfile(
            profile=PROFILE_RIGID_SEVERE_FALLBACK,
            physical_regime="rigid_body_geometry",
            requires_symbolic_reasoning=False,
            symbolic_cues=(),
            precision_contact_cues=(),
        )

    physical = classify_opening_physical_form(instruction)
    normalized, _ = _normalize_text(instruction)
    cleaned_sentences: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(normalized):
        cleaned = _PASSIVE_FAULT_CONDITIONAL_RE.sub(" ", sentence)
        cleaned = _PROHIBITIVE_SPAN_RE.sub(" ", cleaned)
        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
        if cleaned:
            cleaned_sentences.append(cleaned)
    text = ". ".join(cleaned_sentences)

    symbolic_cues = tuple(name for name, pat in _SYMBOLIC_PATTERNS if pat.search(text))
    precision_cues = tuple(name for name, pat in _PRECISION_CONTACT_PATTERNS if pat.search(text))
    requires_symbolic = bool(symbolic_cues)

    if requires_symbolic:
        profile = PROFILE_SYMBOLIC_P1_ONLY
    elif physical.route == ROUTE_VLA:
        profile = PROFILE_OPENING_VLA
    elif precision_cues:
        profile = PROFILE_PRECISION_CONTACT_HYBRID
    else:
        profile = PROFILE_RIGID_SEVERE_FALLBACK

    return CapabilityProfile(
        profile=profile,
        physical_regime=physical.regime,
        requires_symbolic_reasoning=requires_symbolic,
        symbolic_cues=symbolic_cues,
        precision_contact_cues=precision_cues,
    )
