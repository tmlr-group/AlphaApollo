"""Opening physical-form routing from task instruction text alone.

Classifies a robotics task at episode start into either:
- ``programmatic_geometry``: discrete rigid-body pick/place, stacking, insertion,
  hanging, pressing, sorting, or rigid-hinge manipulation suited to stereo
  ``locate`` and scripted SE(3) programs.
- ``vla``: non-rigid/deformable manipulation, continuous fluid/granular pouring,
  or continuous tabletop non-pick contact (pushing/sliding/sweeping/wiping)
  suited to a pluggable closed-loop visuomotor policy (VLA).

Implementation note: this is a deterministic rule-based physical-cue classifier
(verb/noun/guard-clause patterns validated offline on the 42 RoboDojo task
descriptions). It does not read task IDs (any trailing ``Scoring:`` block and
``snake_case`` identifiers are stripped before matching, and passive failure
conditionals or prohibitive guard clauses are masked), while its generalization
coverage is naturally bounded by its physical-cue lexicon.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "PHYSICAL_FORM_ROUTER_VERSION",
    "PHYSICAL_FORM_ROUTING_MODES",
    "PhysicalFormRouteDecision",
    "PhysicalFormRoutingConfig",
    "ROUTE_PROGRAMMATIC_GEOMETRY",
    "ROUTE_VLA",
    "classify_opening_physical_form",
    "has_deformable_material_cue",
    "parse_physical_form_routing_config",
    "resolve_opening_route",
]

ROUTE_PROGRAMMATIC_GEOMETRY = "programmatic_geometry"
ROUTE_VLA = "vla"
PHYSICAL_FORM_ROUTER_VERSION = "physical_form_v1"
PHYSICAL_FORM_ROUTING_MODES = frozenset({"advisory", "vla_tool_hint", "vla_direct"})

_TASK_PREFIX_RE = re.compile(r"^\s*Task\s*\([^)]*\)\s*:\s*", re.IGNORECASE)
_DESCRIPTION_HEADING_RE = re.compile(r"^\s*#{1,6}\s+Description\s*(?:\n+|\Z)", re.IGNORECASE)
_SCORING_SECTION_RE = re.compile(
    r"(?:\n|\A)\s*(?:#{1,6}\s+(?:Scoring|Evaluation|Rubric)\b[^\n]*|(?:Scoring|Evaluation|Rubric)\s*:)[\s\S]*$",
    re.IGNORECASE,
)
_SNAKE_CASE_ID_RE = re.compile(r"\b[a-zA-Z0-9]+(?:_[a-zA-Z0-9]+)+\b")
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?:[.!?;]+|\n+)")

_NO_LIFT_FORBID_RE = re.compile(
    r"\b(?:do\s+not|don't|never|must\s+not)\s+"
    r"(?:pick(?:\s+\w+){0,4}\s+up|lift(?:\s+\w+){0,4}\s+(?:it|them|the\b|any\b|\w+))\b"
)
_NO_LIFT_MOTION_WITHOUT_RE = re.compile(
    r"\b(?:move|moving|slide|sliding|push|pushing|shift|shifting|guide|guiding|"
    r"reposition|repositioning|align|aligning|bring|bringing|translate|translating|"
    r"relocate|relocating|transport|transporting|nudge|nudging|scoot|scooting)\b"
    r"[^.]*?\bwithout\s+(?:picking(?:\s+\w+){0,3}\s+up|lifting)\b"
)
_NO_LIFT_KEEP_THROUGHOUT_RE = re.compile(
    r"\bkeep\s+(?:every|each|all|the)\s+[\w\s-]{1,30}?\s+"
    r"(?:supported\s+by\s+the\s+table(?:top)?|on\s+the\s+(?:table|tabletop|desk|surface))\s+throughout\b"
)
_POSITIVE_PICK_LIFT_RE = re.compile(
    r"\b(?:pick(?:\s+\w+){0,4}\s+up|lift(?:\s+\w+){0,4}|raise(?:\s+\w+){0,4})\b"
)

_PROHIBITIVE_SPAN_RE = re.compile(
    r"\b(?:avoid|avoiding|prevent|preventing|refrain\s+from|without|rather\s+than|instead\s+of|"
    r"do\s+not|don't|never|must\s+not|should\s+not|cannot)\b[^,;]*?(?=,|;|\bwhile\b|\bthen\b|$)"
)
_PASSIVE_FAULT_CONDITIONAL_RE = re.compile(
    r"\bif\b[^,;]*?\b(?:is|are|was|were|gets?|becomes?|has\s+been)\b[^,;]*?(?=,|;|$)"
)

_RIGID_HINGED_OBJECT_RE = re.compile(
    r"\b(?:laptop|notebook|lid|box|carton|card|cards|chair|table|stand|mirror|ruler|tray|"
    r"door|drawer|cabinet|cover)\b"
)
_DEFORMABLE_FOLD_VERB_RE = re.compile(
    r"\b(?:fold|folds|folding|unfold|unfolding|refold|refolding)\b"
)
_DEFORMABLE_STRONG_VERB_RE = re.compile(
    r"\b(?:iron|ironing|unwrinkle|de-?wrinkle|drape|draping|crumple|crumpling|"
    r"scrunch|scrunching|untangle|untangling|knot|knotting|braid|braiding|knead|kneading)\b"
)
_DEFORMABLE_CONTEXT_VERB_RE = re.compile(
    r"\b(?:smooth(?:ing)?|flatten(?:ing)?|tuck(?:ing|ed)?\s+in|stretch(?:ing)?|tie|tying|untie|untying)\b"
)
_DEFORMABLE_CLOTH_NOUN_RE = re.compile(
    r"\b(?:cloth|clothes|clothing|garment|fabric|textile|towel|washcloth|rag|napkin|"
    r"shirt|t-?shirt|sweater|hoodie|jacket|coat|pants|trousers|shorts|dress|skirt|"
    r"sock|socks|sleeve|sleeves|cuff|cuffs|hem|hems|blanket|sheet|bedsheet|linen|apron|scarf|"
    r"sponge|dough|clay|putty)\b"
)
_DEFORMABLE_CLOTH_MANIP_RE = re.compile(
    r"\b(?:fold|folds|folding|unfold|tuck|tucked|tucking|drape|draping|smooth|smoothing|"
    r"flatten|flattening|roll|rolling|hang|hanging|lay\s+flat|spread|spreading|"
    r"wrinkle|wrinkled|untwisted|untwist|iron|ironing|stretch|stretching)\b"
)
_DEFORMABLE_1D_NOUN_RE = re.compile(
    r"\b(?:rope|string|yarn|ribbon|shoelace|laces|cable|wire|cord)\b"
)
_DEFORMABLE_1D_ACTION_RE = re.compile(
    r"\b(?:untangle|tie|tying|untie|knot|coil|coiling|wrap|wrapping|braid|loop|route|"
    r"fold|stretch|pull\s+taut|wind)\b"
)

_DISCRETE_ACTUATOR_OBJECT_RE = re.compile(
    r"\b(?:push|pushes|pushing|shove|shoving|nudge|nudging)\s+"
    r"(?:down\s+)?(?:on\s+)?(?:the\s+)?(?:\w+\s+){0,2}"
    r"(?:button|buttons|switch|switches|lever|levers|key|keys|pedal|bell|latch|drawer|door)\b"
)
_PLANAR_PUSH_VERB_RE = re.compile(
    r"\b(?:push|pushes|pushing|shove|shoving|nudge|nudging|"
    r"slide|slides|sliding|scoot|scooting|glide|gliding|drag|dragging)\b"
)
_SWEEP_WIPE_ACTION_RE = re.compile(
    r"\b(?:sweep|sweeps|sweeping|wipe|wipes|wiping|scrub|scrubs|scrubbing|"
    r"mop|mops|mopping|squeegee|squeegeeing|scrape|scraping|rake|raking)\b"
)
_SWEEP_WIPE_TOOL_RE = re.compile(r"\b(?:dustpan|broom|squeegee|mop|wiper|duster)\b")
_BRUSH_SURFACE_VERB_RE = re.compile(
    r"\bbrush(?:es|ing)?\s+(?:all\s+|the\s+)?(?:crumbs|debris|dust|dirt|mess|spills?|"
    r"blocks?|objects?|pieces?)\s+(?:off|into|away|across|from)\b"
)

_POUR_VERB_RE = re.compile(
    r"\b(?:pour|pours|pouring|poured|decant|decants|decanting|ladle|ladling|"
    r"drizzle|drizzling|sprinkle|sprinkling|siphon|siphoning)\b"
)
_COMPOUND_RIGID_CONTAINER_RE = re.compile(
    r"\b(?:water|milk|juice|oil|coffee|tea|soup|sauce|syrup|drink|beverage|liquid|"
    r"sand|rice|flour|sugar|salt)\s+"
    r"(?:bottle|bottles|jug|jugs|carton|cartons|can|cans|jar|jars|cup|cups|mug|mugs|"
    r"glass|glasses|pitcher|pitchers|kettle|kettles|pot|pots|bowl|bowls|bag|bags|"
    r"box|boxes|container|containers|dispenser)\b"
)
_FLUID_GRANULAR_TRANSFER_RE = re.compile(
    r"\b(?:transfer|empty|drain|tip|tilt|scoop|dispense)\b[^,;]*?"
    r"\b(?:liquid|water|juice|milk|coffee|tea|beverage|soup|oil|syrup|sauce|"
    r"sand|rice|grain|grains|granular|powder|flour|sugar|salt|beans|pellets|beads|marbles)\b"
    r"|\b(?:liquid|water|juice|milk|coffee|tea|soup|oil|syrup|sauce|sand|rice|beans|powder)\b"
    r"[^,;]*?\b(?:flowing|stream|into\s+the\s+(?:cup|glass|bowl|mug|vase|jug|pitcher|container|beaker))\b"
)

_RIGID_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pick_and_place",
        re.compile(
            r"\b(?:pick(?:\s+\w+){0,3}\s+up|place|put|transfer|move|pack|deposit|"
            r"arrange|exchange|swap|draw)\b"
        ),
    ),
    ("stack_or_nest", re.compile(r"\b(?:stack|stacking|tower|nest|nesting|layer)\b")),
    (
        "insert_or_fasten",
        re.compile(
            r"\b(?:insert|seat|seated|plug(?:ged)?\s+in|slot|socket|recess|"
            r"screw|fasten|threads|keyhole)\b"
        ),
    ),
    ("hang_or_suspend", re.compile(r"\b(?:hang|hung|suspended|cradle|rack)\b")),
    (
        "press_or_strike",
        re.compile(r"\b(?:press|depression|button|lever|strike|strikes|mallet|xylophone)\b"),
    ),
    (
        "sort_or_classify",
        re.compile(
            r"\b(?:classify|category|categories|sort|descending|smallest|largest|equation|order)\b"
        ),
    ),
    ("cover_or_close", re.compile(r"\b(?:cover|uncover|close|closing|lid)\b")),
    ("conveyor_dynamic", re.compile(r"\b(?:conveyor)\b")),
)


@dataclass(frozen=True, slots=True)
class PhysicalFormRoutingConfig:
    """Validated opt-in driver configuration for opening physical-form routing."""

    mode: str = "advisory"
    publish_in_observation: bool = False
    allow_vla_fallback: bool = True

    def identity(self) -> dict[str, Any]:
        return {
            "protocol": PHYSICAL_FORM_ROUTER_VERSION,
            "mode": self.mode,
            "publish_in_observation": self.publish_in_observation,
            "allow_vla_fallback": self.allow_vla_fallback,
        }


def parse_physical_form_routing_config(
    raw: Any, *, where: str = "driver.options.physical_form_routing"
) -> PhysicalFormRoutingConfig | None:
    """Validate ``driver.options.physical_form_routing``; return ``None`` when disabled."""

    if raw is None or raw is False:
        return None
    if raw is True:
        return PhysicalFormRoutingConfig()
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where} must be a boolean or mapping")
    allowed = {"enabled", "mode", "publish_in_observation", "allow_vla_fallback"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{where} has unsupported option(s): {', '.join(unknown)}")
    enabled = raw.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError(f"{where}.enabled must be a boolean")
    if not enabled:
        return None
    mode = raw.get("mode", "advisory")
    if not isinstance(mode, str) or mode not in PHYSICAL_FORM_ROUTING_MODES:
        raise ValueError(
            f"{where}.mode must be one of {', '.join(sorted(PHYSICAL_FORM_ROUTING_MODES))}"
        )
    default_publish = mode == "vla_tool_hint"
    publish = raw.get("publish_in_observation", default_publish)
    if type(publish) is not bool:
        raise ValueError(f"{where}.publish_in_observation must be a boolean")
    allow_fallback = raw.get("allow_vla_fallback", True)
    if type(allow_fallback) is not bool:
        raise ValueError(f"{where}.allow_vla_fallback must be a boolean")
    return PhysicalFormRoutingConfig(
        mode=mode,
        publish_in_observation=publish,
        allow_vla_fallback=allow_fallback,
    )


@dataclass(frozen=True, slots=True)
class PhysicalFormRouteDecision:
    route: str
    regime: str
    matched_cues: tuple[str, ...]
    rigid_cues: tuple[str, ...]
    stripped_scoring: bool
    guard_clauses_masked: int
    version: str = PHYSICAL_FORM_ROUTER_VERSION

    def to_evidence(
        self,
        *,
        mode: str,
        vla_available: bool,
        effective_route: str,
        dispatch: str,
        fallback_reason: str | None = None,
    ) -> dict[str, Any]:
        return {
            "version": self.version,
            "mode": mode,
            "classified_route": self.route,
            "effective_route": effective_route,
            "dispatch": dispatch,
            "vla_available": vla_available,
            "fallback_reason": fallback_reason,
            "regime": self.regime,
            "matched_cues": list(self.matched_cues),
            "rigid_cues": list(self.rigid_cues),
            "stripped_scoring": self.stripped_scoring,
            "guard_clauses_masked": self.guard_clauses_masked,
        }

    def public_observation_hint(self, *, vla_available: bool) -> dict[str, Any]:
        return {
            "route": self.route,
            "regime": self.regime,
            "vla_available": vla_available,
            "recommended_mode": (
                "vla_act"
                if (self.route == ROUTE_VLA and vla_available)
                else ROUTE_PROGRAMMATIC_GEOMETRY
            ),
        }


def _normalize_text(instruction: str) -> tuple[str, bool]:
    text = (
        instruction.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    text = _TASK_PREFIX_RE.sub("", text, count=1)
    text = _DESCRIPTION_HEADING_RE.sub("", text, count=1)
    stripped_scoring = bool(_SCORING_SECTION_RE.search(text))
    text = _SCORING_SECTION_RE.sub("", text)
    text = _SNAKE_CASE_ID_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip().lower()
    return text, stripped_scoring


def has_deformable_material_cue(instruction: str) -> bool:
    """Return True when the instruction mentions cloth/soft/1D deformable material nouns.

    Used by ``WorkflowTelemetryController`` to suppress rigid jaw-opening alerts even on
    pick-and-place instructions involving cloth/soft objects (e.g., picking up a towel).
    """

    if not isinstance(instruction, str) or not instruction.strip():
        return False
    normalized, _ = _normalize_text(instruction)
    for sentence in _SENTENCE_SPLIT_RE.split(normalized):
        cleaned = _PASSIVE_FAULT_CONDITIONAL_RE.sub(" ", sentence)
        cleaned = _PROHIBITIVE_SPAN_RE.sub(" ", cleaned)
        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
        if cleaned and (
            _DEFORMABLE_CLOTH_NOUN_RE.search(cleaned) or _DEFORMABLE_1D_NOUN_RE.search(cleaned)
        ):
            return True
    return False


def classify_opening_physical_form(instruction: str) -> PhysicalFormRouteDecision:
    """Classify a task's physical manipulation regime from its instruction text."""

    if not isinstance(instruction, str) or not instruction.strip():
        return PhysicalFormRouteDecision(
            route=ROUTE_PROGRAMMATIC_GEOMETRY,
            regime="rigid_body_geometry",
            matched_cues=(),
            rigid_cues=(),
            stripped_scoring=False,
            guard_clauses_masked=0,
        )

    normalized, stripped_scoring = _normalize_text(instruction)
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(normalized) if s.strip()]

    deformable_cues: list[str] = []
    surface_contact_cues: list[str] = []
    pouring_cues: list[str] = []
    rigid_cues_set: set[str] = set()
    forbid_pick_seen = False
    has_positive_pick_lift = False
    guard_clauses_masked = 0

    for sentence in sentences:
        non_fault = _PASSIVE_FAULT_CONDITIONAL_RE.sub(" ", sentence)
        if _NO_LIFT_MOTION_WITHOUT_RE.search(non_fault):
            surface_contact_cues.append("no_lift:motion_without_lifting")
        if _NO_LIFT_KEEP_THROUGHOUT_RE.search(non_fault):
            surface_contact_cues.append("no_lift:keep_table_supported_throughout")
        if _NO_LIFT_FORBID_RE.search(non_fault):
            forbid_pick_seen = True

        cleaned, n_fault = _PASSIVE_FAULT_CONDITIONAL_RE.subn(" ", sentence)
        cleaned, n_prohib = _PROHIBITIVE_SPAN_RE.subn(" ", cleaned)
        guard_clauses_masked += n_fault + n_prohib
        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
        if not cleaned:
            continue

        if _POSITIVE_PICK_LIFT_RE.search(cleaned):
            has_positive_pick_lift = True

        # Regime 1: Deformable / Cloth / Flexible 1D Media
        has_cloth = bool(_DEFORMABLE_CLOTH_NOUN_RE.search(cleaned))
        has_1d = bool(_DEFORMABLE_1D_NOUN_RE.search(cleaned))
        if _DEFORMABLE_FOLD_VERB_RE.search(cleaned) and (
            has_cloth or not _RIGID_HINGED_OBJECT_RE.search(cleaned)
        ):
            deformable_cues.append("deformable:fold_action")
        if match := _DEFORMABLE_STRONG_VERB_RE.search(cleaned):
            deformable_cues.append(f"deformable:soft_action({match.group(0)})")
        if (match := _DEFORMABLE_CONTEXT_VERB_RE.search(cleaned)) and (has_cloth or has_1d):
            deformable_cues.append(f"deformable:soft_action({match.group(0).split()[0]})")
        if has_1d and _DEFORMABLE_1D_ACTION_RE.search(cleaned):
            deformable_cues.append("deformable:1d_flexible_manipulation")
        if has_cloth and _DEFORMABLE_CLOTH_MANIP_RE.search(cleaned):
            deformable_cues.append("deformable:cloth_media")

        # Regime 2: Continuous Tabletop Surface Contact (non-pick push/slide/sweep/wipe)
        cleaned_no_actuator = _DISCRETE_ACTUATOR_OBJECT_RE.sub(" ", cleaned)
        if match := _PLANAR_PUSH_VERB_RE.search(cleaned_no_actuator):
            surface_contact_cues.append(f"surface_contact:planar_push({match.group(0)})")
        if match := _SWEEP_WIPE_ACTION_RE.search(cleaned):
            surface_contact_cues.append(f"surface_contact:sweep_wipe({match.group(0)})")
        if _BRUSH_SURFACE_VERB_RE.search(cleaned):
            surface_contact_cues.append("surface_contact:brush_debris")
        if match := _SWEEP_WIPE_TOOL_RE.search(cleaned):
            surface_contact_cues.append(f"surface_contact:cleaning_tool({match.group(0)})")

        # Regime 3: Continuous Fluid / Granular Pouring
        if match := _POUR_VERB_RE.search(cleaned):
            pouring_cues.append(f"pouring:pour_verb({match.group(0)})")
        if _FLUID_GRANULAR_TRANSFER_RE.search(_COMPOUND_RIGID_CONTAINER_RE.sub(" ", cleaned)):
            pouring_cues.append("pouring:fluid_granular_transfer")

        for name, pattern in _RIGID_CUES:
            if pattern.search(cleaned):
                rigid_cues_set.add(name)

    if forbid_pick_seen and not has_positive_pick_lift:
        surface_contact_cues.append("no_lift:forbid_pick_or_lift")

    deformable = tuple(dict.fromkeys(deformable_cues))
    surface = tuple(dict.fromkeys(surface_contact_cues))
    pouring = tuple(dict.fromkeys(pouring_cues))
    rigid = tuple(sorted(rigid_cues_set))

    if deformable:
        return PhysicalFormRouteDecision(
            route=ROUTE_VLA,
            regime="deformable_manipulation",
            matched_cues=deformable + pouring + surface,
            rigid_cues=rigid,
            stripped_scoring=stripped_scoring,
            guard_clauses_masked=guard_clauses_masked,
        )
    if pouring:
        return PhysicalFormRouteDecision(
            route=ROUTE_VLA,
            regime="fluid_granular_pouring",
            matched_cues=pouring + surface,
            rigid_cues=rigid,
            stripped_scoring=stripped_scoring,
            guard_clauses_masked=guard_clauses_masked,
        )
    if surface:
        return PhysicalFormRouteDecision(
            route=ROUTE_VLA,
            regime="continuous_surface_contact",
            matched_cues=surface,
            rigid_cues=rigid,
            stripped_scoring=stripped_scoring,
            guard_clauses_masked=guard_clauses_masked,
        )
    return PhysicalFormRouteDecision(
        route=ROUTE_PROGRAMMATIC_GEOMETRY,
        regime="rigid_body_geometry",
        matched_cues=(),
        rigid_cues=rigid,
        stripped_scoring=stripped_scoring,
        guard_clauses_masked=guard_clauses_masked,
    )


def resolve_opening_route(
    instruction: str,
    config: PhysicalFormRoutingConfig,
    *,
    vla_available: bool,
) -> tuple[PhysicalFormRouteDecision, dict[str, Any]]:
    """Combine opening physical-form classification with driver availability and mode."""

    decision = classify_opening_physical_form(instruction)
    if decision.route != ROUTE_VLA:
        evidence = decision.to_evidence(
            mode=config.mode,
            vla_available=vla_available,
            effective_route=ROUTE_PROGRAMMATIC_GEOMETRY,
            dispatch="agent_default",
            fallback_reason=None,
        )
        return decision, evidence

    if config.mode == "advisory":
        evidence = decision.to_evidence(
            mode=config.mode,
            vla_available=vla_available,
            effective_route=ROUTE_PROGRAMMATIC_GEOMETRY,
            dispatch="agent_default",
            fallback_reason="advisory_only" if vla_available else "vla_unavailable",
        )
        return decision, evidence

    if not vla_available:
        evidence = decision.to_evidence(
            mode=config.mode,
            vla_available=False,
            effective_route=ROUTE_PROGRAMMATIC_GEOMETRY,
            dispatch="agent_default",
            fallback_reason="vla_unavailable",
        )
        return decision, evidence

    dispatch = "direct_vla_bypass" if config.mode == "vla_direct" else "agent_vla_tool_hint"
    evidence = decision.to_evidence(
        mode=config.mode,
        vla_available=True,
        effective_route=ROUTE_VLA,
        dispatch=dispatch,
        fallback_reason=None,
    )
    return decision, evidence
