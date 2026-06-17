---
phase: 01-contracts-scaffolding
reviewed: 2026-06-08T12:54:59Z
depth: deep
files_reviewed: 13
files_reviewed_list:
  - alphaapollo/schema/enums.py
  - alphaapollo/schema/refs.py
  - alphaapollo/schema/models.py
  - alphaapollo/schema/events.py
  - alphaapollo/schema/export.py
  - alphaapollo/schema/ingest.py
  - alphaapollo/schema/__init__.py
  - alphaapollo/schema/snapshots/README.md
  - tests/schema/conftest.py
  - tests/schema/test_validation.py
  - tests/schema/test_round_trip.py
  - tests/schema/test_ingest.py
  - tests/schema/test_emission_map.py
  - tests/schema/test_json_schema_drift.py
  - tests/schema/test_registry.py
findings:
  critical: 0
  warning: 5
  info: 7
  total: 12
status: issues_found
---

# Phase 1: Code Review Report

**Reviewed:** 2026-06-08T12:54:59Z
**Depth:** deep
**Files Reviewed:** 13 source + 14 schema-snapshot JSON (sanity only)
**Status:** issues_found

## Summary

Phase 1 lands the frozen HLD §3 cross-module bus (`alphaapollo/schema/`) as strict
Pydantic v2 contracts, the §5.7/§5.8 lifecycle event skeleton, a JSON-Schema
drift-guard, and an offline dataset-ingest proof. The work is high quality: the
50-test suite passes, the hard invariants hold (XCUT-02 verified — **zero** verl/
third_party imports under `alphaapollo/schema/` and `tests/schema/`; import direction
enums → refs → models → events → `__init__` is clean and acyclic; `TrajectoryEventType`
== 16 members; `LifecycleEvent` == 43 members; `Budget` field set unchanged), and the
OQ-2 Budget mapping is correctly carried in `per_branch_caps` without mutating the frozen
contract. The drift-guard has teeth (`test_drift_detected_on_synthetic_mismatch`), and
round-trip + validation-rejection tests genuinely assert the invariants rather than
rubber-stamping them.

No BLOCKER/Critical issues found. The findings below are correctness gaps in
edge-case handling (boolean-int coercion, NaN/negative budget fractions, unbounded
probability fields) and a few robustness/test-hygiene concerns. None block the phase
gate, but several are worth fixing before downstream phases build on these contracts —
the whole point of a frozen bus is that the validators be tight now, because loosening
them later is cheap but tightening them is a breaking change.

## Warnings

### WR-01: `trust_level` / int Budget caps silently accept Python `bool`

**File:** `alphaapollo/schema/models.py:46`, `:126`
**Issue:** `TrustLevel = Annotated[int, Field(ge=0, le=4)]` and `max_tool_calls:
Annotated[int, Field(ge=0)] | None` accept `True`/`False` because `bool` is a subclass
of `int` and Pydantic v2 (in lax/non-strict mode, which is the default here) coerces
`True -> 1`, `False -> 0`. Verified at runtime:
`VerifierResult(..., trust_level=True)` yields `trust_level == 1`;
`Budget(max_tool_calls=True)` yields `1`. For a *frozen* trust/budget bus this is a
correctness hazard: a buggy upstream that passes a boolean where an int is expected gets
a silently-wrong value instead of a fail-loud `ValidationError`, contradicting the
"fail loud" convention the registry already follows.
**Fix:** Either enable strict int coercion on these fields or add a `bool`-reject
validator. Minimal strict approach:
```python
from pydantic import StrictInt
TrustLevel = Annotated[StrictInt, Field(ge=0, le=4)]
# and for Budget int caps:
max_tool_calls: Annotated[StrictInt, Field(ge=0)] | None = None
```
(Confirm strict mode does not break the JSON round-trip, which deserializes ints from
JSON numbers — it should not, since JSON ints decode to Python `int`, not `bool`.)
If full strictness is undesired, add a field/model validator that raises when
`isinstance(value, bool)`.

### WR-02: `is_exhausted` returns False for NaN `budget_consumed_fraction`

**File:** `alphaapollo/schema/models.py:103-106`
**Issue:** `is_exhausted` is `self.budget_consumed_fraction >= 1.0`. If
`budget_consumed_fraction` is `NaN` (verified: `CostProgressRecord(
budget_consumed_fraction=float('nan')).is_exhausted` returns `False`), the budget guard
silently reports "not exhausted" forever. Since this property is the B-exhaustion
signal that the entire "fixed compute budget B is a hard constraint" north-star depends
on, a NaN sneaking in (e.g. from a `0/0` fraction computation upstream) defeats the hard
cap with no error. `float` fields also accept `inf` and `nan` by default in Pydantic v2.
**Fix:** Reject non-finite floats on the budget-bearing fields, or make the guard
NaN-safe. Field-level rejection is cleanest:
```python
from pydantic import Field
import math
# add a validator:
@field_validator("budget_consumed_fraction")
@classmethod
def _finite(cls, v: float) -> float:
    if not math.isfinite(v):
        raise ValueError("budget_consumed_fraction must be finite")
    return v
```
Or use `Field(allow_inf_nan=False)` on the float caps/fractions. At minimum, document
that callers must pre-sanitize.

### WR-03: `score` and `false_positive_risk` are unbounded floats

**File:** `alphaapollo/schema/models.py:210`, `:213`
**Issue:** `VerifierResult.score: float` and `false_positive_risk: float = 0.0` carry no
range constraint. Verified: `score=-99.0, false_positive_risk=5.0` validates cleanly.
`false_positive_risk` is semantically a probability (should be `0..1`) and `score` for a
verifier verdict is almost certainly bounded too. On a frozen bus, downstream verifier
composition (Phase 2 `VerifierGraph`, weighted mode) will assume sane ranges; an
out-of-range value will produce silently-wrong aggregate trust. The same applies to
`BranchState.priority` / `est_value_of_continuation` and `SolutionPackage.confidence`
(probability-like, unconstrained).
**Fix:** Constrain the probability-semantics fields now while the contract is being
frozen:
```python
false_positive_risk: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
confidence: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
```
If `score` is intentionally domain-specific/unbounded, add a one-line comment saying so
to distinguish "deliberately open" from "forgot to constrain."

### WR-04: AIME exact-match success_criteria is string-built without validating answer shape

**File:** `alphaapollo/schema/ingest.py:121-133`
**Issue:** `success_criteria=[f"final_answer == {answer}"]` interpolates the raw
snapshot `answer` string directly. The current committed snapshot is clean (all 30
answers are integer strings, verified), but the constraints comment promises
"integer in 0..999" while the code never checks that `answer` actually is an integer in
range — it only checks non-empty. If a future regenerated snapshot (the README documents
the regen path) carried an answer like `"204 (mod something)"` or an empty-after-strip
artifact, the criterion string would be silently malformed and the Phase 2 verifier that
parses `final_answer == <rhs>` could mis-evaluate. The `_AIME_ANSWER_KEYS` fallback
order also includes `"solution"`, which in many AIME datasets is a *worked solution*
prose blob, not the final integer — if `answer` were ever absent, the criterion would
embed an entire solution paragraph.
**Fix:** Validate the parsed answer matches the promised shape before building the
criterion, failing loud on violation:
```python
if not re.fullmatch(r"-?\d+", answer):
    raise ValueError(f"AIME answer not an integer: {answer!r} (id={record.get('id')!r})")
ival = int(answer)
if not 0 <= ival <= 999:
    raise ValueError(f"AIME answer out of 0..999: {ival} (id={record.get('id')!r})")
```
Also reconsider whether `"solution"` belongs in `_AIME_ANSWER_KEYS` given its prose risk.

### WR-05: Drift-guard test mutates a committed file with no crash-safe restore

**File:** `tests/schema/test_json_schema_drift.py:60-76`
**Issue:** `test_drift_detected_on_synthetic_mismatch` writes a tampered
`solution_package.json` to the real committed snapshot path, relying on a `finally`
block to restore the original. If the test process is killed (SIGKILL, OOM, CI timeout)
between the `write_text(tampered)` and the `finally`, the repository is left with a
corrupted committed snapshot containing `"__injected_drift__": true`, which then fails
every subsequent drift test until manually reverted. The same file-mutation pattern is
the exact threat (T-02-01: "never hand-edit snapshots") the guard exists to prevent — the
test itself does the forbidden edit.
**Fix:** Tamper a temp copy, not the committed file. Point the in-memory comparison at a
copied directory, or assert drift by directly comparing the live schema against a
mutated in-memory dict rather than round-tripping through the committed path:
```python
live = export_schemas(write=False)["solution_package"]
tampered = {**live, "__injected_drift__": True}
assert tampered != live  # or run the diff logic against tampered without touching disk
```
This keeps the "guard has teeth" assertion without ever writing to a tracked file.

## Info

### IN-01: `network` pytest mark is unregistered

**File:** `tests/schema/test_ingest.py:115`
**Issue:** `@pytest.mark.network` is used but not registered in `pyproject.toml`
(confirmed: no `[tool.pytest.ini_options] markers` entry). Pytest emits
`PytestUnknownMarkWarning`. If the project ever enables `--strict-markers` (a common CI
hardening), collection will hard-error.
**Fix:** Register the mark in `pyproject.toml`:
```toml
[tool.pytest.ini_options]
markers = ["network: test requires live network / HuggingFace access"]
```

### IN-02: Module-level mutable `_STANDARD_BUDGET` singleton

**File:** `alphaapollo/schema/ingest.py:58-61`
**Issue:** `_STANDARD_BUDGET` is a single shared `Budget` instance. The loaders correctly
`model_copy(deep=True)` it per spec (good — no aliasing), but the bare module-level
mutable model is an aliasing footgun for any future caller who references
`_STANDARD_BUDGET` directly and mutates `per_branch_caps` (the dict is shared by
reference until deep-copied). `test_standard_budget_mapping_frozen` asserts against the
singleton directly.
**Fix:** Either make it a factory (`def _standard_budget() -> Budget: ...`, mirroring the
conftest `_make_standard_budget`) or document that the only safe access is via the
deep-copy the loaders perform. Low priority since current call sites are correct.

### IN-03: Local imports inside `make_problem_session`

**File:** `alphaapollo/schema/ingest.py:179-180`
**Issue:** `import hashlib` and `from datetime import datetime, timezone` are inside the
function body. There is no import-cycle or heavy-dependency reason here (both are stdlib),
so this just hides the dependency and slightly muddies the module's import surface.
**Fix:** Hoist both to the module top with the other stdlib imports.

### IN-04: Emission-map representative-value choices are lossy but only spot-checked

**File:** `alphaapollo/schema/events.py:185,193,205,211,215,217,220`
**Issue:** Several `LIFECYCLE_EMITS_TRAJECTORY` rows pick one "representative" emission
where §5.7 lists alternatives (`tool_result -> ToolCalled` [alt ToolFailed];
`verifier_result -> VerifierPassed` [alt VerifierFailed/ClaimVerified];
`verify_end -> ArtifactGenerated`; `revise_plan -> ASSUMPTION_CHANGED`). These are
documented inline and Phase 3 owns runtime selection, but `test_emission_spot_checks`
only pins a subset, so a future accidental edit to an unpinned representative row
(e.g. `propose_end`, `session_close`) would not be caught. This is a frozen-bus column.
**Fix:** Consider snapshotting the *entire* map (all 43 key→value pairs) the way
`EXPECTED_LIFECYCLE_VALUES` snapshots the full enum, so any representative-value drift
fails the gate, not just the spot-checked rows.

### IN-05: `HandlerFn = Callable[..., ...]` erases the (event, ctx) signature

**File:** `alphaapollo/schema/events.py:239`
**Issue:** The handler type is `Callable[..., "Veto | Patch | Override | None"]` — the
`...` means no static checking of the `(event, ctx)` arity the docstring promises. Tests
and docstrings consistently use `(event, ctx)`, so the contract is real but untyped.
**Fix:** Once the Phase 3 `ctx` type firms up, narrow to
`Callable[[LifecycleEvent, ContextType], Veto | Patch | Override | None]`. Acceptable to
defer per the documented Phase 1 scope; flagging so it is not forgotten.

### IN-06: `CostProgressRecord.add` does not field-cap `budget_consumed_fraction`

**File:** `alphaapollo/schema/models.py:77-101`
**Issue:** `add()` sums `budget_consumed_fraction` unbounded, so a rolled-up total can
exceed `1.0` (the tests rely on this for `is_exhausted`). That is intentional per the
docstring ("callers cap/derive against Budget as needed"), but it means the field is both
a per-step delta and a running total with different valid ranges depending on context —
an easy source of downstream confusion. Not a bug given the documented contract.
**Fix:** None required; consider renaming or splitting delta-vs-total semantics in a
future contract revision, or add a `clamped_fraction` derived property capped at `1.0`.

### IN-07: Snapshot README records AIME data as research/fair-use, no machine-readable license

**File:** `alphaapollo/schema/snapshots/README.md:15`
**Issue:** The AIME slice license is "Not declared on the HF card ... recorded here as
research / fair-use." This is honestly disclosed and out of code-review scope, but worth
surfacing to the owner as a compliance note for any public release of the vendored data.
**Fix:** Track as a licensing follow-up; no code change.

---

_Reviewed: 2026-06-08T12:54:59Z_
_Reviewer: Claude (gsd-code-reviewer)_
_Depth: deep_
