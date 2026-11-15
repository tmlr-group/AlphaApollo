# Opt-in public action feedback (C3 candidate)

`driver.options.action_feedback: true` enables a candidate protocol for single-agent
robotics runs. It changes method identity (`public_action_feedback.v1`). Omitted or
explicitly false preserves the existing tool catalog, response shape, and method
identity. Multi-role Workflow configuration does not expose this switch yet.

Granted action tools gain an optional `expect` annotation. It is validated before
dispatch and removed before the original tool handler receives the request. It does
not alter native actions, grants, controller tolerances, action budgets, deadlines,
VLA instructions, or native scoring. Examples:

```json
{"expect":{"position_m":[0.1,0.0,0.8],"frame":"world","position_tolerance_m":0.005}}
{"expect":{"arm":"left","jaw_opening_m":0.02,"jaw_tolerance_m":0.002}}
{"expect":{"description":"lift the object","grasp":"held"}}
```

The result gains `tool.feedback`, with separate execution, outcome, and attempt
sections. Execution reports acknowledged native deltas, remaining budget and public
stop reason. Missing or inconsistent ACK evidence stays uncertain and does not
fabricate a zero or exact action count. Outcome checks declared positions against
public EEF pose in the same named frame. Named-arm observations require an explicit
arm. Meter aperture can only use an already public, explicitly metric tool receipt;
normalized gripper commands, raw joint positions and measured gap thresholds are not
converted to meters or a grasp verdict. Text-only expectations and absent evidence
remain uncertain. `held` requires an already public explicit held-evidence flag;
command completion, closed fingers and native task success are not held evidence.
No scorer, private predicates, object truth, task source or extra simulator query is
used. Until/stop predicates are not task expectations or success verdicts.

The ledger is local to an initialized Environment/episode. Its fingerprint is SHA256
of the exact declared tool arguments (including expectation and per-call budget),
excluding only the existing episode freshness counter and target-ref freshness
counter. These counters remain unchanged in actual dispatch and private records.
This first slice does not implement the plan's approximate centimeter target
matching, cross-tool semantic equivalence or cross-episode memory. It retains at
most 512 fingerprint groups, 128 full entries and four summaries per group. Eviction
is explicit; old entries may no longer match. Public summaries contain no request
body, artifact path, image, source or raw tool stdout.

A second same-intent, acknowledged incomplete pose action with measured stagnation
(or a tool's public stalled receipt), or a public empty grasp, adds a warning and
recent summaries **after dispatch**. It never blocks or changes an action. Reached
no-ops and holds are not failures. Ordinary VLA continuation and `set_gripper` calls
are recorded but excluded from this repeat-failure heuristic. Missing measurements
and unknown ACKs do not count as definite failure. Physical progress is conservative:
any measured pose progress prevents a no-progress inference; incomplete pose evidence
cannot prove stagnation. An unmet expectation by itself is not repeated-failure proof.

The normal Core schema and direct Python cross-field validation apply. Installed Pi
may normalize JSON booleans to numbers for numeric schema fields before Environment
validation; this feature does not claim to reject the original pre-normalized JSON
boolean throughout that external path. Continuous values are never inferred as a
legacy boolean gripper state.

This is a CPU-qualified candidate, not deployed into existing frozen experiments.
No benchmark gain, held/empty classifier accuracy or completed P0 is established.

A preflight or zero-native-step request is not an executed physical failure.
`execution.action_executed` is true only for a positive, confirmed native delta;
it is false for known zero-step or pre-dispatch rejection, and null for uncertain
ACK evidence. Check-only returns `checked`, a confirmed cancellation returns
`cancelled`, zero-step refusal stays `rejected`, and a successful zero-step no-op
returns `not_executed`. Public stop reasons and actual counters remain intact.
A contradictory positive-step check-only receipt remains uncertain.
`outcome.basis` distinguishes `after_execution` from `current_measurement` and
`unavailable`. A matching current pose during preflight is a measurement, not proof
that the requested action executed. Check-only, cancellation, zero native delta,
and unknown ACK evidence never contribute a definite physical failure or warning.
