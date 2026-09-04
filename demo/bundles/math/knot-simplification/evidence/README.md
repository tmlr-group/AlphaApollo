# Regina knot demo evidence

This directory preserves the unmodified standard-run evidence behind
`../run-data.js`. The run used `qwen3.5-27b` for six model invocations over
Regina's `ExampleLink.monster()` instance.

## Audited outcome

- 6 optimization rounds;
- 5 valid trusted certificate replays;
- 1 invalid round caused by unparseable model output in round 3;
- 5 retained improvements;
- model-driven retained sequence: `10 -> 8 -> 6 -> 5 -> 3 -> 1`;
- 26 tool-call attempts: 21 executed successfully and 5 refused by policy;
- all 8 submitted certificate steps match same-round Agent-observed tool receipts.

The deterministic adapter smoke sequence `10 -> 8 -> 6 -> 5 -> 3 -> 1 -> 0`
is separate evidence and is not presented as model reasoning. The recorded model
run did not actually use a temporary crossing increase; bounded support and
multi-move replay are covered by implementation tests, pending maintainer policy.

## Historical finalizer correction

The immutable raw `workflow_results.jsonl` predates the corrected finalizer and
contains the inaccurate sentence `Completed 6 trusted certificate replays.` The
raw `verification.json` proves that the honest result is 5 valid and 1 invalid.
These raw files were not rewritten.

The checked `run-data.js` is derived from the raw verification record. As parsed
JSON, it adds only these five deterministic summary fields:

- `round_budget=6`
- `optimization_rounds=6`
- `valid_replays=5`
- `invalid_rounds=1`
- `retained_improvements=5`

Current code fixes future finalizer summaries and validates these counts before
publication.

## SHA-256

| Artifact | SHA-256 |
| --- | --- |
| Raw `trajectories.jsonl` before compression | `7ab5640289abcb52f9587d746cd15c68b4861e8c85b665955ffffd9b5788243e` |
| Checked `trajectories.jsonl.gz` | `a6366823261b882cf42d94e94bcc4edaee30ebf15227732be032a26e9451bdb0` |
| Raw `workflow_results.jsonl` | `65e455e8c909d3c52ba41b9bf1cefc1db03a4dd11b919c1072fa58eff0f44a2c` |
| Raw `verification.json` | `a4243308e2a97e707824fbb4eef4d4254f4812ce34c4e31c2a39d967be01b733` |
| Checked `../run-data.js` | `50b53cd52c25fb4c60c98b9c487654958403bc11e7266c1f28dc462a77412b4a` |
