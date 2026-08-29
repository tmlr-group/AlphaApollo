# Bio reasoning memory

## Goal

Bio memory should help the next ranking revision choose a better controlled
experiment. It is not a transcript store, a telemetry sink, or a second source
of benchmark labels.

The design follows the harness-v2 separation between ephemeral model context
and durable operational records:

- recall is injected into one proposal prompt and does not mutate trajectory
  context;
- raw agent turns, provider records, tool logs, and telemetry never enter
  memory;
- the coordinator writes memory only after sandbox evaluation and the
  evolution event are durable;
- the memory journal records `write_intent` before the backend effect and
  `write_committed` after it, and replays an interrupted prefix idempotently.

## Architecture: one engine, a Bio adapter

Bio memory runs on the same engine as Math and Robotics rather than a parallel
implementation. `BioMemorySession` is a thin facade over
`WorkflowMemorySession`:

- `BioMemoryAdapter` (the third producer on the `WorkflowMemoryAdapter`
  boundary from #325) owns the Bio-specific decisions: which
  `EvolutionResult` values are authoritative enough to store, how they project
  into a `BioReasoningRecord` entry, and which scope they live under.
- Storage, two-phase journaling, run-scoped crash recovery, and
  semantic/lexical retrieval are the engine's single implementation; Bio adds
  no machinery of its own.
- `WorkflowMemorySession.recall()` — the non-rendering twin of
  `render_context()` — returns structured entries so the Bio facade can keep
  its record-shaped recall interface instead of a rendered prompt block.

The Bio calling conventions (`BioMemoryConfig`, `observe`, `recall`,
`sync_scratchpad`) and the stored entries are unchanged by this convergence;
entry canonical ids are byte-identical to the pre-facade implementation.

## Reasoning record

Each stored entry is a compact, structured comparison:

| Field | Reasoning role |
| --- | --- |
| `objective` | Keeps the fixed optimization target in view. |
| `model_hypothesis` | Records why the model proposed the change; explicitly untrusted. |
| `tested_budget_prefix` | Identifies the exact intervention evaluated under the fixed budget. |
| `moved_into_budget`, `moved_out_of_budget` | Makes the controlled change inspectable. |
| `verified_observation` | Stores sandbox-measured metrics and deltas, not hidden labels. |
| `decision`, `decision_reason` | Separates measured evidence from coordinator policy. |
| `implication` | Tells a later reasoner what to retain or avoid. |
| `artifact_refs` | Provides provenance without copying raw artifacts into model context. |

This shape makes accepted and rejected experiments useful. A rejected prefix
is evidence against repeating the same intervention, not a failed conversation
to replay.

## Scope and benchmark safety

`MemoryScope` contains `namespace_id`, stable `task_id`, and `run_id`.
Evaluator-derived Bio entries use `lifetime=run`, so all three must match.
This prevents validation feedback from one benchmark run leaking into another.
The generic interface supports persistent entries, but workflows must use that
lifetime only for task instructions or facts approved for cross-run reuse.

Mem0 maps the scope to its native fields:

- `user_id = namespace_id`
- `agent_id = task_id`
- `run_id = run_id` for run memory, or `__persistent__` for approved persistent memory

Every write uses `infer=False`. AlphaApollo has already constructed the exact
verified record; an extra LLM extraction would make it lossy and non-replayable.
Search always supplies all three identifiers through Mem0's `filters` argument,
then validates the decoded entry and its canonical digest again.

## Workflow use

Memory is opt-in and memory-off behavior is unchanged. The three modes describe
runtime topology; they are separate from episodic, semantic, and procedural
content categories.

| Mode | Reads | Writes | Intended use |
| --- | --- | --- | --- |
| `off` | None | None | Strict VC/AlphaApollo baseline and ablation. |
| `working` | Run-scoped local semantic index | Durable intent/commit journal | Same-run reasoning without an external framework. |
| `persistent` | Working index plus registered provider | Journal plus provider | Same contract with Mem0 or another memory framework. |

```bash
python examples/bio/run_gene_discovery.py ... --memory-mode off
python examples/bio/run_gene_discovery.py ... --memory-mode working
python examples/bio/run_gene_discovery.py ... \
  --memory-mode working --memory-profile full
python examples/bio/run_gene_discovery.py ... \
  --memory-mode persistent \
  --memory-backend mem0 \
  --memory-backend-config /path/to/mem0.json
```

The Drug CLI accepts the same three flags. Persistent mode requires a backend
configuration and fails before a run starts if the provider is unknown or the
configuration is absent. Install the bundled Mem0 provider and the Bio MCP
bridge with:

```bash
python -m pip install -e ".[bio,mcp,memory]"
```

`--memory-profile` independently selects `semantic`, `semantic_lexical`,
`scratchpad`, or `full`. Under `full`, Bio asks the proposal model to return a
bounded branch scratchpad alongside the ranking. The coordinator journals and
replays it separately from verifier-derived entries: scratchpad text is trusted
only as the model's own notes, while Recall metrics and accept/reject decisions
remain coordinator-verified evidence.

The proposer receives the most relevant structured records and only the last
two aggregate-history observations. It is instructed to treat hypotheses as
untrusted, observations as measured, and rejected tested prefixes as actions
not to repeat.

### Measured Terra smoke

The five-round gene-discovery recipe was run on 2026-08-24 with
`codex-via-pi`, `gpt-5.6-terra`, medium thinking, working mode, and the `full`
profile. The run used provenance-bound real STATE evidence: 76 frozen
candidates, checkpoint SHA-256
`c2958735362cbef308ba1de407ba02c1e771c729a96e106cbde75ed3ddde4f41`,
and response-matrix SHA-256
`a5f4823691ea0065954724e86ae601e07f8a956b9ff14025d070072818999515`.

All five proposals completed, each called only `state_predict` exactly once,
and each inspected all 76 candidates. The model returned and updated the
required scratchpad in every round (225, 205, 219, 236, and 246 characters).
The coordinator committed six verifier-derived records: the accepted seed plus
five rejected controlled prefixes. The seed remained the accepted head at
Recall@Budget and Recall@FDR of 2/3; all five tested disjoint prefixes scored
zero and were rejected by the FDR guardrail. This is execution and memory-path
evidence, not evidence that memory improved scientific accuracy.

The same five-round recipe was run in persistent/full mode on 2026-08-25 with
Mem0 2.0.19, Chroma 1.5.9, and the same real STATE-derived task input. All five
Terra proposals completed and issued one granted `state_predict` call over all
76 candidates. AlphaApollo now filters provider-internal calls from scientific
tool evidence, so only explicitly granted Bio tools are persisted or reported.

Mem0 stored six exact records: the accepted seed and five rejected revisions.
Each round retrieved the previously tested prefixes and returned a new bounded
scratchpad (171, 149, 244, 315, and 266 characters). The journal contains six
write intents and six commits, five non-empty memory retrievals, five
scratchpad reads, and five scratchpad updates. A fresh Mem0 process reopened
Chroma and returned all six records for the original namespace/task/run (one
accepted, five rejected); changing only the run ID returned zero. The seed
remained the head at Recall@Budget=Recall@FDR=2/3, while all five proposed
prefixes scored zero. These results demonstrate real model, MCP tool, recall,
storage, restart persistence, and isolation; they do not demonstrate a quality
improvement.

Legacy real STATE runs created before adjacent inference receipts can be reused
with `--precomputed-state-evidence /path/to/state-tool.json`. This path does not
forge a current receipt: it verifies the source demo provenance, candidate
vocabulary, checkpoint, image identity, finite effects, source-run containment,
and complete response-matrix digest before starting any external model call.

## Provider interface

Bio depends only on the synchronous `SharedMemory` contract:

```python
class SharedMemory(Protocol):
    def write(self, entry: MemoryEntry) -> str: ...
    def query(self, query: str, *, reader: MemoryScope, top_k: int = 5): ...
    def dedup(self, entry: MemoryEntry, *, threshold: float = 0.95) -> bool: ...
```

Mem0 is one registered adapter, not a workflow dependency. A future provider
implements that contract and supplies a configuration factory:

```python
registry = MemoryBackendRegistry()
registry.register("another-framework", AnotherAdapter.from_config)
session = BioMemorySession(config, backends=registry)
```

The factory owns provider-specific authentication, connection, and storage
settings. Bio continues to own scopes, verified record content, durability
ordering, and prompt projection.

## Evaluation

Compare the three AlphaApollo modes with identical candidates, seed, evaluator,
model, reasoning effort, and round budget. Keep the VC seed as the scientific
baseline:

1. VC-only seed;
2. AlphaApollo with memory off;
3. AlphaApollo with working memory;
4. AlphaApollo with persistent memory.

Primary outcome remains Recall@Budget under the Recall@FDR guardrail. Memory is
useful only if repeated prefixes decrease or final/area-under-trajectory recall
improves without label leakage. Backend retrieval quality alone is not evidence
of scientific improvement.

## References

- [pi harness-v2 design](https://github.com/earendil-works/pi/blob/harness-v2/j4/packages/agent/docs/harness-v2.md)
- [AlphaApollo Mem0 persistence research (PR #138)](https://github.com/tmlr-group/AlphaApollo/pull/138)
