# Reasoning memory

AlphaApollo reasoning memory is opt-in. It stores compact, scoped records that
later reasoning steps can inspect; it is not a transcript database and never
receives private scoring labels.

## Shared contract

All backends implement the synchronous `SharedMemory` interface:

```python
class SharedMemory(Protocol):
    def write(self, entry: MemoryEntry) -> str: ...
    def query(self, query: str, *, reader: MemoryScope, top_k: int = 5): ...
    def dedup(self, entry: MemoryEntry, *, threshold: float = 0.95) -> bool: ...
```

`MemoryScope` isolates namespace, task, and run. `MemoryEntry` binds content to
its kind, lifetime, and provenance. Working memory uses a deterministic local
hashing embedder. Persistent mode composes that index with a registered backend;
the bundled Mem0 adapter uses `infer=False` and rejects records whose AlphaApollo
schema, canonical digest, or lifetime metadata is missing or inconsistent.

## Configured Workflow and AIME

Omitting `memory` preserves the current Workflow behavior. Enable same-run,
adapter-driven memory in a RunConfig with:

```yaml
memory:
  mode: working
  profile: full
  top_k: 3
```

Use the same Workflow path with Mem0 and local Chroma by setting:

```yaml
memory:
  mode: persistent
  profile: full
  top_k: 3
  persistent_backend: mem0
  persistent_config:
    llm:
      provider: openai
      config: {model: unused-infer-false, api_key: unused-infer-false}
    embedder:
      provider: huggingface
      config: {model: /path/to/embedding-model}
    vector_store:
      provider: chroma
      config: {collection_name: alphaapollo_memory, path: runs/memory/chroma}
    history_db_path: runs/memory/history.db
    version: v1.1
```

The placeholder LLM is constructed by Mem0 but is not called: AlphaApollo
always writes exact records with `infer=False`. Install the provider with
`python -m pip install -e ".[memory]"`.

Profiles independently select the two recall channels and the branch scratchpad:

| Profile | Semantic | Lexical grep | Scratchpad |
| --- | --- | --- | --- |
| `semantic` | yes | no | no |
| `semantic_lexical` | yes | yes | no |
| `scratchpad` | no | no | yes |
| `full` | yes | yes | yes |

The memory store exposes three retrieval tiers: semantic, lexical, and
procedural. Semantic and lexical share the same scoped `MemoryEntry` snapshot;
the former ranks normalized embeddings and the latter performs deterministic
bounded grep before reciprocal-rank fusion. Procedural is a read-only seam for
a future skill registry and currently returns no entries by default. The
scratchpad is deliberately separate: it is branch-local model-authored working
state, not verifier evidence and not a fourth shared-memory tier.

Lexical recall runs deterministic bounded regex matching over the same
scope-filtered working-memory snapshot; it is fused with semantic ranking by
reciprocal rank, with later corrections winning an exact tie. `full` also
mirrors `.alphaapollo/scratchpad.md` into each external solver workspace and
commits the model-authored notes back to the Workflow journal after a successful
call. Verifier workspaces never receive or update the scratchpad.

Workflow memory ingestion is adapter-driven. `WorkflowMemorySession` observes
every step output through a `WorkflowMemoryAdapter`; the configured adapter may
project it into a `MemoryEntry` or return `None`. The default
`VerificationMemoryAdapter` preserves the verifier-aware behavior used by the
packaged AIME workflows. Other workflow compositions can inject an adapter for
an authoritative environment, test runner, or other domain output without
changing the memory core.

After a verifier result has passed candidate-binding validation, the default
adapter stores this record:

- workflow, input, branch, and verifier step;
- candidate text, candidate reference, and candidate SHA-256;
- normalized `pass`, `fail`, or `inconclusive` verdict;
- bounded verifier feedback.

Before a later agent step, the executor queries only the same input and branch.
Returned entries are appended under `# Workflow memory (untrusted prior
evidence)`. The prompt tells the model that prior outputs and normalized domain
evidence remain fallible. Initial solver calls receive no memory, and verifier
prompts are never modified.

Every write intent, commit, and non-empty retrieval is fsynced to
`<output.directory>/workflow-memory.jsonl`. The journal contains the exact
stored `MemoryEntry`, returned entry IDs, and exact rendered context, making a
live run auditable without copying provider credentials or private gold.

Run the one-problem Codex 5.6 Terra smoke recipe with:

```bash
python -m alphaapollo.workflows.main \
  --config examples/aime/configs/external_codex_terra_memory_smoke.yaml
```

Inspect the evidence with:

```bash
python - <<'PY'
import json
from pathlib import Path

path = Path("runs/external_codex_terra_memory_full_smoke/workflow-memory.jsonl")
for line in path.read_text(encoding="utf-8").splitlines():
    event = json.loads(line)
    print(event["kind"], event.get("entry_id"), event.get("entry_ids"))
PY
```

One smoke run establishes that the model, storage, and recall path executed. It
does not establish an accuracy improvement; that requires matched multi-seed
memory-off and memory-on evaluation.

### Measured Terra smoke

The recipe above was run on 2026-08-24 with Codex CLI 0.147.0. All five
Workflow invocations recorded `external.agent=codex`,
`external.model=gpt-5.6-terra`, a distinct provider thread ID, a non-empty
response, `termination_reason=final`, and `output_truncated=false`:

1. problem analyst;
2. proposer;
3. first verifier;
4. finalizer;
5. certification verifier.

The proposer answered 204 minutes. The first verifier returned `PASS` with the
feedback that the equations, positive solution `s=5/2`, 24-minute coffee time,
and 204-minute total were correct. Memory committed that candidate, its
SHA-256, the normalized verdict, and feedback under entry ID
`416e64e54de2850bacf9dc89b667eb62923f48618a57b749d079a18a93956216`.
The finalizer then recalled exactly that entry through both `semantic` and
`lexical` tiers. The problem analyst also read the initially empty branch
scratchpad and updated it through a real Codex file-change operation with 452
characters of reusable equations, constraints, and checks. Because the first
proposal passed, the Workflow did not take its revise branch.

The certification verifier also returned `PASS`, and the final judgment was
committed as entry
`dff17b06524340f7c9fd96537cd493be56a8b3a9a501758472c95e66e1d1cdf3`.
The command exited zero and the Workflow result was `completed`, selected at
the `certify` step. External Codex trajectories do not expose provider token
usage, so this run provides no token-cost measurement.

The persistent recipe
`examples/aime/configs/external_codex_terra_mem0_smoke.yaml` was also run on
2026-08-25. All five real Codex calls completed with
`external.model=gpt-5.6-terra`; the selected answer was 204. Mem0/Chroma stored
two exact verifier records (the first verification and final certification,
both `PASS`). The finalizer retrieved the first record through semantic and
lexical recall. The journal recorded two write intents, two commits, one
non-empty memory retrieval, three scratchpad reads, and one scratchpad update.
A fresh Mem0 instance reopened the on-disk Chroma collection and returned both
records for the same namespace/task/run, while a different run ID returned
none. This verifies provider persistence and scope isolation, not an accuracy
gain over memory-off.

## Apollo-Bio

Bio ranking workflows additionally support three CLI modes:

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

Install the persistent Bio and MCP provider dependencies with
`python -m pip install -e ".[bio,mcp,memory]"`. Bio writes only after sandbox
evaluation and the evolution event are durable. Its reasoning record separates
the model's untrusted hypothesis from measured Recall@Budget/Recall@FDR
observations, accept/reject policy, and artifact references. See
[`bio-reasoning-memory.md`](bio-reasoning-memory.md) for the domain-specific
record and benchmark-safety rules.
