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
verifier-aware memory in a RunConfig with:

```yaml
memory:
  mode: working
  top_k: 3
```

After a verifier result has passed candidate-binding validation, the executor
stores this record:

- workflow, input, branch, and verifier step;
- candidate text, candidate reference, and candidate SHA-256;
- normalized `pass`, `fail`, or `inconclusive` verdict;
- bounded verifier feedback.

Before a later agent step, the executor queries only the same input and branch.
Returned entries are appended under `# Workflow memory (untrusted verifier
evidence)`. The prompt tells the model that candidate reasoning and verifier
feedback remain fallible. Initial solver calls receive no memory, and verifier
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

path = Path("runs/external_codex_terra_memory_smoke/workflow-memory.jsonl")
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
`4ac854cf7349d4ea1cfb1a3366f3215fd6bbd4eb9fd926ca8ef09bfdfd908df9`.
The finalizer then recalled exactly that entry. Because the first proposal
passed, the Workflow did not take its revise branch.

The certification verifier also returned `PASS`, and the final judgment was
committed as entry
`015544724f255e717b77a4cec1d1455c8bb5b89de2b49bfdc289f1f18febcbef`.
The command exited zero and the Workflow result was `completed`, selected at
the `certify` step. External Codex trajectories do not expose provider token
usage, so this run provides no token-cost measurement.

## Apollo-Bio

Bio ranking workflows additionally support three CLI modes:

```bash
python examples/bio/run_gene_discovery.py ... --memory-mode off
python examples/bio/run_gene_discovery.py ... --memory-mode working
python examples/bio/run_gene_discovery.py ... \
  --memory-mode persistent \
  --memory-backend mem0 \
  --memory-backend-config /path/to/mem0.json
```

Install the persistent provider dependencies with
`python -m pip install -e ".[memory]"`. Bio writes only after sandbox evaluation
and the evolution event are durable. Its reasoning record separates the model's
untrusted hypothesis from measured Recall@Budget/Recall@FDR observations,
accept/reject policy, and artifact references. See
[`bio-reasoning-memory.md`](bio-reasoning-memory.md) for the domain-specific
record and benchmark-safety rules.
