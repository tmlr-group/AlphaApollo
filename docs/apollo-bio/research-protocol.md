# Evidence-checked STATE research rounds

Run the opt-in version 3 composition with:

```bash
python -m examples.bio.run_gene_discovery --config examples/bio/configs/research_protocol.yaml
```

The example uses one scout and exactly two Agent-directed STATE calls. Set
`experiment.task.rounds`, `inference_budget.max_state_calls` and its unique
`seed_schedule` consistently; the scout counts as one round. Existing
candidate-cell and per-candidate caps remain enforced by the inference ledger.

`research_protocol.max_tool_calls_per_inference` defaults to 20 and accepts
3–1000 attempts. Each Agent round gets a fresh external session. Plan, STATE,
interpretation and rejected attempts share the configured allowance. Increasing
that allowance never increases STATE calls. Select any combination of supported
adaptive tools in `experiment.tools`: artifact access, response analysis, ranking,
matrix inspection, feature lookup, QC, DE, pathway enrichment and database retrieval.
Include `state_predict`; the two record tools are automatically resolved without
duplicates. Analysis and retrieval tools require their existing bindings. Unknown
tools and evaluator tools are rejected before execution.

Analysis and retrieval may run before planning and after STATE, sharing the same
attempt budget. Fresh sessions receive prior completed STATE artifact grants for
cross-round analysis. Database preflight, cache, rate limits, retries and replay
use the existing retrieval configuration. The example inherits the database
configuration from `gene_discovery.yaml`.

Research prompts always use evidence-only feedback and declare the requested
discovery-budget count, including when called through the standard CLI.

The Agent locks a hypothesis, ordered candidate allocation, expected observation
and falsification condition before execution. Only one STATE claim succeeds.
Interpretation must cite 1–20 distinct allocated candidates, the current response
manifest and exact finite numeric effects. Incorrect claims may be corrected
within the remaining tool allowance. A completed interpretation closes the round
before the next session opens. Incomplete rounds stop final evaluation.

The single private `research-rounds.json` is locked and atomically replaced.
Public notebooks omit transport nonces and execution claims. Explanatory fields
are limited to 2,000 characters, each private round to 16 KiB and the entire
notebook to 128 KiB. Oversized updates fail without truncating existing history.
Successful inference remains charged after response-publication failure;
unknown outcomes require inspection instead of automatic STATE replay.

## Retained run evidence

| Content | Existing owner / retained file |
| --- | --- |
| Resolved configuration and identity | `resolved-config.yaml`, `config-digest.txt`; six-tool runs retain `resolved-tool-bundle.json` |
| Model input, requests, responses, available reasoning, usage and runtime metadata | `agent-audit/**/trajectory/workflow-step-*.json`, canonical Workflow recorder |
| Complete tool calls, responses and artifact references | Canonical Agent turns and Environment transitions; scout in `scout-trajectory.json` |
| STATE input/output hashes, receipts, matrices and effects | `tool-artifacts/`, `inference-budget.json` and bound round records |
| Accepted plans and checked interpretations | `research-rounds.json`; sanitized records in `demo_run.json` |
| Complete final ranking and aggregate results | `demo_run.json` → `final_prediction`, `comparison` |

Trajectories are saved before proposal parsing, including timeout results and
invalid final answers. Provider-exposed reasoning is retained when supplied;
an absent provider field is represented as absent. Environment/authentication
variables are not copied into exported configuration. Operator evidence stays
local; protected evaluator labels are excluded from Agent inputs.

Configurations without `research_protocol` retain their supported version 3
projection and digest. Fixed-call inference accounting and database cache,
rate-limiting, bounded retry and offline replay remain under their existing owners.
