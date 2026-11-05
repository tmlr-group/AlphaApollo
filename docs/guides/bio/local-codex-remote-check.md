# Remote Harness through a local Codex API: engineering check

Date: 2026-09-30. Governing work: #507 / PR #590.

## Result

The remote `ExternalAgentRuntime` called a loopback-only bridge on the operator's
machine through SSH reverse forwarding. The bridge used Codex App Server 0.159.2
and the existing local Codex login. The actual model was `gpt-6-astra`.
The remote Bio Environment executed all six scientific operations in rootless
containers. The successful episode took **55.54 seconds** and made **six calls**.

| Tool | Observed result |
| --- | --- |
| `response_matrix_inspect` | 18 × 8 float32 CSR matrix; two candidates |
| `feature_lookup` | Both requested features present |
| `anndata_qc` | Both candidates passed; six cells each |
| `differential_expression` | Both candidates analyzed; 16 rows; six basal cells |
| `pathway_enrich` | Six rows; consumed the DE artifact ID returned in this episode |
| `bio_retrieve` | Four constructed records for one candidate; explicit no-match dispositions for the other |

All six calls returned success. The check verified the DE-to-enrichment lineage
from actual call arguments and returned artifacts, not from the model's summary.
Observed item types were user messages, agent messages, and dynamic tool calls;
there were no command-execution, file-change, browser, or subagent items.
No containers remained afterward.

## Transport and authority

This used the documented [Codex App Server dynamic-tool interface](https://developers.openai.com/codex/app-server).
The narrow temporary bridge exposed only one bounded episode and its tool-result
exchange. It did not expose general filesystem, shell, account, or process APIs.
Native execution environments were disabled. Model login credentials stayed local;
SSH carried requests and a separate short-lived bridge capability.

The Harness, canonical Bio Environment, artifact store, and scientific tool
execution ran on the remote Linux host. The full AgentResult was retained through
`IncrementalWorkflowRecorder`; original tool observations and artifacts were kept.
The temporary service, tunnel, and bridge capabilities were removed after testing.

An initial prototype attempt failed before scientific execution because the local
bridge disabled Codex's internal code-mode host. Enabling that internal dispatcher,
while retaining the disabled native environments/tools, allowed the successful retry.
Both attempts were retained; the failed attempt is not counted as a pass.

## Acceptance limit

Inputs were **constructed**, not a captured biological STATE task. The tested
repository implementation was `a00aed7d`; the transport adapter was an isolated
experiment outside the PR's registered session factory. This proves the requested
remote-to-local-Codex-to-remote-tools path works. It does not certify a production
deployment preset, captured-task admission, biological conclusions, or benchmark gains.

The experiment also exposed a CLI completion check that recognized `final` but
not the canonical Environment's `model_output` termination. Commit `7342e71b` adds
that normal completion state while retaining rejection of errors, truncation,
missing tools, and exhausted step budgets. Targeted regression: 16 passed.
