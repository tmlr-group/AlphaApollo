# Live research-protocol acceptance

On 2026-10-03, the opt-in `hypothesis_loop_v1` composition completed one
native STATE scout and two independent Agent-directed STATE allocations on an
NVIDIA A100-PCIE-40GB. The Agent used registered `codex_via_pi`, GPT-5.6 Sol,
medium thinking. Each Agent session had a configured allowance of 20 tool
attempts. The fixed inference budget allowed exactly three calls with seeds
42, 43 and 44 and 3,000 candidate-cells; each allocation used eight cells per
selected candidate.

| Allocation | Candidates | Candidate-cells | Native sandbox duration | Status |
| --- | ---: | ---: | ---: | --- |
| Scout | 125 | 1,000 | 57.595 s | Completed |
| Agent round 1 | 25 | 200 | 59.108 s | Completed |
| Agent round 2 | 125 | 1,000 | 69.370 s | Completed |

Both research rounds closed after three tool attempts: an immutable plan, one
STATE call and an exact-value interpretation. The ledger records three
completed calls and 2,200 consumed candidate-cells. The final ranking contains
all 125 unique frozen candidates. Two canonical Workflow trajectories and both
Agent input/output records were retained, together with scout request/response,
configuration, journal, STATE artifacts, receipts and final prediction. The
task containers were removed and GPU memory was released after completion.

## Model and runtime identity

- Official model: `arcinstitute/ST-HVG-Replogle`, revision
  `bb6a9562cbbf1fd152df14cc53b4cc7517c77175`, `fewshot/k562`.
- Checkpoint SHA256:
  `c2958735362cbef308ba1de407ba02c1e771c729a96e106cbde75ed3ddde4f41`.
- Model specification digest:
  `86c35d135350352dfad08339b4216773dc01602431c82752581dc9bc0212c692`.
- Upstream STATE revision:
  `cc22e694f9d16b2a817fc91d115d58650b69c745`; all 79 installed upstream Python
  files matched this source snapshot byte-for-byte before the reviewed batch
  manifest patch was applied during the image build.
- Runtime: Python 3.12.15, `arc-state==0.11.1`, `torch==2.7.0+cu126`.
- Runtime image digest in the execution store:
  `sha256:bfab9b1c8f192852697bf6eaddbfe38025fc3d2fc4a055b6c6aff6c8a5c6eb2a`.

Checkpoint, configuration, perturbation axis, gene axis and installed STATE
version passed identity verification inside the image. The operator binding
kept the existing model specification and selected the freshly built immutable
runtime digest. The generic image recipe now uses compatible Python 3.12;
the builder rejects an incompatible runtime before staging its large inputs.

## Validation and admission

The Bio, Environment, sandbox, MCP and external-runtime regression selection
passed 1,192 tests with 16 skips in 51.16 seconds before synchronization with
the latest main. After synchronization, the expanded Bio, Environment, all
Reasoning Runtime and all Workflow selection passed 2,234 tests with 207 skips
in 97.44 seconds. A final 40-test regression selection verified the shared
evidence-only feedback mode and discovery budget in CLI and programmatic
research prompts. The focused protocol/layout selection passed 28 tests.
Ruff checks and formatting, schema export, compilation and whitespace checks
passed. Full operator trajectories and raw matrices remain outside Git;
this report contains aggregate acceptance and content identities.

Full repository collection discovered 4,661 tests and stopped on five Learning
modules that require Torch, which is absent from the host test environment.
Those five test modules match the synchronized main revision. The isolated
STATE image supplies its own tested Torch runtime.

Issue #596 still requests composition and STATE/accounting boundary approvals
from its named reviewers. The live execution criterion is complete.
