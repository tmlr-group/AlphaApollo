# Math Evaluation Results

This page summarizes verified Math evaluation, validation, and recorded replay
results checked into AlphaApollo. Each table states the exact benchmark, split,
model, budget, and whether the run is a full benchmark comparison, a bounded
integration diagnostic, a recorded replay showcase, or a deterministic
evaluator probe.

## 1. Evaluation Scope & Benchmarks

| Benchmark / Suite | Scope & Splits | Primary Metric | Settings & Public Recipes |
| --- | --- | --- | --- |
| **ALE-Bench** | 40 official heuristic optimization tasks (12 interactive; 10 minimize, 30 maximize); 50 public cases/task (2,000 total), 45,600 private cases; official judge `v1.6.1` (`f7d927906dc1dcd860ee086e4560d576438b1354`, C++20, judge version `202301`). | Official private **Performance**, rank, and verdict counts (`AC`, `CE`, `WA`, `TLE`). | [ALE-Bench settings](ale.md), [ALE-Bench adapter](../../../examples/math/ale_bench/README.md), [Apollo+Pi config](../../../examples/math/ale_bench/config_apollo_pi.yaml) |
| **Circle Packing (`circle-packing-26`)** | 26 variable-radius circles in the unit square; evaluated in a rootless, no-network Podman container with independent host-side geometry validation. | Normalized reward `sum(radii) / 2.635` (and direct `sum_radii` for prompt search). | [Circle Packing](../../../examples/math/circle_packing/README.md), [External Agent search](../../../examples/math/circle_packing/EXTERNAL_AGENTS.md), [GEPA + ComBEE protocol](../../guides/integrations/hebe/gepa_combee.md#circle-packing-protocol) |
| **Iterative Math Workflows (8 suites)** | Multi-round held-out algorithm and certificate improvement across Python, CGAL 6.1.1, MATLAB, SageMath, and Regina 7.4 (`steiner`, `robot-routing`, `non-obtuse-mesh`, `jobshop`, `cgal-remeshing`, `matlab-topology`, `sage-spectral`, `knot-simplification`). | Task-specific objective (tree length, collisions/makespan, obtuse count, mesh quality, compliance, algebraic connectivity, crossing count). | [Math examples](../../../examples/math/README.md), [Math tools](../../../examples/math/TOOLS.md), [Recorded replay](../../../examples/basic/replay/README.md) |
| **HorizonMath, AlgoTune & AIME 2026** | Native adapters for HorizonMath (136 public tasks, rev `a138d4fa960027203efd010824f8cbc53f2396d4`), AlgoTune (154 numerical tasks, rev `dff9914c10800c7a031c9e8c3d4d1c8cd1b38906`), and AIME 2026 (`MathArena/aime_2026`). | Official task validity/score, reference speedup (AlgoTune), exact match (AIME). | [HorizonMath](../../../examples/math/horizon_math/README.md), [AlgoTune](../../../examples/math/algotune/README.md), [AIME 2026](../../../examples/math/aime/README.md) |

## 2. Verified Results

### 2.1 Full Benchmark Comparison — ALE-Bench FP8 256K Campaign (Official Private Split)

**Scope**: October–November 2026 official private evaluation on ALE-Bench
(`v1.6.1`, C++20, judge `202301`) with `qwen3.8-27b-fp8`, 262,144-token
context, `temperature=1`, `top_p=0.95`, `top_k=20`, `seed=0`, and thinking
enabled (no separate thinking-token cap). One official private evaluation was
run per task on the final selected candidate; private results never fed back
into solver revisions.

- **Direct**: 1 model call per task, 0 tools, 50 public cases evaluated.
- **Pi**: Pi Coding Agent `1.3.0`, 5 rounds/task (≤128 turns/round), fresh
  conversation per round in the same workspace, Pi file/shell tools (600 s Bash
  timeout), 5 public cases/round (seeds 0–4), best eligible public candidate
  selected.
- **Apollo (native)**: Native AlphaApollo solver, 5 rounds/task (≤128 turns,
  ≤128 environment steps, ≤256 tool calls per round), fresh conversation per
  round with full public feedback history, 12 granted tools (files, shell,
  Python, CGAL, SageMath, Regina; 600 s timeout, 8,192 bytes/stream), 5 public
  cases/round (seeds 0–4), best eligible public candidate selected.

#### Full 40-Task Comparison (Direct vs. Apollo)

| Method | Official Private Results | AC | CE | WA | TLE | No Submission | Mean Performance (over 40) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 39 | 15 | 17 | 6 | 1 | 1 | 570.60 |
| Apollo (native) | 40 | 36 | 0 | 0 | 4 | 0 | **1,777.125** |

Direct produced no official submission on `ahc046` (counted as Performance `0`
in the 40-task mean; an independent C++20 compile check also failed).

#### Matched 34-Task Comparison (Direct vs. Pi vs. Apollo)

Pi paused with 190 public round reports and 34 completed private results
(excluding six unfinished tasks: `ahc001`, `ahc014`, `ahc031`, `ahc040`,
`ahc045`, and `future-contest-2022-qual`). The table below restricts Direct and
Apollo to those exact 34 tasks.

| Method | AC | CE | WA | TLE | No Submission | Mean Performance | Median Performance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 13 | 13 | 6 | 1 | 1 | 573.88 | 215.00 |
| Pi | 22 | 0 | 1 | 11 | 0 | 1,452.79 | 1,420.50 |
| Apollo (native) | 32 | 0 | 0 | 2 | 0 | **1,810.50** | **1,719.50** |

Head-to-head on these 34 matched tasks:

- **Pi vs. Direct**: 25 wins, 6 ties, 3 losses.
- **Apollo vs. Pi**: 21 wins, 0 ties, 13 losses.

Recorded campaign exceptions retained in the aggregate:

- Direct `ahc007` uses an authorized second attempt after a judge storage
  failure on the first attempt.
- Apollo `ahc044` merges an authorized two-case private supplement with the
  other 148 original private verdicts (`56 AC`, `94 TLE`, rank `997`,
  Performance `-80`).
- Pi `ahc042` uses the original selected source with one re-evaluated judge
  case (`150 AC`, Performance `2,636`).

> **Protocol version note**: The current aligned specification in
> [ale.md](ale.md) and [shared_setting.md](../shared_setting.md) updates the
> agent to Pi Coding Agent `1.5.0`, sets a 131,072-token context window with
> compaction enabled, and evaluates all 50 official public cases per round. Do
> not pool runs from that newer protocol with the 256K campaign above.

### 2.2 Bounded Integration Diagnostic — ALE-Bench Lite (3 Tasks, Registered Codex)

**Scope**: Failure-focused integration diagnostic (not a 40-task comparison or
leaderboard sweep) using AlphaApollo's registered `external/codex` runtime
(Codex CLI `0.151.0`, `gpt-5.6-sol`), 4 public rounds × 5 Lite cases, and 1
terminal private-lite evaluation of the frozen public champion. Across all 3
tasks (12 invocations, 100 turns, 88 tool calls, 1,717.42 s agent time), all
three final champions passed 500/500 private-lite cases.

| Task | Direction | Public Score Progression (4 Rounds) | Retained Round | Private-Lite Outcome | Official Performance / Rank |
| --- | --- | --- | --- | --- | ---: |
| `ahc027` | Minimize | `51,075,064 -> 44,905,556 -> invalid binding -> 38,390,375` (−24.83%) | Round 4 | 200/200 AC | `1,197` / rank `523` |
| `ahc039` | Maximize | `10,002 -> 10,026 -> 10,067 -> 10,067` (+0.65%) | Round 3 | 150/150 AC | `1,661` / rank `191` |
| `ahc046` | Maximize | `5,619 -> 5,951 -> 6,837 -> 7,133` (+26.95%) | Round 4 | 150/150 AC | `1,685` / rank `254` |

Round 3 on `ahc027` returned source text that did not match the edited file;
the candidate-binding gate rejected it before judging and restored Round 2,
allowing Round 4 to recover and achieve the best score.

### 2.3 Bounded Live Validation — Circle Packing External-Agent Search Matrix

**Scope**: Live integration validation across 5 SkyDiscover-backed MathMemory
search methods and 4 external agent sessions in `environment_mode: final_response`
([EXTERNAL_AGENTS.md](../../../examples/math/circle_packing/EXTERNAL_AGENTS.md)).
All 8 runs shared the same initial program, `random_seed=0`, 2 candidate
attempts + 1 seed evaluation, concurrency 1, 600 s per-session and
per-evaluation timeouts, and the rootless no-network Podman evaluator. These
values are bounded integration observations (not a long-run convergence
ranking).

| Run ID | Search Method | Session / Model | Valid Candidates | Selected Reward (`sum(radii) / 2.635`) | Native Tools Invoked | Duration |
| --- | --- | --- | ---: | ---: | --- | ---: |
| T1 | Top-K | Codex (`0.153.4`) / `gpt-6-astra`, high | 2/2 | `0.999731461` | yes | 438.4 s |
| T2 | Top-K | Claude Code (`2.1.263`) / `claude-sonnet-5` | 1/2 | `0.994163123` | no | 278.7 s |
| T3 | Top-K | Pi (`0.85.1`) / `openai-codex`, `gpt-6-astra`, high | 2/2 | `1.000373077` | yes | 463.6 s |
| T4 | Top-K | Codex via Pi / `openai-codex`, `gpt-6-astra`, high | 2/2 | `0.997296518` | yes | 289.2 s |
| C1 | Best-of-N | Codex / `gpt-6-astra`, high | 2/2 | `0.998052390` | yes | 338.2 s |
| C2 | Beam Search | Codex / `gpt-6-astra`, high | 2/2 | `1.000373086` | yes | 684.8 s |
| C3 | OpenEvolve Native | Codex / `gpt-6-astra`, high | 2/2 | `1.000373086` | yes | 340.9 s |
| C4 | AdaEvolve | Codex / `gpt-6-astra`, high | 2/2 | `1.000373087` | yes | 301.8 s |

Overall, 15 of 16 candidate attempts passed geometry validation. T2's first
mutation contained overlapping circles and was assigned `0` reward by the
authoritative evaluator; its second mutation passed and was selected. Offline
regression coverage for the external-agent search stack passed `643 passed, 3
skipped` (the 3 skips are opt-in live-CLI gates).

### 2.4 Recorded Replay Showcases — Eight Iterative Math Workflows

**Scope**: Checked-in single-run trajectory bundles under
`examples/basic/replay/bundles/math/` (inspectable offline via
[examples/basic/replay/README.md](../../../examples/basic/replay/README.md)).
Each iterative task starts from an unimplemented scaffold or baseline and
improves over bounded verifier-feedback rounds. These are recorded single-run
demonstrations, not multi-seed statistical comparisons.

| CLI Task | Runtime / Model | Rounds | Evaluation Suite | Baseline / Round-1 -> Retained Best | Notes |
| --- | --- | ---: | --- | --- | --- |
| `steiner` | External Codex (`0.147.0`, default) | 10 | 18 held-out cases (2D & 3D: 100 / 300 / 1,000 pts) | 2D length: `4.539 -> 4.440` (−2.18%), `8.763 -> 8.533` (−2.63%), `15.336 -> 14.956` (−2.48%)<br>3D length: `9.781 -> 9.384` (−4.06%), `20.538 -> 19.764` (−3.77%), `43.010 -> 41.408` (−3.72%) | 67 turns, 57 tool calls. |
| `jobshop` | External Codex (`0.147.0`, default) | 10 | 9 held-out flexible factory cases (100 / 300 / 1,000 ops) | Makespan: `623 -> 259` (−58.43%), `1,098 -> 352` (−67.94%), `2,296 -> 580` (−74.74%) | 81 turns, 71 tool calls. |
| `non-obtuse-mesh` | External Codex (`0.147.0`, default) | 12 | 3 warped-defect mesh scales (100 / 300 / 1,000 pts) | Obtuse triangles: `33 -> 0` (max angle `122.4° -> 84.7°`), `138 -> 0` (`126.0° -> 79.5°`), `474 -> 0` (`126.9° -> 84.4°`) | 100% obtuse-triangle elimination at all 3 scales; 88 turns, 76 tool calls. |
| `robot-routing` | External Codex (`0.147.0`, default) | 10 | 9 held-out warehouse MAPF cases (100 / 300 / 1,000 agents) | Representative collisions (R1 -> R10): 100-agent `640 -> 0` (3/3 feasible), 300-agent `4,155 -> 1` (0/3 feasible), 1,000-agent `34,914 -> 439` (0/3 feasible) | 115 turns, 105 tool calls; 300- and 1,000-agent cases still retain residual collisions. |
| `cgal-remeshing` | External Codex (`0.153.2`) / `gpt-5.6-sol` (high) | 8 | Stanford Armadillo 50,000-face closed manifold (`CGAL 6.1.1`) | Bad triangles `2,310 -> 2,203`; approx. symmetric error `0.1913` preserved; 8/8 rounds improved | 56 turns, 48 tool calls (8 `cgal_surface_remesh` calls). |
| `matlab-topology` | External Codex / `gpt-5.6-sol` | 8 | Fixed-material (`vol=0.38`), three-load topology (`matlab_execute`) | Weighted compliance `161.16 -> 65.64` (−59.3%), retained at Round 3 | Rounds 1–3 improved, Round 4 regressed, Rounds 5–8 invalid; verifier kept Round 3. |
| `sage-spectral` | External Codex / `gpt-5.6-sol` | 8 | Fixed-budget 80-node simple graph (`sage_execute`) | Algebraic connectivity `lambda_2`: `0.0134 -> 0.1088` (~8.1×); weak cut size `2 -> 9`; 8/8 rounds improved | Verifier independently recomputes `lambda_2` with NumPy. |
| `knot-simplification` | Native AlphaApollo / `qwen3.5-27b` | 6 | Regina 7.4 `ExampleLink.monster()` public demo case | Crossing count `10 -> 8 -> 6 -> 5 -> 3 -> 1` | 5/6 valid certificate replays (Round 3 unparseable), 5 retained improvements, 21/26 tool calls executed (5 policy-refused), 8/8 certificate steps matched tool receipts ([evidence README](../../../examples/basic/replay/bundles/math/knot-simplification/evidence/README.md)). |

### 2.5 Official Evaluator & Contract Probes — HorizonMath, AlgoTune, ALE-Bench & AIME 2026

No full-catalog multi-model leaderboard sweeps are checked into the repository
yet for HorizonMath, AlgoTune, or AIME 2026. Verified deterministic checks
confirm official evaluator integration:

- **HorizonMath** (136 tasks: 71 numeric, 33 objective/baseline, 32 binary
  constructions): 13 deterministic official evaluator smoke tests (14
  invocations across numeric constant/function, minimizing/maximizing
  constructions, binary rejection, execution error, and known upstream scoring
  edge cases on indices 16, 18, 30, 33, 37, 72, 73, 75) passed in a
  network-disabled sandboxed Python 3.12 environment, alongside 199 offline
  benchmark contract tests.
- **ALE-Bench outcome mapping**: Live official judge probes on `ahc001`
  (`ALE-Bench 1.6.1`) verified all four primary categories (`ACCEPTED` with
  score `989,178,978`, `WRONG_ANSWER`, `COMPILATION_ERROR`, and
  `TIME_LIMIT_EXCEEDED`).
- **AlgoTune & AIME 2026**: Native preparation, scoring, and launch recipes are
  checked in ([AlgoTune](../../../examples/math/algotune/README.md),
  [AIME 2026](../../../examples/math/aime/README.md)); scored benchmark campaigns
  are left to operator execution.

## 3. Notes, Scope Boundaries & How to Reproduce

- **Separate incompatible campaigns**: Do not pool the 256K ALE-Bench archive
  (5 public cases/round, Pi 1.3.0 / native Apollo) with the current 131K
  aligned protocol (50 public cases/round, Pi 1.5.0) in [ale.md](ale.md).
- **Execution safety**: HorizonMath, AlgoTune, and the Python iterative demos
  execute candidate Python code; run live evaluations inside a disposable
  external sandbox. Circle Packing and CGAL run candidates inside rootless
  no-network Podman containers.
- **Inspect checked-in replays offline** (no model credentials or GPU):

```bash
python examples/basic/replay/serve.py
```

- **Validate any iterative Math recipe without calling a model**:

```bash
python -m examples.math.main steiner --validate-only --no-publish
```

- **Prepare and run native ALE-Bench / HorizonMath / AlgoTune evaluations**
  (after provisioning official upstream assets per each adapter README):

```bash
python -m alphaapollo.workflows.prepare_math \
  --config examples/math/ale_bench/config_iterative.yaml \
  --task-ids 0 --rounds 4 --output runs/ale-prepared
python -m alphaapollo.workflows.main --config runs/ale-prepared/run.yaml
```

- **Run Circle Packing external-agent search**: see
  [EXTERNAL_AGENTS.md](../../../examples/math/circle_packing/EXTERNAL_AGENTS.md#run-a-bounded-validation)
  and the [GEPA + ComBEE Circle Packing Protocol](../../guides/integrations/hebe/gepa_combee.md#circle-packing-protocol).
- **Run AIME 2026 scored baselines**:

```bash
bash examples/math/aime/run_aime26_vanilla.sh --set execution.limit=1 --workdir "$(mktemp -d)/aime"
```
