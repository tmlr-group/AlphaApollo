# Math Results

Results for AlphaApollo on Math benchmarks and iterative scientific-computing workflows. See [examples/math/README.md](../../../examples/math/README.md) for recipes and [ale.md](ale.md) for ALE-Bench settings.

## Updating this record

Append dated results using the [shared entry format](../README.md#add-or-update-a-result).
Retain existing tables, their settings and unsuccessful outcomes. Use the same
run ID for corresponding Diana evaluations, and link scored coverage and
artifacts that the intended readers can access.

## 2026-11-29 — ALE-Bench Lite Results

Heuristic optimization with Direct, Pi, and Apollo + Pi on the 10 ALE-Bench
Lite tasks. See [evaluation settings](ale.md) for the benchmark and agent
configuration.

### Results by Task

Each cell reports official private Performance; higher is better. **Apollo + Pi
has the highest reported Performance on 9 of 10 tasks.** Its largest lead over
Pi is **834 points on AHC026**.

| ID | Direct | Pi | Apollo + Pi |
|---|---:|---:|---:|
| AHC008 | 1,115 | 1,193 | **1,275** |
| AHC011 | 1,212 | **1,818** | 1,522 |
| AHC015 | 1,529 | 1,867 | **1,973** |
| AHC016 | 1,241 | 1,602 | **2,074** |
| AHC024 | 949 | 717 | **1,312** |
| AHC025 | 790 | 1,445 | **1,454** |
| AHC026 | 1,459 | 1,767 | **2,601** |
| AHC027 | 575 | 1,442 | **1,582** |
| AHC039 | 1,809 | 2,641 | **2,831** |
| AHC046 | 1,119 | 2,251 | **2,443** |

### Average Across Tasks

Equal-weight mean private Performance across the 10 tasks above.

| Direct | Pi | Apollo + Pi |
|---:|---:|---:|
| 1,179.8 | 1,674.3 | **1,906.7** |

## Benchmarks Covered

| Benchmark | Tasks & Setup | Main Metric | Guide |
|---|---|---|---|
| **ALE-Bench** | 40 heuristic optimization problems (`v1.6.1`, C++20); 50 public cases/task, 45,600 private cases | Official private Performance & verdicts (`AC`/`CE`/`WA`/`TLE`) | [ale.md](ale.md), [adapter](../../../examples/math/ale_bench/README.md) |
| **Circle Packing** | Pack 26 variable-radius circles in a unit square; judged in an offline Podman container | Normalized reward `sum(radii) / 2.635` | [README](../../../examples/math/circle_packing/README.md), [external agents](../../../examples/math/circle_packing/EXTERNAL_AGENTS.md) |
| **Iterative Math Workflows** | 8 optimization/proof tasks using Python, CGAL, MATLAB, SageMath, and Regina | Task objective (length, makespan, mesh angles, compliance, crossings) | [Math examples](../../../examples/math/README.md), [Replay viewer](../../../examples/basic/replay/README.md) |
| **HorizonMath, AlgoTune, AIME 2026** | Native adapters (136, 154, and 30 tasks respectively) | Official score / speedup / exact match | [HorizonMath](../../../examples/math/horizon_math/README.md), [AlgoTune](../../../examples/math/algotune/README.md), [AIME](../../../examples/math/aime/README.md) |

## ALE-Bench (Official Private Split, `qwen3.8-27b-fp8`)

Evaluated with `qwen3.8-27b-fp8` (`256K` context, `temperature=1`, `top_p=0.95`, `top_k=20`, thinking enabled). Private tests were run once on each task's selected final submission and never fed back to the solver.

- **Direct**: single model call per task, no tools.
- **Pi**: Pi Coding Agent `1.3.0`, 5 rounds/task, file/shell tools, 5 public cases per round.
- **AlphaApollo**: native multi-turn solver, 5 rounds/task, 12 tools (files, shell, Python, CGAL, SageMath, Regina), 5 public cases per round.

### All 40 Tasks (Direct vs. AlphaApollo)

| Method | AC | CE | WA | TLE | No Sub. | Mean Performance |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 15 | 17 | 6 | 1 | 1 | 570.60 |
| **AlphaApollo** | **36** | **0** | **0** | 4 | **0** | **1,777.125** |

### Matched 34 Tasks (Direct vs. Pi vs. AlphaApollo)

Pi paused after completing 34 of 40 tasks (leaving `ahc001`, `ahc014`, `ahc031`, `ahc040`, `ahc045`, and `future-contest-2022-qual` unfinished). Restricting all three methods to those same 34 tasks:

| Method | AC | CE | WA | TLE | No Sub. | Mean Performance | Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 13 | 13 | 6 | 1 | 1 | 573.88 | 215.00 |
| Pi | 22 | 0 | 1 | 11 | 0 | 1,452.79 | 1,420.50 |
| **AlphaApollo** | **32** | **0** | **0** | 2 | **0** | **1,810.50** | **1,719.50** |

Head-to-head on these 34 tasks: **AlphaApollo vs. Pi** is 21 wins / 13 losses; **Pi vs. Direct** is 25 wins / 6 ties / 3 losses.

> The newer protocol in [ale.md](ale.md) uses Pi `1.5.0`, `131K` context with compaction, and all 50 public cases per round. Do not mix runs across these two protocols.

### 3-Task ALE-Bench Lite Check (Codex / `gpt-5.6-sol`)

A small 4-round integration check with the Codex runtime passed all 500 private-lite cases across three tasks: `ahc027` (`1,197` perf, −24.8% raw cost, 200/200 AC), `ahc039` (`1,661` perf, +0.65%, 150/150 AC), and `ahc046` (`1,685` perf, +26.95%, 150/150 AC).

## Circle Packing (External-Agent Search Matrix)

Short 2-candidate validation runs across 5 search algorithms and 4 agent sessions (same seed program, `random_seed=0`, offline Podman geometry verifier; see [EXTERNAL_AGENTS.md](../../../examples/math/circle_packing/EXTERNAL_AGENTS.md)):

| Search Method | Agent / Model | Valid | Selected Reward | Duration |
|---|---|---:|---:|---:|
| Top-K | Codex / `gpt-6-astra` (high) | 2/2 | `0.9997` | 438 s |
| Top-K | Claude Code / `claude-sonnet-5` | 1/2 | `0.9942` | 279 s |
| Top-K | Pi / `gpt-6-astra` (high) | 2/2 | `1.0004` | 464 s |
| Top-K | Codex via Pi / `gpt-6-astra` (high) | 2/2 | `0.9973` | 289 s |
| Best-of-N | Codex / `gpt-6-astra` (high) | 2/2 | `0.9981` | 338 s |
| Beam Search | Codex / `gpt-6-astra` (high) | 2/2 | `1.0004` | 685 s |
| OpenEvolve Native | Codex / `gpt-6-astra` (high) | 2/2 | `1.0004` | 341 s |
| AdaEvolve | Codex / `gpt-6-astra` (high) | 2/2 | `1.0004` | 302 s |

15 of 16 candidates passed geometry checks; the one overlapping proposal in Claude Code was scored `0` and rejected.

## Recorded Iterative Math Workflows

Single-run demonstrations bundled under `examples/basic/replay/bundles/math/` (inspectable offline with `python examples/basic/replay/serve.py`):

| Task | Model / Runtime | Rounds | Improvement (Baseline → Best Kept) |
|---|---|---:|---|
| `steiner` (2D & 3D, 100–1,000 pts) | Codex | 10 | 2D length −2.2% to −2.6%; 3D length −3.7% to −4.1% |
| `jobshop` (100–1,000 ops) | Codex | 10 | Makespan `623 → 259` (−58%), `1,098 → 352` (−68%), `2,296 → 580` (−75%) |
| `non-obtuse-mesh` (100–1,000 pts) | Codex | 12 | Obtuse triangles eliminated: `33 → 0`, `138 → 0`, `474 → 0` |
| `robot-routing` (100–1,000 agents) | Codex | 10 | Collisions: 100-agent `640 → 0` (3/3 feasible); 300-agent `4,155 → 1`; 1,000-agent `34,914 → 439` |
| `cgal-remeshing` (50K-face Armadillo) | Codex / `gpt-5.6-sol` | 8 | Bad triangles `2,310 → 2,203` while preserving symmetric error `0.1913` |
| `matlab-topology` (3-load structure) | Codex / `gpt-5.6-sol` | 8 | Weighted compliance `161.16 → 65.64` (−59.3%, kept at Round 3; later regressions rejected) |
| `sage-spectral` (80-node graph) | Codex / `gpt-5.6-sol` | 8 | Algebraic connectivity `0.0134 → 0.1088` (~8.1×); min cut `2 → 9` |
| `knot-simplification` (Regina 7.4) | Native / `qwen3.5-27b` | 6 | Crossing count `10 → 8 → 6 → 5 → 3 → 1` (5/6 valid certificate replays) |

## Other Adapters (HorizonMath, AlgoTune, AIME 2026)

Full multi-model sweeps for HorizonMath, AlgoTune, and AIME 2026 are not checked in yet. Official evaluator integration is verified by deterministic tests (13 HorizonMath official-evaluator probes + 199 contract tests; ALE-Bench `ahc001` verdict probes).

## Reproducing

For release integration checks, use the
[Apollo single-task and Diana subset launcher](../../../examples/math/ale_bench/README.md#release-integration-smoke).
It runs a bounded public-only check with Pi 1.5.0 and an explicitly supplied
deployment; this is separate from reproducing the result tables below.

The 40-task tables above describe the historical **256K / Pi 1.3.0 / native
Apollo** campaign, with five public cases per revision. The current
[evaluation protocol](ale.md) uses **131K / Pi 1.5.0 / Apollo + Pi**, with all
50 public cases. Running the current recipe produces a new experiment; it does
not reproduce the historical tables. The historical frozen run configurations,
model-serving lock and complete raw submissions/results are not bundled here,
so this checkout does not yet provide an end-to-end reproduction of those numbers.

After [installing the official inputs and judge](../../../examples/math/ale_bench/README.md#repository-local-official-inputs)
and configuring Pi and the [workspace tool image](../../../examples/math/ale_bench/README.md#configured-workflows)
for the current protocol, prepare and run all 40 tasks:

```bash
export ALE_WORKSPACE_TOOL_IMAGE=sha256:<local image ID with Python and a C++20 compiler>
python -m alphaapollo.workflows.prepare_math \
  --config examples/math/ale_bench/config_apollo_pi.yaml \
  --all-tasks --rounds 5 --output runs/ale-apollo-pi
python -m alphaapollo.workflows.main --config runs/ale-apollo-pi/run.yaml
```

This recipe performs public-feedback search followed by one private evaluation
of the selected candidate per task. Use a new output directory for each run.
For a one-task check, replace `--all-tasks` with `--official-task-ids ahc027`.

The following are separate offline checks and adapter examples, not commands
for reproducing the result tables:

```bash
# View recorded math replays offline
python examples/basic/replay/serve.py

# Validate an iterative math task offline
python -m examples.math.main steiner --validate-only --no-publish

# Run a 1-task AIME 2026 smoke test
bash examples/math/aime/run_aime26_vanilla.sh --set execution.limit=1 --workdir "$(mktemp -d)/aime"
```
