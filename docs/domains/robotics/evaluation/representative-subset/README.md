# RoboDojo representative subset

A small, fixed set of RoboDojo cells whose score estimates a system's score on the whole benchmark, with
less run-to-run noise than a Fast-50 run. It runs with the unchanged recipes; only the evaluation
profile and the dataset change.

## Summary

- **The subset** is 68 cells of layout group 1: two per scored task, 34 tasks, with one standard and
  one random layout for each Generalization task. It covers every task of the official average and
  weights them as the official aggregation does. The cells were drawn from the official task inventory
  with a fixed seed before any GPT result was seen, and the layouts our systems were developed on are
  left out. The list is frozen in
  [`cells-68.csv`](../../../../../examples/robotics/robodojo_rep/cells-68.csv). A version with four
  cells per task, [`cells-136.csv`](../../../../../examples/robotics/robodojo_rep/cells-136.csv),
  contains the 68 and halves the variance at twice the cost.
- **One run** of full AlphaApollo takes about 12 simulator-slot hours (2.9 hours on four slots) and 175
  credits; P1 15 slot-hours and 383 credits; Direct π0.5 8.5 slot-hours. The 136 cells take twice as
  long.
- **One run's error** (success rate, full AlphaApollo, from the variation measured on these cells):
  4.1 points on fixed cells, 4.9 points as an estimate of the whole benchmark; for the 136 cells 2.9
  and 3.5 (extrapolated). One run each of two systems separates differences of about 16–20 points
  (80% power) on the 68 cells and 12–14 points on the 136.
- **Fast-50 measures five tasks the systems were developed on, not RoboDojo.** Direct π0.5 succeeds on
  35% of the Fast-50 cells but on 14–17% of the benchmark by the subset's estimates; full AlphaApollo's
  documented rate on the Fast tasks (layouts 10–19, before v1.1) is 45% against 22% here. On the
  public leaderboard the five Fast tasks overstate the official average by 10.8 points on average, and
  correcting with a fitted line still leaves 6.3 points of error. The subset has no such term.
- **The size was chosen after the results.** The rule fixed in advance, an SD of one run on fixed cells
  of at most 3.3 points for full AlphaApollo, selects the 136 cells. The 68 were chosen on 2026-12-07
  to halve the cost; they do not meet that rule (4.1 points), and their estimate lies within 0.4 (full
  AlphaApollo) and 3.1 (Direct π0.5) points of the 136-cell estimate. Dropping tasks instead was
  checked and is not recommended: 16 tasks (32 episodes) drawn by the same rules overstate the official
  average by about 10 points for all three systems.

| Acceptance criterion | Target | Measured on the 68 cells | Met |
|---|---|---|---|
| 1. Representative | Subset minus larger sets of cells not different from 0 for each reference system; same ranking, gaps neither inflated nor compressed | Against the 136 cells (nested): full AlphaApollo −0.4 points (95% interval −5.4 to +4.6), Direct π0.5 +3.1 (−1.3 to +7.5). Against the other 68 cells of the 136, no cell shared: −0.8 (−10.8 to +9.2) and +6.2 (−2.5 to +15.0). Direct π0.5 against the 204 cells of tiers 1–6: +3.5 (−1.8 to +8.8). Same ranking; full minus Direct is +4.9 on the 68 cells against +7.7 on the 136, a change of −2.7 (−8.9 to +3.4; tested after the results were in). P1 ran these 68 cells only; the one check designated for it, their two halves, differs: −27.8 (−49.5 to −6.0). | Full and Direct: yes. P1: no. |
| 2. Lower variance | SD at an equal number of episodes at most two thirds of Fast-50's | Direct π0.5, both designs measured on v1.1: 0.63 (success), 0.69 (score). Full AlphaApollo against P1's documented repeat variance on the Fast tasks (before v1.1): 0.94. | Only for Direct π0.5's success rate |
| 3. Discrimination | Separate systems of different strength without picking all-success or all-failure cells; full minus P1 divided by its SD, compared with Fast-50 | Cells drawn by seed. Full minus P1: 1.08 (success) and 1.48 (score), against 1.52 from the documented Fast-task record (125 pairs on layouts 10–19, before v1.1) at the same size. Full minus Direct: +4.9 (−4.7 to +14.6); on the 136 cells +7.7 (+0.7 to +14.8). | No: with one run each the 68 cells separate no pair of the three systems, and the ratio is lower than the Fast record's. The 136 cells separate full AlphaApollo from Direct π0.5. |
| 4. Reproducible | Rerun on an RTX 3090 from the cell list and commands; every number traced to per-episode records | Run path checked on an RTX 3090 with the documented commands, with Direct π0.5 on two cells; the GPT recipes were not run through it. `reproduce.sh` recomputes every number of this study from `episodes.csv`; the leaderboard figures and the documented Fast records come from the sources named where they are used. | Partly: the study's numbers, yes; the run path, for Direct π0.5 only |

In short: for full AlphaApollo and Direct π0.5 the 68 cells measure the whole benchmark (for P1 this is
not shown), and one run of them is steadier than a Fast-50 run: SD on fixed cells 4.1 points for full
AlphaApollo against 5.0 for Fast-50 (from P1's documented repeat variance), and 4.9 against 9.0 points
as an estimate of the official average, where Fast-50's five tasks add an error of their own. Per
episode the subset is only slightly steadier for the GPT agent, whose own run-to-run variation
dominates and is nearly as large across the whole benchmark as on the Fast tasks. With one run each,
the 68 cells do not separate the three reference systems; the 136 cells separate full AlphaApollo from
Direct π0.5. The point estimate of the gap between full AlphaApollo and P1 is smaller on the whole
benchmark (+7.3 points, interval −6.2 to +20.8) than in the documented comparison on the Fast tasks
(+11.2, layouts 10–19), so it would take more episodes to resolve.

## What the subset estimates

The target is the official Agent Track headline, "Avg. (w/o Open)", computed as RoboDojo's
[`summarize_result.py`](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/c614365b5d13815da9666e0667c6989f7d11c138/scripts/internal/summarize_result.py)
does at `c614365` (RoboDojo v1.1):

| Level | Rule |
|---|---|
| Episode | Success counts 1; otherwise the process score divided by 100 (`native_score`). The success rate uses the 0/1 success alone. |
| Task | Mean over its episodes. A Generalization task pools its standard and `_random` variants half and half (25 + 25 in the official set). |
| Dimension | Mean over its tasks. |
| Headline | Mean over Generalization (12 tasks), Precision (8), Long-Horizon (8) and Memory (6). |

So a task weighs 1/48 (Generalization), 1/32 (Precision, Long-Horizon) or 1/24 (Memory). Open (8 tasks)
is left out of the headline, as on the leaderboard; the five-dimension mean is reported separately.
Both the score and the success rate are reported. Layout group 1 is used throughout.

## How the cells are drawn

[`make_cells.py`](../../../../../examples/robotics/robodojo_rep/make_cells.py) draws every cell from the
official task inventory and a fixed text seed; no result was looked at. Each of the 42 tasks is a
stratum.

- **Slots.** In the prepared official dataset each task has 50 rollout slots. Slot *r* of a regular task
  is layout *r*. Slots 0–24 of a Generalization task are its standard layouts 0–24 and slots 25–49 its
  random layouts 0–24. A pair of one low slot (20–24) and one high slot (25–49) therefore gives a
  Generalization task one standard and one random scene, and a regular task two layouts.
- **Development layouts are left out.** Slots 0–19 are not used for any task: our systems were developed
  on layouts 0–9 of the five Fast tasks and confirmed on layouts 10–19.
- **Tiers.** The slot pairs are ordered by a keyed hash: (22, 41), (20, 25), (21, 27), (23, 39), (24, 37).
  Tier *k* is *k* cells per task and the tiers are nested. Tier 1 keeps one slot of the first pair per
  task, alternating low and high over the tasks of each dimension, so six Generalization tasks take
  their random variant; tier 2 adds the other slot, tiers 3 and 4 the next pair, and so on to tier 10.
- **Unstable layouts.** A layout the simulator rejects at reset as physically unstable is skipped for
  that task only, and the task takes the next unused slot of the same side in the draw order (low 22,
  20, 21, 23, 24; high 41, 25, 27, 39, 37, ...). This happened twice, both for `fill_egg_holder`
  (slots 41 and 20), so its tiers 1–4 are slots 25, 22, 27 and 21. Its low side then has only four
  stable slots, so its tier-10 cell takes the next unused high slot (42); this extension, added when
  the second unstable slot appeared, applies only to tasks outside Generalization, whose slots are
  plain layouts. The check is deterministic (a rerun was rejected again) and runs before any action, so
  it does not depend on the evaluated system.
- **Weights.** The subset estimate follows the official aggregation above: task means, then dimension
  means, then the mean of the four dimensions.

Candidate sizes, fixed before the measurements: 1, 2, 3 or 4 cells per task (34, 68, 102 or 136
episodes without Open) and a dimension-balanced design with 2 cells per Generalization task, 3 per
Precision and Long-Horizon task and 4 per Memory task. The balanced design has 24 episodes per
dimension, so every episode weighs 1/96 and the subset score is the plain mean of its 96 episodes, as
with Fast-50.

### Choosing the size

**Two cells per scored task, 68 episodes: the subset** (tiers 1–2 without Open,
[`cells-68.csv`](../../../../../examples/robotics/robodojo_rep/cells-68.csv)). These are the study's
reference panel, which all three reference systems ran, so their estimates and costs are measured for
all three, and their precision for full AlphaApollo and Direct π0.5 lies within the measured range. It
keeps every task, so it has no task-sampling error. It was chosen on 2026-12-07, after the results,
when a cheaper subset was wanted; the size rule fixed in advance selects the 136 cells instead.

**Four cells per scored task, 136 episodes** (tiers 1–4 without Open,
[`cells-136.csv`](../../../../../examples/robotics/robodojo_rep/cells-136.csv)). The size rule was fixed
before the panel's results were seen: take the smallest candidate of at most 136 episodes for which full
AlphaApollo's SD on fixed cells (success rate) is at most 3.3 points, a third below Fast-50's 5.0 (from
P1's documented repeat variance). From the variation measured on the panel that SD is 5.73 (34
episodes) and 4.05 (68), within the measured range, and 3.33 (96, balanced), 3.36 (102) and 2.86 (136),
extrapolated; only 136 meets the rule. The balanced design missed by 0.03, well inside the roughly ±15%
uncertainty of the SD itself, and the rule takes the numbers as they are (`size-rule.md`, from
[`size_rule.py`](size_rule.py)). One run of 136 cells takes 4.3–7.5 hours on four simulator slots,
depending on the system, so it fits in a night. Use it when a difference of 12–14 points between two
systems has to be resolved, or a system's level quoted to within 3.5 points.

Against the four criteria, with the numbers of the sections below:

| Criterion | 68 episodes (the subset) | 136 episodes |
|---|---|---|
| Representative: minus the 136-cell estimate, full AlphaApollo / Direct π0.5 (success) | −0.4 (−5.4 to +4.6) / +3.1 (−1.3 to +7.5), not significant; against the 68 cells it leaves out, no cell shared: −0.8 / +6.2, not significant | itself |
| Error of one run as an estimate of the benchmark, full AlphaApollo (success) | 4.9 points (fixed cells 4.1) | 3.5 (2.9) |
| SD ratio against Fast-50 on fixed cells at equal episodes (target ≤ 0.67) | Direct π0.5 0.63 (success), 0.69 (score); full AlphaApollo 0.94 | the same |
| Full minus P1 divided by its SD (Fast record at the same size) | 1.08 (1.52) | 1.52, extrapolated (2.14) |
| Smallest difference two systems can show, one run each (full minus Direct) | 16 points | 12 |
| One run on four slots: full AlphaApollo / P1 / Direct π0.5 | 2.9 h, 175 credits / 3.8 h, 383 credits / 2.1 h | 5.9 h / 7.5 h / 4.3 h |

The per-episode variance, and so the SD ratio, is about the same for any design that keeps every task
with the same number of layouts (`fast50-2.md`, `fast50-4.md`). As with 136, the 68 cells represent full
AlphaApollo and Direct π0.5; for P1 the 68 cells are all there is, and their two halves differ. One
layout per task (34 episodes) is cheaper still but is not recommended for comparisons: P1's tier-1
cells score far below its other cells, and on them full AlphaApollo minus P1 is 21.9 points against
7.3 on the 68 cells (`fast50-1.md`).

## How to run it

A run needs the profile `robodojo_rep_v1`, the cell list
[`cells-68.csv`](../../../../../examples/robotics/robodojo_rep/cells-68.csv) (or
[`cells-136.csv`](../../../../../examples/robotics/robodojo_rep/cells-136.csv)), the per-cell launcher
[`run_cells.py`](../../../../../examples/robotics/robodojo_rep/run_cells.py), the table builder
[`collect.py`](../../../../../examples/robotics/robodojo_rep/collect.py) and
[`subset_stats.py`](subset_stats.py). The commands are in
[setup.md](../../setup.md#representative-subset):

1. Prepare the official 42-task dataset of layout group 1 (`prepare(..., eval_seed=1,
   official_full=True)`). The cells are addressed by their official rollout slot in it.
2. Run `run_cells.py RECIPE OUT_ROOT` with the recipe unchanged; it runs the 68 cells unless `--cells`
   names another list. For each cell it writes a config (the recipe under `robodojo_rep_v1`,
   `require_exact_layout: true`, the worker's layout cursor, coverage limited to that cell) and runs it
   in a fresh process. `--shard i/n` splits the list over GPUs; a cell that already has a result is
   skipped, and nothing is retried.
3. `collect.py OUT_ROOT > episodes.csv`, then
   `subset_stats.py report --manifest cells-68.csv --episodes episodes.csv --tier 2`.

For the 136-episode version pass `--cells cells-136.csv` to `run_cells.py` and score with
`--manifest cells-136.csv --tier 4`.

One process per cell is needed because inside one run a task's layouts follow each other from the
worker's layout cursor, and the subset's layouts are not consecutive. The rules of
[eval_setting.md](../../eval_setting.md#protocol-rules) apply unchanged: the official task text, no
branching on task, seed or layout, native step limits (the profile allows up to 1,900), the agents'
6,000-second episode clock, every failed or invalid episode kept in the table, and no rerun because of
a result. A rerun is allowed once for an infrastructure failure, with both rows kept. Compare systems
on the same cells, the same GPU class and driver, interleaved in time, and do not pool runs across
drivers.

Report the score and the success rate with the standard deviation that matches the question: "SD of
one run on fixed cells" when two runs on these cells are compared, "SD of one run as an estimate of
the full benchmark" when the level of a system is quoted, and the paired SD for a difference between
two systems (see [Precision and cost by size](#precision-and-cost-by-size)).

Time and model cost of one run, from the measured mean wall time and tokens of each task (`cost.md` of
[`reproduce.sh`](#reproducing-the-numbers)):

| System | Cells | Simulator-slot hours | Hours on 2 slots | Hours on 4 slots | Credits |
|---|---:|---:|---:|---:|---:|
| Full AlphaApollo | 68 | 11.7 | 5.9 | 2.9 | 175 |
| P1 | 68 | 15.0 | 7.5 | 3.8 | 383 |
| Direct π0.5 | 68 | 8.5 | 4.3 | 2.1 | 0 |
| Full AlphaApollo | 136 | 23.4 | 11.7 | 5.9 | 351 |
| P1 (extrapolated from its 68 cells) | 136 | 30.1 | 15.0 | 7.5 | 766 |
| Direct π0.5 | 136 | 17.1 | 8.5 | 4.3 | 0 |

A slot is one simulator process, about 6.5 GB of GPU memory. In this study each GPT recipe ran one slot
per RTX 3090 next to the shared π0.5 (8.5 GB) and MoGe-2 (3.6 GB) services, and Direct π0.5 ran two slots
on one card. Credits use the GPT-6.1 Terra rates of the project's experiment records: uncached input
25, cached input 1.25 and output 125 per million tokens.

## Evidence

### Reference systems and panel

Three systems, each with the recipe of `main` at `ead1db117` unchanged. Every run used this branch's
commit `aa1165b85`, which adds only the evaluation profile to `main`, with AlphaCore `9f8459b983` and
AlphaDiana `7c8311d9d9`:

| System | Recipe | Model |
|---|---|---|
| Full AlphaApollo | `robodojo_default_toolset_programs_single_view_vla_skills_workflow_gpt.yaml` | GPT-6.1 Terra, thinking `low`, through Pi |
| P1, the default program toolset (without the single-view locate, the callable π0.5 policy `vla_act`, the skills and the workflow) | `robodojo_default_toolset_gpt.yaml` | GPT-6.1 Terra, thinking `low`, through Pi |
| Direct π0.5 | `robodojo_pi05_direct.yaml` | none; predicts 50 actions and executes 10 |

All runs use the profile `robodojo_rep_v1` (layout group 1, native step limits up to 1,900, a
6,000-second episode clock for the agents), `require_exact_layout: true`, one fresh process per cell,
RTX 3090 GPUs with driver 570.207, a shared π0.5 service and, for the full recipe, a MoGe-2 locate
service. The systems ran on the same cells, interleaved in time. Resolved with the repository's own
config loader, each of the two GPT recipes under `robodojo_rep_v1` differs from the same recipe under
its usual Fast profile only inside `evaluation_profile` (the profile id, 50 rollout slots per task
instead of 2, the step ceiling 1,900 instead of 1,100); the agent, prompts, tools, skills and workflow
are unchanged.

The study launched its cells with its own host scripts, which write the same per-cell config as
`run_cells.py` with one difference: Direct π0.5 attached to the shared π0.5 service (the
`robodojo_shared` deployment the full recipe uses) instead of starting a policy server per episode.
`run_cells.py` itself was checked on an RTX 3090 with the documented commands (see
[Reproducing the numbers](#reproducing-the-numbers)).

The reference panel is tier 2: every task and variant, two layouts per task (68 cells without Open, 16
Open cells); its 68 scored cells are the subset. The full recipe and Direct π0.5 ran them twice, P1
once. Direct π0.5,
which costs no model calls, also ran tiers 3–6 (and a second pass of the 28 cells of the balanced
design outside the panel), the Fast-50 cells twice, and layouts 2 and 15 of the 29 scored tasks outside
the Fast set to check for a trend over layout ids.

The GPT budget was 300 episodes, invalid ones included; the study used 296 (two trial episodes, 225
of full AlphaApollo and 69 of P1). The full recipe also ran the other 68 cells of the 136 once (tiers 3
and 4) and the 16 Open cells of tier 2 once; Direct π0.5 ran the Open cells twice. P1 ran the
68 panel cells only. Every cell a system was scheduled to run has a valid result except one: full
AlphaApollo's `fill_egg_holder` slot 27, which ended in an error of the system's own servo and was not
rerun (see [Invalid episodes](#invalid-episodes)).

Estimates of the official average (success rate and score, 0–100; the interval is a bootstrap 95%
interval of the success rate; `panel-tier2.md`, `subset-tier4.md`):

| System | Subset, 68 cells: success / score | 95% interval | 136 cells: success / score | 95% interval |
|---|---|---|---|---|
| Full AlphaApollo (2 passes on the 68, 1 on the rest) | 22.1 / 30.7 | 15.1–29.2 | 22.5 / 31.7 | 17.4–27.8 |
| P1 (1 pass) | 16.7 / 23.6 | 7.3–25.0 | not run | |
| Direct π0.5 (2 passes on the 68, 1–2 on the rest) | 17.2 / 25.0 | 11.5–23.4 | 14.1 / 23.1 | 9.9–18.1 |

By dimension (success rate; Generalization, Memory, Precision, Long-Horizon), the 68-cell estimates are
22.9, 37.5, 12.5 and 15.6 for full AlphaApollo, 8.3, 33.3, 6.2 and 18.8 for P1, and 22.9, 8.3, 12.5 and
25.0 for Direct π0.5; the 136-cell estimates are 26.0, 31.2, 15.6 and 17.2 for full AlphaApollo and
17.7, 4.2, 14.1 and 20.3 for Direct π0.5.

Open appendix (tier 2: two Open cells per task, `panel-tier2-with-open.md`): full AlphaApollo succeeds
on 18.8% of the Open cells (score 19.4) and its five-dimension mean is 21.5 (score 28.5); Direct π0.5
9.4% (9.7) and 15.6 (21.9). P1 did not run Open.

### Representativeness

By construction the subset covers every task of the official average, weights tasks and variants as
the official aggregation does, and uses layouts drawn with a fixed seed before any GPT result. The
checks below were fixed in advance as well, and all of them are listed. A difference is the first set's
estimate minus the second set's, in points of success rate (score in brackets), with a 95% t interval
from the spread of the per-task differences within each dimension. Bold marks an interval that
excludes zero.

| Check (source) | Full AlphaApollo | P1 | Direct π0.5 |
|---|---|---|---|
| 136 cells minus the 68, nested (`subset-tier4.md`) | +0.4, −4.6 to +5.4 (+1.0) | not run | −3.1, −7.5 to +1.3 (−1.9) |
| The 68 minus the other 68 cells of the 136, no cell shared (`split-panel-vs-extras.md`) | −0.8, −10.8 to +9.2 (−2.1) | not run | +6.2, −2.5 to +15.0 (+3.7) |
| 136 cells minus tiers 1–6 (204), nested (`reference-tier6.md`) | — | — | +0.3, −2.8 to +3.5 (+0.9) |
| The 68 minus tiers 1–6, nested (`reference-tier6.md`) | — | — | +3.5, −1.8 to +8.8 (+2.7) |
| 136 cells minus tiers 5–6 (68), no cell shared (`split-subset-vs-tiers5-6.md`) | — | — | +1.0, −8.4 to +10.5 (+2.6) |
| Tier 1 (34) minus the 136, nested (`subset-tier4.md`) | +2.5, −8.3 to +13.2 (+2.2) | not run | −0.5, −5.0 to +3.9 (−3.5) |
| Balanced design (96) minus the 136, nested (`subset-tier4.md`) | −3.3, −6.8 to +0.2 (**−3.5, −6.6 to −0.5**) | not run | +2.1, −1.6 to +5.8 (+1.3) |
| Tier 1 minus the 68, nested (`panel-tier2.md`) | +2.9, −5.3 to +11.0 (+3.2) | **−10.4, −19.0 to −1.8** (−5.7) | −3.6, −9.9 to +2.6 (−5.4) |
| Balanced design minus the 68, nested (`panel-tier2.md`) | −2.9, −7.0 to +1.3 (−2.6) | not run | −1.0, −3.7 to +1.7 (−0.6) |
| Tier-1 half minus the other half of the 68, 22 tasks outside Generalization, no cell shared (`split-halves.md`) | +9.0, −11.9 to +29.9 (+11.4) | **−27.8, −49.5 to −6.0** (−15.7) | −5.6, −20.6 to +9.5 (−8.6) |

A dash means the check does not exist for that system: all of full AlphaApollo's formal cells without
Open are the 136 cells, and P1 ran the 68 only.

With the layout-index checks below, the study has 46 check results (23 checks, success and score
counted separately); four exclude zero, where about two are expected by chance at the 5% level (fewer
independent ones, since success and score move together).

- **Direct π0.5**: none of its 24 results differs from zero.
- **Full AlphaApollo**: one of its 16 does. Its score on the balanced design is 3.5 points below the
  136 cells (−6.6 to −0.5; success −3.3, −6.8 to +0.2). The balanced design is the 136 cells without
  some of their Generalization, Precision and Long-Horizon cells, so for this system those cells scored
  a little higher than the rest. The main check (136 minus 68) and the check without shared cells show
  nothing; one result in 16 is in line with chance.
- **P1**: three of its six results differ, all within its one pass of the 68 cells: its tier-1
  cells scored well below its other cells (tier 1 minus the 68; the two halves; and its score on
  the low and high slots below). The three compare overlapping parts of the same 68 episodes, so they
  are not independent findings. But the one check designated for P1, the two halves, fails, so the
  subset's representativeness for P1 is not shown.

Ranking and gaps (paired on the cells and passes both systems ran, so a comparison with P1 uses the
first pass only; bootstrap intervals; `panel-tier2.md` for the 68 cells, `subset-tier4.md` for the
136): on the 68 cells, full AlphaApollo minus Direct π0.5 is +4.9 (−4.7 to +14.6), full minus P1 +7.3
(−6.2 to +20.8) and P1 minus Direct +2.6 (−6.2 to +11.5). On the 136 cells, full minus Direct is +7.7
(+0.7 to +14.8): the same order, and with twice the cells the only difference that is resolved. The
ratio of the two gaps (136 over 68), fixed in advance as the measure of inflation, is 1.55 (score
1.42). Whether that is more than noise was tested only after the results were in
(`gap-subset-vs-panel.md`): the change of the gap, +2.7 points, has a 95% interval of −3.4 to +8.9
(score +2.4, −3.0 to +7.8), so no inflation or compression is detected. P1 has no 136-cell estimate,
so its gaps exist on the 68 cells only.

Layout index (fixed in advance for Direct π0.5, the only system that ran early layouts): its low slots
(20–24) and high slots (25–49) differ by −3.2 (−10.4 to +3.9) on the tasks outside Generalization, and
its early layouts 2 and 15 (29 tasks outside the Fast set, standard variant) against the standard cells
of tiers 1–6 of the same tasks (layouts 20–49) by +5.3 (−1.3 to +11.9; score +3.1). Neither shows a
trend with the layout index (`trend-sides.md`, `trend-early-layouts.md`). On the low and high slots,
full AlphaApollo differs by +8.0 (−6.8 to +22.8) and P1 by −19.4 (−43.1 to +4.2); for P1's score the
interval excludes zero (−20.7, −39.7 to −1.6), on the same 68 cells as the halves above.

### Precision and cost by size

Two sources of variation were measured on the cells each system ran twice: the 68 panel cells for full
AlphaApollo and the 96 cells of the balanced design for Direct π0.5. Rerunning the same cell (repeat
variance) and moving to another layout of the same task (layout variance) give, for full AlphaApollo's
success rate, 625–1,458 and 313–625 points² per cell depending on the dimension: the agent's own
run-to-run variation dominates. Direct π0.5 varies less (repeat 0–625, layout up to 417).
Generalization's layout variance is not measured, because no Generalization task has two cells of one
variant among the cells run twice; it is assumed from the other dimensions' layout:repeat ratio (702
for full AlphaApollo). From these the precision of every candidate size follows; sizes beyond the
cells a system ran twice are extrapolated (`subset-tier4.md`; the fixed-cells column for full
AlphaApollo from `size-rule.md`).

Full AlphaApollo, success rate, points:

| Design | Episodes | SD of one run on fixed cells | SD of one run as an estimate of the benchmark | Paired SD and MDD, full − P1 | Paired SD and MDD, full − Direct | One run, full: slot-hours, credits | One run, P1: slot-hours, credits | Basis |
|---|---:|---:|---:|---|---|---|---|---|
| 1 per task | 34 | 5.73 | 6.9 | 10.1, 28 | 8.2, 23 | 5.9, 88 | 7.5, 191 | within the measured range |
| **2 per task (the subset)** | **68** | **4.05** | **4.9** | **7.1, 20** | **5.8, 16** | **11.7, 175** | **15.0, 383** | within the measured range |
| Balanced 2/3/3/4 | 96 | 3.33 | 4.1 | 5.6, 16 | 4.8, 14 | 16.1, 237 | 20.6, 514 | extrapolated, except the paired SD with Direct |
| 3 per task | 102 | 3.36 | 4.1 | 5.9, 16 | 4.8, 14 | 17.6, 263 | 22.6, 574 | extrapolated, except the paired SD with Direct |
| 4 per task | 136 | 2.86 | 3.5 | 5.0, 14 | 4.1, 12 | 23.4, 351 | 30.1, 766 | extrapolated, except the paired SD with Direct |

- *SD of one run on fixed cells*: how much a second run of the same system on the same cells may move;
  use it to compare two runs on these cells.
- *SD of one run as an estimate of the benchmark*: adds the layout variation; use it when quoting a
  system's level on RoboDojo. Estimated from one pass of all 136 cells instead, it is 3.2.
- *Paired SD*: the SD of the difference between two systems run once each on the same cells, from the
  spread of their per-cell differences; *MDD* is the smallest difference detected at the 5% level with
  80% power (2.8 × SD).

For Direct π0.5 the same SDs are 2.6 (fixed cells) and 3.5 (benchmark) at 68 episodes and 1.8 and 2.0
at 136, from its 96 cells run twice (`fast50-2.md`, `fast50-4.md`); one run takes 8.5 and 17.1
slot-hours. For the score instead of the success rate, full AlphaApollo's are 3.8 and 4.4 at 68
episodes, 2.7 and 3.1 at 136. Slot-hours and credits of P1 beyond its 68 cells are extrapolated from
its per-task means.

### Comparison with Fast-50

Fast-50 is five tasks × layouts 0–9 of group 1, equally weighted (`fast50-2.md`; `fast50-4.md` for
the 136 cells).

**Variance at an equal number of episodes** (acceptance criterion 2, decided by the fixed-cells column):

| System | Fixed cells, per episode: Fast-50 / subset | SD ratio | Including layout variation: Fast-50 / subset | SD ratio | Fast-50 numbers |
|---|---|---:|---|---:|---|
| Direct π0.5, success | 1,100 / 443 | **0.63** | 2,122 / 812 | 0.62 | Measured here: 50 cells run twice on v1.1 |
| Direct π0.5, score | 823 / 390 | 0.69 | 1,603 / 806 | 0.71 | Measured here |
| Full AlphaApollo, success | 1,250 / 1,116 | 0.94 | 2,066 / 1,637 | 0.89 | Documented before v1.1; the repeat variance is P1's (see below) |

For the 136 cells the fixed-cell ratios are the same, and the ratios including layout variation are
0.51 (success) and 0.59 (score) for Direct π0.5 and 0.89 for full AlphaApollo.

The documented records, all from RoboDojo before v1.1: 25 of 100 pairs of identical P1 arms on
layouts 0–9 (RTX 3090 and A100) ended differently, which gives P1's repeat variance (the same check's
9.0-point gap is in [results.md](../../results.md#run-to-run-variance)); full AlphaApollo's per-task
success rates on layouts 10–19 ([results.md](../../results.md)) give the layout part; and full
AlphaApollo against P1 on layouts 10–19 gave 56 against 42 successes in 125 pairs (wins, ties and
losses 31, 77 and 17). The pair counts of the first and the third come from the project's internal
experiment ledgers, which are not part of the public release; `fast50_compare.py` holds all of them.

The target was a ratio of 0.67 or less. Direct π0.5 meets it for the success rate, measured with the
same method on both sides; for the GPT recipe the ratio is 0.94. A GPT agent's run-to-run variation is
large on every task, so per episode the whole benchmark is not much steadier than the Fast tasks; the
subset is steadier per run because it has 68 episodes instead of 50 (SD on fixed cells 4.1 against
5.0 points for full AlphaApollo, whose Fast-50 side uses P1's repeat variance; 2.6 against 4.7 for
Direct π0.5; for the 136 cells 2.9 and 1.8, extrapolated). This outcome was anticipated on 2026-12-05, before any
panel result was used: from the public leaderboard's per-task success rates, treating episodes as
independent, the ratio of the SDs including layout variation for the balanced design is 0.83 for the
median model and 0.67 or less for only 17% of the 71 models with any variation on the Fast tasks.

**As an estimate of the whole benchmark** Fast-50 has a second error that more episodes do not remove:
five tasks the systems were developed on stand for 34. On the public leaderboard (snapshot of 2026-12-05,
78 models with every scored configuration) the five Fast tasks' mean success rate is 10.8 points above
the official average on average and up to 35.5 points above it, and the best straight line from one to
the other still leaves 6.3 points of error between models. Here Direct π0.5 succeeds on 35.0% of the
Fast-50 cells (`fast50-cells.md`) and on 17.2% of the benchmark by the subset (14.1% by the 136 cells);
full AlphaApollo's documented rate on the Fast tasks (layouts 10–19, before v1.1) is 44.8% against
22.1% (22.5%). Counting that error, the SD of one run of full AlphaApollo as an estimate of the
official average is √(2,066 / n + 6.3²) for the Fast design and √(1,637 / n) for the subset's design
at n episodes: 9.0 against 5.7 points at 50 episodes, 8.4 against 4.9 at 68 and 7.4 against 3.5 at
136. The leaderboard numbers come from its per-task table as
published that day, which is not part of this folder.

**Discrimination** (acceptance criterion 3): full AlphaApollo minus P1, one run each on the same cells,
divided by the SD of that difference.

| Cells | Difference | SD | z at its size | z at 68 | z at 136 |
|---|---:|---:|---:|---:|---:|
| Panel, success | 7.3 | 6.8 | 1.08 | 1.08 | 1.52 (extrapolated) |
| Panel, score | 9.6 | 6.5 | 1.48 | 1.48 | 2.09 (extrapolated) |
| Fast, documented (125 pairs on layouts 10–19, before v1.1), success | 11.2 | 5.5 | 2.05 | 1.52 | 2.14 |

At equal size the subset separates the two GPT configurations less well than the documented Fast-task
comparison did. The cells were drawn by seed, not chosen to be all-success or all-failure, and the SDs
of the difference are similar at 68 cells (6.8 here; 11.2 / 1.52 ≈ 7.4 for the Fast record); what
differs is the gap, whose point estimate is 7.3 points on the panel (−6.2 to +20.8) against 11.2 on
the five Fast tasks the configurations were developed on. Neither gap is known precisely, so a smaller
gap on the whole benchmark is likely but not established. With one run each, neither size separates
full AlphaApollo from P1; the 136 cells separate full AlphaApollo from Direct π0.5 (+7.7 points, +0.7
to +14.8), the 68 do not (+4.9, −4.7 to +14.6).

### A smaller subset of tasks (checked, not recommended)

On 2026-12-07 a smaller subset was drawn from the 34 scored tasks, under rules fixed before any
per-task result was computed for it ([`task_subset.py`](task_subset.py)):

- **Tasks.** Inside each dimension the tasks are ordered by the keyed hash and seed of the cells, and
  the first K are kept. Each kept task keeps its drawn cells of tiers 1..C, so the draw lies inside
  the 136 cells and needed no new episode.
- **Size.** The fewest episodes whose expected error as an estimate of the official average (full
  AlphaApollo, success rate, task sampling included) is at most Fast-50's 9.0 points, more tasks on a
  tie. That gave **4 tasks per dimension × 2 cells = 32 episodes** (expected SD 8.1):
  `stack_bowls`, `make_toast`, `fold_clothes`, `pour_liquid_into_cup` (Generalization);
  `deposit_coin`, `insert_tubes`, `build_tower`, `fasten_screws` (Precision);
  `put_bottles_into_dustbin`, `fill_pen_holder`, `play_tic_tac_toe`, `fill_egg_holder`
  (Long-Horizon); `imitate_sorting_sequence`, `press_by_number`, `swap_T`, `cover_blocks` (Memory).
- **No redraw**, whatever the checks show.

Results (`task-subset.md`, `task-subset-fast50.md`, `task-subset-cost.md`):

| Check | Full AlphaApollo | P1 | Direct π0.5 |
|---|---|---|---|
| 16 tasks minus all 34 on the same cells, success (difference / SE) | +10.7 (2.22) | +8.3 (1.85) | +12.5 (2.23) |
| The same, score | +11.4 (2.30) | +10.9 (2.09) | +13.5 (2.57) |
| Share of 20,000 random draws of the same design at least as far from 0 (success) | 0.03 | 0.08 | 0.03 |
| SD ratio against Fast-50 on fixed cells at equal episodes (target ≤ 0.67) | 1.17 | not measured | 0.84 |
| Full minus P1 divided by its SD, 32 episodes (Fast record at 32: 1.04) | 0.90 | | |
| One run: hours on 4 slots, credits | 1.3, 70 | 1.8, 177 | 1.0, 0 |

The gaps move as well: full minus Direct is +3.1 on the 16 tasks against +4.9 on all 34, full minus
P1 +9.4 against +7.3, and P1 minus Direct 0.0 against +2.6 (success).

The drawn tasks are easier than the benchmark for all three systems: the 16 tasks overstate the
official average by 8–14 points, significantly for full AlphaApollo and Direct π0.5 (and for P1's
score), and it misses the variance and discrimination targets too. By the rules it is reported, not
redrawn. A subset of tasks is not recommended, for two reasons that do not depend on this draw:

- Choosing tasks adds a sampling error that more layouts per task do not remove: about 4 points SD
  at four tasks per dimension for full AlphaApollo (the task part in `task-subset.md`), and a single
  draw can land far out, as this one did.
- Every episode costs the same whatever its task, so dropping tasks saves nothing over dropping
  layouts. A cheaper run should keep every task and use fewer layouts: the 68-episode subset
  ([Choosing the size](#choosing-the-size)) has an error of 4.9 points as an estimate of the
  benchmark and no task-sampling term, against an expected 8.1 for these 32 episodes before the draw.

## Invalid episodes

Every episode of the study's batches, formal and trial, is in the per-episode table, including invalid
ones. Two kinds of episode are not: one smoke episode before the first batch (Direct π0.5 under the
Fast-10 profile on 2026-12-05, a check of the environment; valid, not successful) and the two episodes
of the run-path check (see [Reproducing the numbers](#reproducing-the-numbers)). An episode that failed
for an infrastructure reason (simulator crash, frame data corrupted between processes, a policy or
locate service failure, a model-provider or gateway error, or a deliberate stop to test the stop
method) was rerun once; both rows stay in the table and the valid one is used. An episode that
ended invalid because of the evaluated system's own code was not rerun: its cell is left out of the
estimate and listed in the coverage tables, and a sensitivity check counts it as a failure. No episode
was rerun because of its result, and an episode stopped on purpose is never counted as a result.

| System | Task | Slot | Pass | Host | Steps | Recorded reason | Cause | Handling | Rerun |
|---|---|---:|---:|---|---:|---|---|---|---|
| direct | `align_blocks` | 22 | 1 | host-1 | 19 | Error: Only base64 data is allowed | frame data corrupted between processes | rerun once | valid |
| direct | `pour_by_language` | 22 | 1 | host-1 | 597 | Error: Only base64 data is allowed | frame data corrupted between processes | rerun once | valid |
| direct | `deposit_coin` | 41 | 1 | host-1 | 58 | ConnectionResetError: [Errno 104] Connection reset by peer | stopped on purpose (test of the stop method) | rerun once | valid |
| direct | `fill_egg_holder` | 41 | 1 | host-1 | 0 | ValueError: RoboDojo selected a replacement layout; exact layout requi | layout physically unstable at reset | slot replaced by rule | n/a |
| p1 | `fill_egg_holder` | 25 | 1 | host-2 | 382 | RuntimeError: Agent runtime reported an unrecoverable termination | model provider error (overload or HTTP 502) | rerun once | valid |
| direct | `fill_egg_holder` | 41 | 2 | host-1 | 0 | ValueError: RoboDojo selected a replacement layout; exact layout requi | layout physically unstable at reset | slot replaced by rule | n/a |
| direct | `classify_objects` | 4 | 1 | host-1 | 627 | UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe8 in position 2 | frame data corrupted between processes | rerun once | valid |
| full | `make_toast` | 41 | 2 | host-3 | 531 | AgenticRunFailure: EOFError: Worker connection closed | simulator physics crash | rerun once; sensitivity as a failure | valid |
| direct | `stack_blocks` | 25 | 1 | host-1 | 540 | OSError: unrecognized data stream contents when reading image file | frame data corrupted between processes | rerun once | valid |
| direct | `fill_egg_holder` | 20 | 1 | host-1 | 0 | ValueError: RoboDojo selected a replacement layout; exact layout requi | layout physically unstable at reset | slot replaced by rule | n/a |
| direct | `deposit_coin` | 21 | 1 | host-1 | 43 | UnicodeDecodeError: 'utf-8' codec can't decode byte 0xef in position 2 | frame data corrupted between processes | rerun once | valid |
| full | `fill_egg_holder` | 27 | 1 | host-3 | 588 | AgenticRunFailure: RuntimeError: RoboDojo worker failed: ValueError: R | the system's own servo raised on a joint past its limit | not rerun; left out, sensitivity as a failure | n/a |
| direct | `play_tic_tac_toe` | 25 | 2 | host-1 | 1034 | Error: Only base64 data is allowed | frame data corrupted between processes | rerun once | valid |
| full | `pack_objects_into_box` | 25 | 1 | host-2 | 54 | RuntimeError: Agent runtime reported an unrecoverable termination | model provider error (overload or HTTP 502) | rerun once | valid |
| full | `swap_blocks` | 20 | 1 | host-3 | 0 | RuntimeError: Agent runtime reported an unrecoverable termination | model provider error (overload or HTTP 502) | rerun once | valid |
| full | `fill_pen_holder` | 25 | 1 | host-2 | 0 | RuntimeError: Agent runtime reported an unrecoverable termination | model provider error (overload or HTTP 502) | rerun once | valid |
| full | `put_bottles_into_dustbin` | 25 | 1 | host-3 | 0 | RuntimeError: Agent runtime reported an unrecoverable termination | model provider error (overload or HTTP 502) | rerun once | valid |

- **Frame data corrupted between processes**: the host process could not decode an observation the
  simulator process sent (an invalid base64 character, an invalid UTF-8 byte, an unreadable image). All
  six happened on `host-1`, which has no ECC memory and ran only Direct π0.5, two simulator processes on
  one card; the two hosts of the GPT systems never showed it. Host and system coincide, so the cause is
  not confirmed.
- **Model provider errors**: one overload message for P1, and a burst of HTTP 502 errors from the model
  provider between 18:19 and 18:24 HKT on 2026-12-06 that ended four full-AlphaApollo episodes, three
  before their first step and one at step 54. New launches were paused until the gateway had five
  minutes without errors. Of the 265 formal GPT episodes with gateway counters (all but the 29 launched
  before the counters were first recorded, at 17:12 HKT on 2026-12-05), none saw a queued request or a
  rise of the rate-limit count (`congestion.md`); one valid episode, an Open task, ended on the
  6,000-second clock.
- **Physics crash** (`make_toast`, slot 41, second pass): the simulator stopped after invalid physics
  transforms of the robot links. A simulator crash is an infrastructure failure under the rules, so it
  was rerun; because such a crash may depend on the actions, a sensitivity check counts it as a
  failure.
- **The system's own servo** (`fill_egg_holder`, slot 27): during a `move` call, AlphaApollo's servo code
  found a robot joint already beyond its limit and raised an error, which ended the episode as invalid.
  It was not rerun. Counting it and the physics crash as failures leaves full AlphaApollo's subset
  estimate at 22.1 / 30.7 (`sensitivity-system-caused-tier2.md`; the servo error is outside the 68
  cells) and its 136-cell estimate at 22.5 (success), with the score moving from 31.7 to 31.6
  (`sensitivity-system-caused-tier4.md`).
- **Unstable layouts**: two layouts of `fill_egg_holder` were rejected at reset, before any action; the
  slots were replaced by rule before any GPT episode reached them.

## Scope and limitations

The subset is for comparing systems and configurations on the whole of RoboDojo at a fraction of the
cost, and for quoting a system's level on the official average with an error bar. It is not a
per-task measurement (two episodes per task, four in the 136 cells), not a leaderboard submission, and
not a substitute for the Open dimension, which is reported only as an appendix.

- **Layout group 1 only.** The target is the official average over the 2,100 episodes of group 1
  (1,700 without Open). The Agent Track asks for one evaluation seed; groups 0 and 2 are not covered.
- **Measure fixed systems only.** Under the current Agent Track Rule 3, results of rollouts on any
  RoboDojo layout, local or official, must not be used to tune a submission, select a model or
  version, or improve its prompts, harness, tools or skills; aggregating over tasks or layouts is no
  exception. The subset measures frozen systems. It leaves out the layouts our systems were
  developed on; the later tiers of the draw, disjoint from it, can confirm a fixed system's result,
  not tune one.
- **One process per cell.** Each cell pays the simulator start-up (about 4–5 minutes of its wall
  time). AlphaDiana's per-cell tooling (`integrations/apollo/robodojo_fast10.py`) does the same for
  the Fast datasets only; making the subset a standard Diana evaluation needs it to accept the
  official dataset with a cell list, an upstream change not made here.
- **Measured and extrapolated precision.** The repeat and layout variances come from the cells run
  twice: the 68 cells for the full recipe, whose tiers 3 and 4 ran once, and the 96 cells of the
  balanced design for Direct π0.5. Generalization's layout variance is assumed, not measured (see
  [Precision and cost by size](#precision-and-cost-by-size)). P1 ran the 68 cells once and nothing
  else, so its repeat variance is not measured and it has no 136-cell estimate; its paired comparisons
  at 136 episodes are extrapolated from 68.
- **Fast-50 reference for the GPT systems.** The Fast-50 numbers of the GPT systems are records from
  an older RoboDojo version, not measurements on v1.1 (see
  [Comparison with Fast-50](#comparison-with-fast-50)), and the repeat variance used for full
  AlphaApollo is P1's. Direct π0.5 measured both designs on v1.1 with the same method.
- **Generalization tasks with at most one cell per variant** (tiers 1 and 2: the 68 cells) have no
  within-variant layout spread: the bootstrap resamples across the two variants, which errs wide, and
  the halves check leaves Generalization out.
- **Invalid episodes.** Frame data corrupted between processes on one host only (it ran only Direct
  π0.5; the cause is not confirmed), model-provider errors, one simulator physics crash and one error of
  AlphaApollo's own servo are listed under [Invalid episodes](#invalid-episodes). Infrastructure
  failures were rerun once; the servo error leaves one of full AlphaApollo's 136 cells, outside the
  68, without a result. Two layouts of `fill_egg_holder` are physically unstable and were replaced by rule. A rerun of
  a cell that failed for infrastructure is a new draw of the same cell; with six such reruns among 294
  formal GPT episodes and seven among 500 of Direct π0.5, their effect on the estimates is small but not
  zero.
- **Hardware and nondeterminism.** All runs used RTX 3090 GPUs with driver 570.207. Rendering uses
  1-spp ray tracing and the model is not deterministic, so a rerun of the same cell can end
  differently; that is the repeat variance above. Do not pool runs across GPU classes or drivers.
- **Layout-index trend.** Drawing the same slots for every task assumes that a layout's index says
  nothing about its difficulty. The check fixed in advance used Direct π0.5, the only system that ran
  early layouts, and found no trend; on the panel's low and high slots, P1's score differs (see
  [Representativeness](#representativeness)).

## Reproducing the numbers

Every number of this study above comes from the per-episode table and the scripts in this folder. The
exceptions are the public-leaderboard figures and the documented Fast records, whose sources are named
where they are used.

| File | Content |
|---|---|
| [`episodes.csv`](episodes.csv) | One row per episode of the study's batches, formal and trial, valid or not: system, recipe, AlphaApollo commit, cell (task, variant, slot, layout), pass, state, validity and reason, success and score, steps, stop reason, wall time, turns, tokens, credits, gateway counters. Hosts are opaque labels, the GPU is given by model and driver, and run directories are left out. |
| [`manifests/cells-tier10.csv`](manifests/cells-tier10.csv) | Every drawn cell, tiers 1–10, Open included: the output of `make_cells.py --max-tier 10 --include-open`. `cells-68.csv` and `cells-136.csv` are its tiers 1–2 and 1–4 without Open. |
| [`manifests/cells-fast50.csv`](manifests/cells-fast50.csv) | The Fast-50 cells: the five Fast tasks, layouts 0–9 of group 1. |
| [`manifests/cells-trend.csv`](manifests/cells-trend.csv) | Layouts 2 and 15 (drawn with the same seed from 0–9 and 10–19) of the 29 scored tasks outside the Fast set. |
| [`subset_stats.py`](subset_stats.py) | Estimates, variance components, precision by design, paired comparisons, nested design checks. |
| [`split_check.py`](split_check.py) | Checks between disjoint sets of cells, and the layout-index trend. |
| [`fast50_compare.py`](fast50_compare.py) | The comparison with Fast-50 at equal size. |
| [`cost_table.py`](cost_table.py), [`size_rule.py`](size_rule.py) | Time and model cost by design; the size rule. |
| [`task_subset.py`](task_subset.py) | The smaller subset of tasks: its draw, precision by design, size rule and checks. |

`bash reproduce.sh OUT_DIR` writes every result to `OUT_DIR` in a few seconds with Python 3.10 or
newer (the repository's minimum) and its standard library; the sections above name the file each
number comes from. `subset_stats.py`, `split_check.py`, `fast50_compare.py`, `cost_table.py` and
`task_subset.py` also have a `--self-check` with hand-computed cases. Trial episodes (batches
`probe*` and `smoke*`) are listed in the table but never enter an estimate. One check,
`gap-subset-vs-panel.md`, was added after the results were in; the other checks were fixed before the
data they compare. The smaller subset of tasks was specified on 2026-12-07, after the main results
but before any per-task result was computed for it.

The run path was checked on an RTX 3090 (driver 570.207) with the source of this branch and the
commands of [setup.md](../../setup.md#representative-subset): the
prepared group-1 dataset was byte-identical to the study's; `run_cells.py` ran two cells of the 136
with Direct π0.5 starting its own policy server (`pour_liquid_into_cup` slot 41, the random layout 16,
one of the 68 cells, and `deposit_coin` slot 25); both episodes were valid and ran on the requested layouts;
`collect.py` and `subset_stats.py` built and scored the table. The first attempt found that
`run_cells.py` rejected arguments after `--`; that is fixed in this branch. The GPT recipes were not
run through `run_cells.py` in this check, which would have spent model budget; their study runs used
the same per-cell config, written by the study's host scripts.
