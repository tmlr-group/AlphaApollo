# VLABench experiment results

All runs used **π0**, checkpoint `VLABench/pi0-primitive-10task/29999`, and the pinned public model-card `main` reference. These historical measurements predate the PR’s main-branch adaptation; current-source regression is recorded separately in [validation](../validation.md).

## Track 1: official card, unchanged native, latest complete harness

The [official model card](https://huggingface.co/VLABench/pi0-primitive-10task) was rechecked on 2026-10-19. Native ran 500 requested episodes on 2026-10-15; the latest complete harness run is the controlled 500-pair diagnostic of 2026-10-13. **They use different randomness and rendering controls, so this table is descriptive, not a paired reproduction of the author’s scores.**

Each local cell is successes / valid episodes (success rate); invalid attempts are shown separately. Every task requested 50 episodes. Invalid episodes are not counted as valid failures.

| Task | Official | Native | Invalid N | Harness | Invalid H |
| --- | ---: | ---: | ---: | ---: | ---: |
| add_condiment | 66% | 36/50 (72.00%) | 0 | 34/50 (68.00%) | 0 |
| insert_flower | 18% | 12/50 (24.00%) | 0 | 11/50 (22.00%) | 0 |
| select_book | 69.4% | 37/49 (75.51%) | 1 | 28/44 (63.64%) | 6 |
| select_drink | 52% | 26/50 (52.00%) | 0 | 28/50 (56.00%) | 0 |
| select_chemistry_tube | 52% | 28/50 (56.00%) | 0 | 28/50 (56.00%) | 0 |
| select_mahjong | 25% | 10/48 (20.83%) | 2 | 9/48 (18.75%) | 2 |
| select_toy | 50% | 20/50 (40.00%) | 0 | 34/50 (68.00%) | 0 |
| select_fruit | 38% | 19/49 (38.78%) | 1 | 24/50 (48.00%) | 0 |
| select_painting | 46% | 14/49 (28.57%) | 1 | 26/50 (52.00%) | 0 |
| select_poker | 54% | 29/50 (58.00%) | 0 | 23/50 (46.00%) | 0 |

- Native: **231/495 = 46.67%** over valid episodes; **231/500 = 46.20%** over requested episodes; 5 invalid.
- Harness: **245/492 = 49.80%** over valid episodes; **245/500 = 49.00%** over requested episodes; 8 invalid.
- Official reports **47.0% Avg_SR**. Its invalid denominators, exact scored revisions, random states and hardware/runtime manifest are unavailable. Our task macro averages are 46.57% native and 49.84% harness; they differ from pooled rates.

[Comparison and settings](track1-comparison.json) · [native episodes](track1-native-episodes.csv) · [paired diagnostic and source hashes](track1-paired-diagnostic.json) · [paired episodes](track1-paired-episodes.csv)

### Protocol boundaries

| Setting | Unchanged native 500 | Controlled native/harness 500 pairs | Multi-seed experiment | Final painting seed 4 diagnostic |
| --- | --- | --- | --- | --- |
| Coverage | 10 × 50 | 10 × 50 per side | 2 tasks × 5 seeds × 50 per side | 1 task × 50 per side |
| Native source edits | None | None; external diagnostic controls | None | None |
| Model access | Serial | Serial | Serial within each independent GPU service | Serial, same GPU, native then harness |
| MSAA / color | 4 / RGBA8 | 4 / RGBA8 | 4 / RGBA8 | 4 / RGBA8 |
| Rendering | Original | `sample_serial_blend` intervention; official image equivalence not established | Original, no synchronization preload | Original, no synchronization preload |
| Model RNG | Continuous; service restarted before final poker task | Same model seed 0 restarted each episode | Initialize once per task/seed/side, then continuous | Same initial seed 4 once, then continuous |
| XLA algorithms | No shared-cache guarantee | Recorded controlled cache | Independent cold compilation | Same complete 12-key cache, exact dump match |
| Equality claim | None | 500/500 pairs match measured traces/outcomes, including 8 jointly invalid pairs | No bitwise equality claim | 50/50 outcomes/step counts/metrics and 962/962 model calls match |

The full paired run exercises the production VLABench backend and OpenPI adapter through the public harness lifecycle. It does **not** execute the complete Workflow planner/publication path. Constructed CLI tests cover that composition separately. No rows here are certified formal benchmark results.

## Latest multi-seed results — 2026-10-16

Original rendering, no per-episode noise reset and no shared XLA autotune cache. The once-per-run explicit seeds are an experimental extension: the public reference declares a seed but does not apply it to these configured episodes. Two independent GPU services were used; each served one client serially.

| Seed | Toy native | Toy harness | Painting native | Painting harness |
| --- | ---: | ---: | ---: | ---: |
| 0 | 23/50 (46%) | 26/50 (52%) | 16/50 (32%) | 16/50 (32%) |
| 1 | 24/50 (48%) | 30/50 (60%) | 25/50 (50%) | 25/50 (50%) |
| 2 | 27/50 (54%) | 21/50 (42%) | 18/50 (36%) | 18/50 (36%) |
| 3 | 18/50 (36%) | 27/50 (54%) | 19/50 (38%) | 19/50 (38%) |
| 4 | 22/50 (44%) | 25/50 (50%) | 25/50 (50%) | 14/50 (28%) |
| Mean ± sample SD | 45.60% ± 6.54 pp | 51.60% ± 6.54 pp | 41.20% ± 8.32 pp | 36.80% ± 8.32 pp |

All 1,000 attempts were valid. SD is across five seed-specific rates (`ddof=1`). Toy’s harness-minus-native difference is +6, +12, −12, +18, +6 percentage points: its direction is not stable across all seeds. Painting seeds 0–3 agree; seed 4 differs by −22 pp. These five seeds do not establish statistical equivalence. [Machine-readable results and per-job counts](multiseed.json).

## Final seed 4 diagnosis: same complete XLA cache

With unchanged native sources, original MSAA=4/RGBA8 rendering, continuous RNG initialized once at seed 4 and serial model access, **native and harness both scored 14/50 (28%)**. All 50 outcomes, executed step counts, intention scores and progress scores matched. All **962** corresponding model-call inputs, prompts, RNG states and returned action chunks matched; each side executed 4,773 physics steps.

The earlier diagnosis observed identical model inputs and RNG states producing different actions after separate cold compilations, with different XLA algorithm choices. Sharing a complete autotune cache removed the discrepancy in this controlled rerun. The historical native cache was not recorded: this does not identify its exact kernel or establish a particular driver defect. It also does not prove that every task or arbitrary hardware will be bitwise deterministic.

The cache SHA-256 is `d078896321284f09a7a18dc5a9c6d32dc07f1a099edd67c88d75d4ab4b78f95f` (12 keys, strict complete-cache enforcement). This diagnostic changes an external model runtime control; production adapters do not set model RNG, XLA flags, MSAA or rendering synchronization. It does not overwrite the multi-seed experiment.

[Settings, pins, checks and per-episode data](painting-seed4-fixed-cache.json) · [episode CSV](painting-seed4-fixed-cache-episodes.csv)

## Evidence and reproduction limits

The JSON extracts retain source-record SHA-256 values, measured source pins and available file-level source hashes. Native code stayed unchanged. Full videos, weights, private machine locations and large diagnostic artifacts are not part of the repository. A result’s recorded source snapshot is authoritative; these reports are not claimed to have been produced by the later cleanup or the PR HEAD.

The official model server runs the pinned OpenPI Python 3.11 lock (JAX/JAXlib 0.5.0); simulation runs MuJoCo 3.2.2 in the harness image. Follow the [integration guide](../../vlabench.md) for current direct evaluation. Exact historical diagnostic replay additionally requires the recorded cache, original asset bytes and external launchers; this PR publishes the results and protocol evidence, not a self-contained copy of those large run environments.
