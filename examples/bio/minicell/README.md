# Mini_Cell frozen experiment replay

This entry point reconstructs the prompts, replays saved responses and grades the
historical Mini_Cell R/S/T experiment. It makes no model requests and performs no GPU
inference.

The original R/S/T loop predates `hypothesis_loop_v1`, which adds plans and
interpretations; running that newer protocol is a different experiment. This
directory preserves the historical loop without changing the current Bio runtime.

Related entry points:

- [Mini_Cell allocation experiments](allocation/README.md): a new allocation protocol
  on the same candidates.
- [Mini_Cell baseline reproduction](baselines/README.md): the completed independent
  baseline operators and their settings.

## Run

From the repository root, use Python with `numpy`, `pandas`, `pyarrow` and `tqdm`
(`pytest` is optional, for tests). Set the paths below to retained local assets (see
[Inputs](#inputs-and-boundaries)). Output locations must not exist.

```bash
# SOURCE: the original replogle_k562_essential_full-h.all-all.pq.
# This command reads only TRAIN rows and checks all 50 generated prompt hashes.
python -m examples.bio.minicell prompts --source "$SOURCE" --output "$REQUESTS"

# Validate 900 saved responses and reproduce all 150 episodes, with no API calls.
python -m examples.bio.minicell replay --bundle "$BUNDLE" --output "$REPLAY_REPORT"

# EVALUATOR: the pinned perturb_hd/hit_discovery.py from PerturbHD.
python -m examples.bio.minicell grade --bundle "$BUNDLE" \
  --evaluator "$EVALUATOR" --truth "$SOURCE" --output "$GRADES"

python -m pytest -q tests/integration/examples/bio/test_minicell.py
```

The prompt template comes from
[PerturbHD's score template](https://github.com/snap-stanford/perturb-hd/blob/main/analysis/scripts/04_evaluate/hit_discovery/prompts/score.txt).
The builder keeps its ordering, four-decimal TRAIN effects and top-2% labels, then
inserts the scope paragraph. No measured Mini_Cell answers enter the prompt. The
evaluator's SHA-256, rather than the moving upstream URL, selects its version.

## Settings

| Part | Frozen setting |
| --- | --- |
| Evaluation | 100 K562 TEST perturbations, 50 Hallmarks, official split seed 1 |
| Prompt | Official PerturbHD score template plus a K562 CRISPRi / Mini_Cell scope paragraph |
| Examples | 1,353 measured TRAIN perturbations per Hallmark; zero overlap with the 100 candidates |
| Model | `gpt-6-astra`, reasoning `medium`, one run, neutral provider instructions |
| Direct prior | One request per Hallmark, no tools, 0–100 scores for all 100 candidates |
| R | Prior scores and the same TRAIN context; five required `record_review` calls, then CSV |
| S | Prior, TRAIN context and STATE; five required `state_predict` calls, then CSV |
| T | S plus up to two optional diagnostics per round |
| STATE | Frozen group 0, blocks 0–5; the same 64 basal cells condition each block of 8 target cells and 64 predicted controls |
| Allocation | Start with one block for every candidate; append one block to four distinct candidates per round |
| Budget | S/T each consume 120 logical blocks = 960 target cells per Hallmark; cached inference costs no new GPU calls |
| Native mapper | 1,694 genes, 60 TRAIN perturbations, RidgeCV over 0.1/1/10, selected alpha 10; no StandardScaler |
| Output | 150 episodes, 900 successful responses, six method tables of 5,000 pairs |

- Candidates may recur across rounds; a call reveals only their next block.
- STATE is required in S/T. The model chooses candidates and may disagree with its
  predictions.
- The four optional diagnostics are `anndata_qc`, `feature_lookup`,
  `signed_gene_effects` and `analysis_evidence_query`. They inspect granted
  predictions; they do not supply measured TEST outcomes.

`freeze.json` records historical identities and settings, not editable run options.
The code enforces this fixed experiment; changing it defines a new protocol.

The historical admission thresholds were 12M settled tokens per arm and 1.5M settled
tokens for the direct prior. An in-flight request could exceed either threshold.
They are provenance, not a live budget mechanism in this offline replay.

## Inputs and boundaries

Raw assets and expanded prompts are not committed. Obtain the retained experiment
bundle from its owner. Preserve these relative paths beneath `$BUNDLE`:

```text
assets/axes.json                 # ordered genes, candidates, Hallmarks and mapper TRAIN IDs
assets/head.npz                  # frozen mapper coefficients and preprocessing arrays
assets/priors.json               # the direct prior's public scores
assets/prompts/HALLMARK_*.txt    # original TRAIN-only base prompts
bank.npy                        # float64 [100, 6, 1694] predicted deltas
collected/complete.json          # hash seal for all 150 episodes
collected/episodes/{R,S,T}/*.json
verification/final-server-audit.json
relay-receipts/<arm>--<Hallmark>--<step>/response.json
```

**Hash checks.** The bundle hashes are pinned in `freeze.json`; missing or changed
assets fail.

- Response hashes use the server's original JSON serialization, which omits the
  newline in local copies.
- Prompt *text* hashes normalize line endings; asset hashes check the original bytes.
- Replay compares every saved stage and final result, allowing only `1e-12` absolute
  CPU rounding in mapped effects.

**Bank and mapper.** The bank already projects target-minus-paired-control expression
deltas to the mapper's gene axis. For each granted block, the frozen head computes
`((delta - x_mean) / x_scale) @ coefficients[hallmark] + intercept[hallmark]`, then
averages block effects.

- These are predicted pathway effects, not calibrated hit probabilities.
- Do not replace this head with the current generic mapper defaults.
- This entry point checks the retained bank; it does not rebuild it from raw cells.
  The bank and frozen mapper were independently reconstructed and verified against
  raw single-cell outputs.

**TEST isolation.** Only the separate `grade` command reads TEST effects. It checks
the episode seal, axes, scores, evaluator code and truth-source identity first.
Replay never imports the grader. Provider credentials, hidden reasoning and transport
logs are not needed.

## Scoring and results

- Within each Hallmark, the two largest signed measured effects are hits.
- Budget recall tests five candidates, with expected recall over score ties.
- FDR recall uses the official retrospective threshold search at 20% FDR, with 100
  tie shuffles and seed 0. FDR here is not a prospective guarantee.
- Metrics average over 50 Hallmarks.

| Output | Recall@5% Budget | Recall@20% FDR |
| --- | ---: | ---: |
| Direct prior | **39.17%** | **20%** |
| R: five reasoning reviews | **39.17%** | **20%** |
| S: STATE | 36.75% | 13% |
| T: STATE plus optional diagnostics | 34.83% | 14% |
| STATE with S's granted evidence | 22% | 8% |
| STATE with T's granted evidence | 24% | 8% |

These are historical results, reproduced by this directory's offline grader.

- R made 250 review calls. S and T made 250 STATE calls each. T made zero diagnostic
  calls.
- The result does not establish a benefit from STATE or from optional diagnostics.
- The older STATE 30% / 8% result used more evidence and is not an equal-budget
  control.
- One engineering-set run does not establish significance or performance on a
  holdout.

## Code map

| File | Responsibility |
| --- | --- |
| `assets.py` | Hash checks and sealed episode identity |
| `prompts.py`, [packaged score template](../../../alphaapollo/prompts/domains/bio/minicell/score.txt) | TRAIN-only prompt construction and score contract |
| `bank.py` | Frozen mapper, next-block grants and bounded diagnostics |
| `replay.py` | Historical R/S/T prompts, tool schemas and six-stage replay |
| `grade.py` | Private TEST join and pinned native evaluation |
| `__main__.py` | Offline commands and replay comparison |

This entry point does not launch a new run or adapt the old protocol to the current
agent workflow. Baseline training and scoring operators live in
[baselines/](baselines/README.md).
