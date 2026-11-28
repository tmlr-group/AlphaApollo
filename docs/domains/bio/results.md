# Biology Results

Verified Biology results checked into AlphaApollo. Full multi-cell PerturbHD sweeps (3,600 episodes in [eval_setting.md](eval_setting.md)) and formal Agent vs. Agent+STATE runs are not graded yet; below are our offline-reproduced Mini_Cell benchmark results and single-slice replay demos. See [docs/guides/bio/README.md](../../guides/bio/README.md) and [examples/bio/README.md](../../../examples/bio/README.md) for setup.

## Benchmarks Covered

| Task | Scope | Main Metrics | Guide |
|---|---|---|---|
| **PerturbHD Gene Discovery** | CRISPRi hit discovery across K562, RPE1, HepG2, Jurkat (3 splits × 50 MSigDB Hallmarks) | Recall@5% Budget (`RB5`), Recall@20% FDR (`RF20`) | [eval_setting.md](eval_setting.md) |
| **Mini_Cell (K562 Split-1)** | 100 K562 test perturbations × 50 Hallmarks (offline replay + learned baselines) | `RB5` (top 5 of 100), `RF20` | [Mini_Cell](../../../examples/bio/minicell/README.md), [baselines](../../../examples/bio/minicell/baselines/README.md) |
| **Tahoe Drug Triage** | Rank 735 compound-dose pairs (268 compounds) to find 11 model failures within a 5% budget | Recall@5% Budget | [Bio tools](../../guides/bio/tool-catalog.md), [Replay viewer](../../../examples/basic/replay/README.md) |

## Mini_Cell Benchmark (100 K562 Perturbations × 50 Hallmarks)

All rows below are scored by the official PerturbHD evaluator on the same 100 K562 split-1 test genes × 50 Hallmarks. Because Mini_Cell was used during engineering development, treat it as a development benchmark rather than an untouched final holdout.

### Offline Agent Replay (`gpt-6-astra`, medium, 150 Episodes)

| Method | Setup | Recall@5% Budget | Recall@20% FDR |
|---|---|---:|---:|
| **Direct prior** | 1 request per Hallmark, no tools | **39.17%** | **20.00%** |
| **Review-only agent** | Prior + training examples + 5 review steps | **39.17%** | **20.00%** |
| **STATE agent** | Prior + training examples + 5 STATE perturbation calls | 36.75% | 13.00% |
| **STATE + diagnostics agent** | STATE agent with optional analysis tools (0 optional tools called) | 34.83% | 14.00% |
| STATE model alone (from STATE runs) | Frozen linear mapper on STATE predictions only | 22.00%–24.00% | 8.00% |

In this historical replay, adding STATE calls scored lower than the Direct prior and the model did not invoke the optional diagnostic tools, so this run does not yet show a recall gain from STATE.

### Independent Learned & Reference Baselines (Same 100 × 50 Candidates)

| Baseline | Recall@5% Budget | Recall@20% FDR |
|---|---:|---:|
| Random (100-seed mean) | 5.17% | 1.11% |
| Mean + RidgeCV | 5.00% | 0.93% |
| Mean + TabPFN | 5.00% | 0.93% |
| GenePT + RidgeCV | 19.00% | 3.00% |
| GenePT + TabPFN | 28.00% | 9.00% |
| PRESAGE + RidgeCV | 33.00% | **14.00%** |
| **PRESAGE + TabPFN** | **34.00%** | 13.00% |

*(Note: these baselines use different training splits and feature sets from the frozen STATE mapper above, so compare them as reference points rather than controlled ablations.)*

## Recorded Replay Demos (Single-Slice)

Two single-slice runs are bundled under `examples/basic/replay/bundles/bio/` for offline inspection (`python examples/basic/replay/serve.py`). Both isolate hidden labels during execution; they are single-slice demos, not full-benchmark scores.

| Demo | Task & Candidates | Baseline | AlphaApollo (`gpt-5.6-sol`, 15 rounds) |
|---|---|---|---|
| **Gene Discovery** | K562 `TNFA_SIGNALING_VIA_NFKB` validation slice (76 genes) | Virtual-cell Ridge: `66.67%` RB5 / `66.67%` RF20 | **`100.00%` RB5** / `66.67%` RF20 (best at Round 8) |
| **Tahoe Drug Triage** | C32 context (735 compound-dose pairs, 11 failures, RDKit tools) | STATE ranking: `27.27%` (3/11) | **`54.55%`** (6/11, +27.3 pp, best at Round 14) |

## Verified Engineering Checks (No Test Grading)

- **Allocation & tool pipeline**: 10-round live runs on `NOTCH_SIGNALING` (`gpt-6.1-sol`, 11 STATE calls / 1,200 cells) completed with zero provider errors and verified matrix inspection, differential expression, and Reactome/GO retrieval tools.
- **Resident STATE worker parity**: On an A100-40GB, resident STATE workers matched cold execution bit-for-bit across 8 test patterns with clean VRAM release after teardown.
- **Four-cell subset export**: Deterministic train/dev/test splits verified across K562, RPE1, HepG2, and Jurkat (40 tasks: 8,505 train / 2,820 dev / 2,000 test rows).

## Reproducing

```bash
# Validate a Bio config offline (no GPU or API key)
python -m examples.bio.run_agent_only \
  --config examples/bio/configs/agent_only_qwen.yaml --validate-config

# View recorded Bio replays offline
python examples/basic/replay/serve.py

# Replay and grade the Mini_Cell bundle locally
python -m examples.bio.minicell replay --bundle "$BUNDLE" --output "$REPLAY_REPORT"
python -m examples.bio.minicell grade --bundle "$BUNDLE" \
  --evaluator "$EVALUATOR" --truth "$SOURCE" --output "$GRADES"
```
