# Software Results (FlashInfer-Bench)

GPU kernel optimization with Direct, Pi, and Apollo on three FlashInfer-Bench
tasks. See [evaluation settings](eval_setting.md) for the task set and protocol.

## Updating this record

Append dated results using the [shared entry format](../README.md#add-or-update-a-result).
Retain existing tables, their settings and unsuccessful outcomes. Use the same
run ID for corresponding Diana evaluations, and link scored coverage and
artifacts that the intended readers can access.

## Results by Task

Qwen3.8-27B-FP8 on A100 40 GB, three tasks, three seeds per task, with results
shown through round 10. Direct generates one candidate per round. Pi uses its
coding tools; Apollo adds KernelWiki, the NCU report skill, and NCU profiling.

Each cell reports the mean ± sample standard deviation / maximum across the
three seeds' best accepted model-generated speedups.

| Method | Fused Add RMSNorm H2048 | GEMM N128 K2048 | GQA Paged Decoding |
|---|---:|---:|---:|
| Direct | 1.194 ± 0.016 / 1.210 | 0.683 ± 0.065 / 0.726 | 1.150 ± 0.066 / 1.198 |
| Pi | 1.222 ± 0.003 / 1.226 | 0.822 ± 0.044 / 0.855 | 1.122 ± 0.071 / 1.195 |
| Apollo | 1.241 ± 0.026 / 1.264 | 1.070 ± 0.056 / 1.129 | 1.291 ± 0.013 / 1.303 |

### Average Across Tasks

Avg / Best are the equal-weight averages of the three task means / maxima.

| Direct | Pi | Apollo |
|---:|---:|---:|
| 1.009 / 1.045 | 1.056 / 1.092 | 1.201 / 1.232 |

RMSNorm and GQA speedups use FlashInfer baselines; GEMM uses the PyTorch
reference with `atol=0.0625` and `rtol=0.01`. These archived runs used different
inference budgets and hosts, and Apollo GEMM includes corrective attempts.

### Evolution Curves

[Individual seed trajectories, 3 × 3 (PDF)](figure/seed_trajectories_3x3.pdf)

[Mean trajectories, 1 × 3 (PDF)](figure/mean_trajectories_1x3.pdf)

The seed figure has rows Direct, Pi, Apollo and columns RMSNorm, GEMM, GQA.
Each line shows one seed's best-so-far speedup. The mean figure shows mean ±
sample standard deviation across three seeds. Before a correct candidate is
available, a seed contributes zero to the mean curve.
