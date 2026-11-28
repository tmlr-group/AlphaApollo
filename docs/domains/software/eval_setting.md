# Software Evaluation Settings

Compare Direct, Pi, and Apollo on three FlashInfer-Bench GPU kernel tasks.
Each task-seed chain generates a candidate, receives correctness and timing
feedback, and revises its implementation over ten rounds.

## Tasks

Dataset: [FlashInfer Trace](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace).

| Task | Definition | Workloads |
|---|---|---:|
| Fused Add RMSNorm H2048 | `fused_add_rmsnorm_h2048` | 7 |
| GEMM N128 K2048 | `gemm_n128_k2048` | 25 |
| GQA Paged Decoding | `gqa_paged_decode_h32_kv8_d128_ps1` | 48 |
| Total | 3 tasks | 80 |

Every candidate is evaluated on all workloads of its task.

## Methods

| Method | Generation |
|---|---|
| Direct | One model response produces the candidate source. |
| Pi | Diana runs Pi with file and shell tools in a CPU-only sandbox. |
| Apollo | Apollo runs Pi with coding tools, KernelWiki, the NCU report skill, and NCU profiling tools. |

## Settings

| Setting | Value |
|---|---|
| Model | Qwen3.8-27B-FP8 |
| Pi version | 1.5.0 |
| Thinking | Medium |
| Sampling | Temperature 1, top_p 0.95, top_k 20 |
| Seeds | 0, 1, 2 |
| Context | 131,072 tokens; generation uses the remaining context budget |
| Pi compaction | Enabled within each session; reserve 16,384 tokens and keep 20,000 recent tokens |
| Pi interaction budget | Up to 128 native assistant turns per round |
| Evolution budget | 10 displayed rounds per task and seed |
| Session management | Fresh Pi conversation per round, retaining the workspace and supplied code/feedback history |
| GPU | NVIDIA A100 40 GB |
| Timing | 3 warmups, 100 iterations, 5 trials |

Each method has nine task-seed chains. Chains advance independently after their
own feedback arrives. Candidate evaluations run serially on each evaluation GPU.

## Feedback and Selection

1. The first round receives the public operator definition, reference code, and
   target GPU information.
2. The method generates the complete candidate source. Pi and Apollo write
   `main.py`; its frozen contents are submitted for evaluation.
3. Diana evaluates correctness and measures candidate latency. The next round
   receives the preceding code and evaluation feedback.
4. Report the best accepted model-generated speedup through each displayed round.

Only candidates passing every workload contribute a measured speedup. The
per-task speedup is the geometric mean of workload-level baseline/candidate
latency ratios. RMSNorm and GQA use FlashInfer baselines; GEMM uses the PyTorch
reference with `atol=0.0625`, `rtol=0.01`, and all outputs required to match.

For each task, summarize the three seeds' final bests as mean ± sample standard
deviation and maximum. The cross-task table equally averages the three task
means and maxima. See [results](results.md) for the tables and curves, including
the recorded corrective attempts.
