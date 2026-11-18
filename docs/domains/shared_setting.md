# Shared Evaluation Settings

These settings cover the agent and the model, and apply to every domain that
evaluates with Pi Coding Agent and Qwen. Each domain's `eval_setting.md` adds its
own images, memory, turn, budget and execution settings.

## Agent and model

| Setting | All domains |
|---|---|
| Agent | **Pi Coding Agent 0.85.1** |
| LLM | **Qwen3.8 27B FP8**; `medium`; temperature **1**; top_p **0.95**; generation seed **0** |
| Context | **131,072 tokens**, set by the client: Pi agent `context_limit: 131072` and the Pi model's `contextWindow: 131072`; output budget comes from the remaining context |
| Compaction | Enabled; default: `reserveTokens=16384`, `keepRecentTokens=20000` |

## Qwen server

The shared Qwen pool runs on three hosts with **vLLM 0.23.0**, checked on 2026-11-18:

| Host | GPUs | One replica |
|---|---|---|
| A800 | 8 × A800 80 GB | **1 GPU** (TP1) |
| A100-1 | 8 × A100 40 GB | **2 GPUs** (TP2) |
| A100-2 | 8 × A100 40 GB | **2 GPUs** (TP2) |

Use the command below when serving Qwen yourself; only the GPUs, port and tensor-parallel size differ between replicas. The pool's replicas run the same command, except that they still use `--max-num-seqs 32`; since no replica has run more than 11 requests at once, the two caps behave the same.

```bash
QWEN_MODEL_DIR="/path/to/Qwen3.8-27B-FP8"
GPUS="0"   # A800: one GPU, e.g. "3"; A100: a pair, e.g. "2,3"
TP=1       # A800: 1; A100: 2
PORT=19401

CUDA_VISIBLE_DEVICES="$GPUS" CUDA_DEVICE_ORDER=PCI_BUS_ID \
HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
vllm serve "$QWEN_MODEL_DIR" \
  --host 127.0.0.1 --port "$PORT" \
  --served-model-name qwen3.8-27b-fp8 \
  --tensor-parallel-size "$TP" --dtype bfloat16 \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 16 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --no-enable-log-requests \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --seed 42 \
  --enable-server-load-tracking --disable-uvicorn-access-log \
  > "qwen-${PORT}.log" 2>&1 &
```

In the pool, each replica also gets `VLLM_API_KEY` (the gateway's upstream key), and A800 replicas set `VLLM_USE_FLASHINFER_SAMPLER=0`. `--enable-server-load-tracking` exposes the load the gateway uses for routing. `bfloat16` is the compute dtype; the checkpoint supplies FP8 weights. The server accepts up to 262,144 tokens (256K) so that other users can send longer requests; each client sets its own context, and evaluations pass the 131,072 tokens (128K) from the [table above](#agent-and-model). With `context_limit`, Pi counts tokens through the gateway's `/tokenize` and fits each request within that limit. `--max-num-seqs 16` leaves headroom over the observed peak of 11 concurrent requests. Long requests are limited by KV cache instead: about 610,000–645,000 tokens per replica fit only about 4–6 requests of 100K or more at once. The server seed **42** is separate from the generation seed.

Clients do not call replicas directly. On any of the three hosts, use the gateway at `http://127.0.0.1:19400/v1` with model ID `qwen3.8-27b-fp8` and `Authorization: Bearer <pool key>`, and send the reasoning effort, temperature, top_p and generation seed from the [table above](#agent-and-model). Every gateway balances over the replicas of all three hosts. Run `qpool` on a host to see replicas, load and GPUs.
