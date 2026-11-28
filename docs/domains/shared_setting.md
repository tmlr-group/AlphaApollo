# Shared Evaluation Settings

These settings cover the agent and the model, and apply to every domain that
evaluates with Pi Coding Agent and Qwen. Each domain's `eval_setting.md` adds its
own images, memory, turn, budget and execution settings.

## Agent and model

| Setting | All domains |
|---|---|
| Agent | **Pi Coding Agent 1.5.0** |
| LLM | **Qwen3.8 27B FP8**; `medium`; temperature **1**; top_p **0.95**; generation seed **0** |
| Context | **131,072 tokens**, set by the client: Pi agent `context_limit: 131072` and the Pi model's `contextWindow: 131072`; output budget comes from the remaining context |
| Compaction | Enabled; default: `reserveTokens=16384`, `keepRecentTokens=20000` |

## Model server

Evaluations call an OpenAI-compatible endpoint that you provide. The reported
runs served the model with **vLLM 0.23.0**: one replica per A800 80 GB GPU
(tensor parallel 1) or per pair of A100 40 GB GPUs (tensor parallel 2). The
command below starts one replica; set the GPUs, port and tensor-parallel size
for your hardware.

```bash
QWEN_MODEL_DIR="/path/to/Qwen3.8-27B-FP8"
GPUS="0"   # 80 GB GPU: one GPU; 40 GB GPUs: a pair, e.g. "0,1"
TP=1       # 80 GB GPU: 1; 40 GB GPUs: 2
PORT=8000

CUDA_VISIBLE_DEVICES="$GPUS" CUDA_DEVICE_ORDER=PCI_BUS_ID \
HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
vllm serve "$QWEN_MODEL_DIR" \
  --host 127.0.0.1 --port "$PORT" \
  --served-model-name qwen3.8-27b-fp8 \
  --tensor-parallel-size "$TP" --dtype bfloat16 \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 16 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --no-enable-log-requests \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --seed 42 \
  --disable-uvicorn-access-log \
  > "qwen-${PORT}.log" 2>&1 &
```

`bfloat16` is the compute dtype; the checkpoint supplies FP8 weights.
`--enable-prompt-tokens-details` enables prefix-cache hit reporting in
`usage.prompt_tokens_details.cached_tokens`; it changes no generation. Streaming
responses also require usage reporting, such as `stream_options.include_usage`.
When the cached-token count is zero, vLLM may omit the details field.
Pi records them as `cacheRead`; only RoboDojo runs keep that as a separate
`cached_input_tokens` process metric. vLLM leaves the flag off by default, and
the Qwen servers behind the reported RoboDojo results ran without it, so those
records show `cached_input_tokens: 0` although prefix caching was on. The server
accepts up to 262,144 tokens, but each client sets its own context: evaluations
pass the 131,072-token limit from the [table above](#agent-and-model). With
`context_limit`, Pi counts tokens through the server's `/tokenize` endpoint and
fits each request within that limit. Long requests are limited by KV cache
rather than `--max-num-seqs`: one replica holds roughly 610,000-645,000 tokens,
so only about 4-6 requests of 100K tokens or more run at once. The server seed
**42** is separate from the generation seed.

Point clients at `http://<host>:<port>/v1` with model ID `qwen3.8-27b-fp8` and,
if the server sets one, its API key. Send the reasoning effort, temperature,
top_p and generation seed from the [table above](#agent-and-model) with every
request. When several replicas serve one evaluation, any load balancer works
as long as every replica uses the same command and model revision.
