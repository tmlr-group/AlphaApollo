# Shared Evaluation Settings

These settings cover the agent and the model, and apply to every domain that
evaluates with Pi Coding Agent and Qwen. Each domain's `eval_setting.md` adds its
own images, memory, turn, budget and execution settings.

## Agent and model

| Setting | All domains |
|---|---|
| Agent | **Pi Coding Agent 0.85.1** |
| LLM | **Qwen3.8 27B FP8**; `medium`; temperature **1**; top_p **0.95**; generation seed **0** |
| Context | **131,072 tokens**; output budget comes from the remaining context |
| Compaction | Enabled; default: `reserveTokens=16384`, `keepRecentTokens=20000` |

## Qwen server

A100-2 GPUs **4–7** run two **TP2** replicas with **vLLM 0.23.0**. The command below uses their running parameters, checked on 2026-11-12. Run it in the existing vLLM environment and set the local FP8 checkpoint path.

```bash
QWEN_MODEL_DIR="/path/to/Qwen3.8-27B-FP8"

for replica in "4,5:18950:0.90" "6,7:18951:0.75"; do
  IFS=: read -r gpu_devices service_port memory_fraction <<< "$replica"
  CUDA_VISIBLE_DEVICES="$gpu_devices" vllm serve "$QWEN_MODEL_DIR" \
    --host 127.0.0.1 --port "$service_port" \
    --served-model-name qwen3.8-27b-fp8 \
    --tensor-parallel-size 2 --dtype bfloat16 \
    --max-model-len 262144 \
    --gpu-memory-utilization "$memory_fraction" \
    --max-num-seqs 32 --max-num-batched-tokens 8192 \
    --enable-prefix-caching --no-enable-log-requests \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 --seed 42 \
    > "qwen-${service_port}.log" 2>&1 &
done
wait
```

Use the existing endpoints when they are already running. Clients use model ID `qwen3.8-27b-fp8` and send the reasoning effort, temperature, top_p and generation seed from the [table above](#agent-and-model). The server seed **42** is separate. `bfloat16` is the compute dtype; the checkpoint supplies FP8 weights.
