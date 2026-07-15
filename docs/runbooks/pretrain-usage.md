# Pretrain 使用指南(runbook)

> 怎么用 AlphaApollo 的 pretrain 能力:从语料到 RL 的完整流程,带可复制命令。
> 配套:设计见 `docs/design/pretrain-extension.md`;工作总结见 `/home/tangyujiang/myjob/pretrain-summary.md`。
> 核心 5 步:**语料 → 预处理(mmap)→ 多卡 from-scratch 训练 → 转 HF → 喂 RL(alphaapollo-v3)**。
> 两 env:pretrain 在 `alphaapollo-pretrain`(torch 2.12+cu13+TE+mcore0.18+bridge);RL 在 `alphaapollo-v3`(torch 2.9+verl,未动)。HF checkpoint 是唯一跨界接口。

---

## 前置:激活 pretrain env

```bash
source /data/tangyu/miniconda3/etc/profile.d/conda.sh && conda activate alphaapollo-pretrain
# activate.d hook 已自动设好 LD_LIBRARY_PATH(nccl/cudnn)+ PYTHONPATH(Megatron clone)
```

环境变量(下 HF 数据时):
```bash
export HF_HOME=/tmp/hf_cache HF_ENDPOINT=https://hf-mirror.com
export HF_TOKEN="$(cat ~/.hf_token)"        # gated 数据需要
export HF_HUB_DISABLE_XET=1                  # hf-mirror 下 XET 数据需要
```

---

## 场景 A:from-scratch 预训练(真数据,完整流程)

### 1. 准备语料 → jsonl

每行一个 `{"text": <一段文本>}`(代码/文档皆可)。例:把 the-stack-smol 的 `{"content":code}` 重写成 `{"text":code}`。

### 2. 预处理 → Megatron mmap(Qwen tokenizer)

```bash
MG=/home/tangyujiang/Megatron-LM-bridge
QDIR=/tmp/hf_cache/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987  # Qwen tokenizer 目录
python "$MG/tools/preprocess_data.py" \
  --input /tmp/code_corpus.jsonl --output-prefix /tmp/code_mmap \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$QDIR" \
  --append-eod --workers 8
# 产出 /tmp/code_mmap_text_document.{idx,bin}
```

### 3. 多卡 from-scratch 训练

```bash
cd /home/tangyujiang/AlphaApollo-v3-dev
CUDA_VISIBLE_DEVICES=1,7 torchrun --nproc_per_node 2 --nnodes 1 --master_port 29562 \
  -m alphaapollo.learning.off_policy.pretrain.main_pretrain \
  --num-layers 24 --hidden-size 896 --num-attention-heads 14 --num-query-groups 2 --ffn-hidden-size 4864 \
  --seq-length 2048 --max-position-embeddings 32768 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --micro-batch-size 4 --global-batch-size 64 \
  --train-iters 2000 --eval-iters 5 --eval-interval 200 \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$QDIR" \
  --data-path /tmp/code_mmap_text_document --split 980,10,10 --vocab-size 151936 \
  --swiglu --normalization RMSNorm --position-embedding-type rope --rotary-base 1000000 \
  --use-rotary-position-embeddings --group-query-attention --add-qkv-bias \
  --transformer-impl transformer_engine --attention-backend flash --bf16 --distributed-backend nccl \
  --no-persist-layer-norm --no-gradient-accumulation-fusion \
  --lr 1.0e-4 --lr-decay-style constant --weight-decay 0.1 --clip-grad 1.0 --initial-loss-scale 65536 \
  --log-interval 20 --exit-interval 2000 --save-interval 1000 --save /tmp/code_pretrain_ckpt
```

**关键参数说明:**
- **架构**:改 `--num-layers/--hidden-size/--num-attention-heads/--num-query-groups/--ffn-hidden-size` 换模型尺寸;`--add-qkv-bias` 对齐 Qwen2.5(它的权重有 q/k/v bias);`--rotary-base 1000000` 是 Qwen2.5 的 rope theta。
- **并行**:`--tensor/pipeline-model-parallel-size` 配 TP/PP,余下 GPU 为 DP。0.5B 用 DP 即可(TP=PP=1);大模型再上 TP/PP。
- **数据**:`--data-path <mmap前缀>_text_document`;⚠️ **`--eval-interval` 不能是 0**(Megatron 内部 `train_iters // eval_interval` 会除零)。
- **加速**:TE 内核(`--transformer-impl transformer_engine`)+ flash attention(`--attention-backend flash`,需 flash-attn 已装)。
- **换自定义架构**:加 `--arch custom:<module>:<Class>` 或 `--arch <注册名>`(见场景 C)。

### 4. mcore checkpoint → HuggingFace

```bash
cd /home/tangyujiang/AlphaApollo-v3-dev
python -c "
from alphaapollo.learning.off_policy.pretrain.checkpoint_bridge import export_mcore_to_hf
export_mcore_to_hf('/tmp/code_pretrain_ckpt', '/tmp/code_hf',
    num_layers=24, hidden_size=896, num_attention_heads=14, num_query_groups=2,
    ffn_hidden_size=4864, vocab_size=151936)   # vocab 会自动从 ckpt 的 embedding 实际 shape 推断
"
# ⚠️ checkpoint_bridge 只写 config.json + model.safetensors;tokenizer 文件要手动补:
cp "$QDIR"/tokenizer.json "$QDIR"/tokenizer_config.json "$QDIR"/vocab.json "$QDIR"/merges.txt /tmp/code_hf/
```

### 5. 喂 RL(alphaapollo-v3 的 verl SFT/RL)

```bash
conda activate alphaapollo-v3   # 切到 RL env(未动)
CUDA_VISIBLE_DEVICES=1 torchrun --standalone --nnodes 1 --nproc_per_node 1 \
  -m alphaapollo.trainer.main_sft \
    model.path=/tmp/code_hf \
    +model.override_config.attn_implementation=sdpa \
    data.train_files=<你的SFT数据.parquet> \
    trainer.total_training_steps=... \
    data.train_batch_size=8 data.micro_batch_size_per_gpu=2 data.max_length=2048 \
    trainer.project_name=... trainer.experiment_name=...
```

RL 这侧和原 AA 用法完全一致,只是 `model.path` 指向预训练产出的 HF 目录。PPO/RL 同理(用 `main_ppo`)。

---

## 场景 B:快速冒烟(无需语料,验证流水线)

```bash
conda activate alphaapollo-pretrain
CUDA_VISIBLE_DEVICES=1 bash examples/pretrain/run_pretrain_qwen_smoke.sh   # mock data, ~3 iter
```

---

## 场景 C:自定义架构

1. 复制骨架:
   ```bash
   cp alphaapollo/learning/off_policy/pretrain/archs/example_custom.py alphaapollo/learning/off_policy/pretrain/archs/myarch.py
   ```
2. 编辑 `myarch.py` 里的类(它继承 `BaseModelBuilder`):把 `build(self, args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None)` 方法体里的 layer spec 换成你的自定义 spec / 自定义 attention/MLP 模块(返回一个 Megatron `GPTModel`),并把类名 / `@ARCHS.register("...")` 名字改成你的。`build` 方法签名不能改 —— adapter 按这个调用。
3. 训练时二选一:
   - `--arch custom:alphaapollo.learning.off_policy.pretrain.archs.myarch:MyArch`(动态导入该类)
   - 或直接 `--arch myarch`(若你在 `myarch.py` 里用 `@ARCHS.register("myarch")` 注册了它)

   (其余参数同场景 A 第 3 步)。多卡 from-scratch 无需改其他代码。

⚠️ 自定义架构目前只能**预训练**。要进 RL env 还需为它写专属的 mcore→HF 转换器(`checkpoint_bridge` 目前是 Qwen2 专用的)。

---

## 暂不可用:continued-pretrain(加载已有 HF 权重续训)

`--load-hf <HF目录>` 已在 `model_provider` 接线(调 `megatron.bridge.AutoBridge.from_hf_pretrained` + `load_hf_weights`),但卡在 bridge↔mcore0.18 的 API 漂移(`load_hf_weights` 报 `'NoneType' object has no attribute 'megatron_module'`),**当前跑不通**。

- 想用已有 Qwen 权重:目前直接走 RL env 的 verl SFT(它本身支持加载 HF)。
- 待修:bridge/0.18 兼容性,或改用 Megatron 原生 `tools/checkpoint` 转换器把 HF→mcore 再走 `--load`。

---

## 速查:常用 flag

| 用途 | flag |
|---|---|
| 架构(默认/自定义) | `--arch gpt` / `--arch custom:<module>:<Class>` 或 `--arch <注册名>` |
| 加速 | `--transformer-impl transformer_engine --attention-backend flash` |
| 并行 | `--tensor-model-parallel-size` / `--pipeline-model-parallel-size`(余为 DP) |
| 真/mock 数据 | `--data-path <mmap>` / `--mock-data` |
| 续训(加载 HF,暂不可用) | `--load-hf <HF目录>` |
| 加载已有 mcore ckpt | `--load <mcore_ckpt_dir>` |
| tokenizer | `--tokenizer-type HuggingFaceTokenizer --tokenizer-model <Qwen目录>` |

---

## 已验证的参考运行(2026-07-14)

from-scratch 代码预训练(the-stack-smol,2 GPU DP=2,200 iter):loss 7.23→5.81,val PPL 2113→921;→ HF(494M params)→ verl SFT(loss 7.57→4.63)。详见工作总结。
