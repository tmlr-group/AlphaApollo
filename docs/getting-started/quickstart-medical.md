---
id: quickstart-medical
title: Medical Agentic RL Quickstart
description: Go from raw data to a running Med-Agent-R1 training job in under 30 minutes.
sidebar_position: 4
---

# Medical Agentic RL Quickstart

This guide walks you through the complete Med-Agent-R1 pipeline: download medical datasets, build retrieval indexes, run Agentic RL training, and evaluate with pass@k metrics. Each step builds on the previous — copy-paste the commands sequentially.

## Prerequisites

- Conda environment: `conda activate alphaapollo`
- Python 3.11 required (sentence-transformers depends on torch 2.10.0, incompatible with Python 3.13)
- GPU: at least 2x A100/H100 for training; 1x for evaluation generation
- HuggingFace access: run `huggingface-cli login` before Step 1 (MedQA and MedXpertQA are public but HF CLI is required for Hub downloads)

Quick check:

```bash
python -c "import alphaapollo; print('alphaapollo OK')"
```

## Step 1 — Download and prepare training data

### MedQA-USMLE (training data)

```bash
python -m alphaapollo.data_preprocess.prepare_medical_medqa \
    --data_source GBaker/MedQA-USMLE-4-options \
    --local_dir data
# Expect: data/GBaker/MedQA-USMLE-4-options/train.parquet (10,178 rows)
```

### MedXpertQA-Text (evaluation data)

```bash
python -m alphaapollo.data_preprocess.prepare_medical_medxpertqa \
    --data_source TsinghuaC3I/MedXpertQA \
    --local_dir data
# Expect: data/TsinghuaC3I/MedXpertQA/test.parquet
```

> **Tip**
> The config files use `data/MedQA-USMLE-4-options/train.parquet` and `data/MedXpertQA-Text/test.parquet` as default paths. If you use `--local_dir data`, symlink or copy the parquet files to these paths, or override the paths when launching training.

## Step 2 — Build medical retrieval indexes

The three retrieval tools (`med_search`, `guideline_search`, `drug_kb`) need BM25 + dense indexes. Build `med_search` and `guideline_search` using the small-sample data files included in the repo. The `drug_kb` tool uses `data/medical/sample_drugbank.json` directly (no index build required).

```bash
python alphaapollo/tools/medical/build_medical_index.py \
    --tool med_search \
    --data data/medical/sample_pubmed.jsonl \
    --output_dir data/medical/indexes
# Expect: Index written to data/medical/indexes/med_search/

python alphaapollo/tools/medical/build_medical_index.py \
    --tool guideline_search \
    --data data/medical/sample_statpearls.jsonl \
    --output_dir data/medical/indexes
# Expect: Index written to data/medical/indexes/guideline_search/
```

> **Info**
> The sample indexes use a small number of documents (25 StatPearls records, ~50 PubMed abstracts). Full-scale index build for production training is a v2 milestone (IDX-01~03).

## Step 3 — Start Agentic RL training

```bash
python3 -m alphaapollo.workflows.rl --config examples/configs/rl_medical_tool.yaml \
    actor_rollout_ref.model.path=/path/to/your/model \
    data.train_files=data/MedQA-USMLE-4-options/train.parquet \
    data.val_files=data/MedXpertQA-Text/test.parquet
# Expect: Training initializes, MedicalTrainingEnvironmentManager logs tool availability
```

All other hyperparameters are pre-configured in `rl_medical_tool.yaml`. See the config file for batch sizes, learning rate, FSDP settings, and trainer options.

## Step 4 — Run evaluation (generation)

```bash
python3 -m alphaapollo.workflows.test --config examples/configs/test_medical.yaml \
    model.path=/path/to/your/checkpoint
# Expect: Generation complete. Output: data/medical/eval_outputs/medxpertqa_test.parquet
```

The config uses `data.n_samples=8` by default (fast iteration). For paper-quality OE pass@k results, override to 64:

```bash
python3 -m alphaapollo.workflows.test --config examples/configs/test_medical.yaml \
    model.path=/path/to/your/checkpoint \
    data.n_samples=64
# Expect: Generation complete (takes longer). n_samples=64 required for pass@64.
```

## Evaluation modes: Agentic vs. Single-Turn

AlphaApollo supports two evaluation modes for the medical pipeline:

| Mode | Config | When to use |
|------|--------|-------------|
| **Agentic (multi-turn)** | `test_medical.yaml` | Evaluate tool-augmented accuracy; model can call `med_search`, `drug_kb`, `guideline_search` |
| **Single-turn no-tool** | `test_medical_oe_passk.yaml` | OE pass@k baseline; model answers directly without tools; required for paper pass@k curves |

For OE pass@k (the primary metric in Med-Agent-R1 papers), use the single-turn config. First convert the MedXpertQA test split to OE format:

```bash
python -m alphaapollo.data_preprocess.convert_mcq_to_open_ended \
    --input_parquet data/MedXpertQA-Text/test.parquet \
    --output_parquet data/MedXpertQA-Text/test_oe.parquet
# Expect: test_oe.parquet written with answer choices stripped
```

Then run single-turn generation:

```bash
python3 -m alphaapollo.workflows.test --config examples/configs/test_medical_oe_passk.yaml \
    model.path=/path/to/your/checkpoint
# Expect: Generation complete. Output: data/medical/eval_outputs/medxpertqa_oe_passk.parquet
# Config defaults to n_samples=64 — required for pass@64 paper results.
```

Then run the pass@k analysis (Step 5 below) pointing at the OE output:

```bash
python -m alphaapollo.eval.eval_oe_passk \
    --input data/medical/eval_outputs/medxpertqa_oe_passk.parquet \
    --output data/medical/eval_outputs/oe_passk_results.json \
    --ks 1 8 16 32 64
```

:::note
Use `test_medical.yaml` (agentic mode) to measure the benefit of retrieval tools. Use `test_medical_oe_passk.yaml` (single-turn) for the baseline pass@k curve reported in the paper. Running OE pass@k with the agentic config produces inflated/incorrect numbers because the multi-turn tool-calling scaffolding interferes with direct answer extraction.
:::

## Step 5 — OE pass@k analysis (primary)

OE pass@k is the primary evaluation metric for Med-Agent-R1 papers. It measures pass@k across k=1, 8, 16, 32, 64.

```bash
python -m alphaapollo.eval.eval_oe_passk \
    --input data/medical/eval_outputs/medxpertqa_oe_passk.parquet \
    --output data/medical/eval_outputs/oe_passk_results.json \
    --ks 1 8 16 32 64
# Expect: pass@k curve printed to stdout; oe_passk_results.json written
```

In-scope / out-of-scope labeling (run after OE pass@k):

```bash
python -m alphaapollo.eval.label_inscope \
    --input data/medical/eval_outputs/oe_passk_results.json \
    --output data/medical/eval_outputs/inscope_labels.json
# Expect: In-scope / Out-scope counts printed to stdout; inscope_labels.json written
```

## Step 6 — MCQ accuracy (secondary)

```bash
python -m alphaapollo.eval.eval_mcq_accuracy \
    --input data/medical/eval_outputs/medxpertqa_test.parquet \
    --output data/medical/eval_outputs/mcq_accuracy_results.json
# Expect: pass@1 = X.XXXX  (n=..., malformed=...)
```

## Step 7 — Tool usage statistics (optional)

```bash
python -m alphaapollo.eval.tool_usage_stats \
    --input data/medical/eval_outputs/medxpertqa_test.parquet \
    --output data/medical/eval_outputs/tool_stats.json
# Expect: Tool call frequency table printed per question type
```

## Cross-model comparison (optional)

For comparing Med-Agent-R1 against baselines (Instruct, Standard RL, RAG Baseline):

```bash
python -m alphaapollo.eval.compare_models \
    --med-agent data/medical/eval_outputs/oe_passk_results.json \
    --output data/medical/eval_outputs/comparison_table.json
# Expect: Comparison table printed with pass@1 and pass@k columns
```

Use `--instruct`, `--standard-rl`, `--rag` flags to add baseline result files. See `python -m alphaapollo.eval.compare_models --help` for all options.

## Additional Datasets (Phase 3.1)

The following adapters are available for supplementary training and evaluation data beyond the primary MedQA/MedXpertQA pipeline. All scripts follow the same `--data_source / --splits / --local_dir` interface as the primary adapters.

### MedMCQA

```bash
python -m alphaapollo.data_preprocess.prepare_medical_medmcqa \
    --data_source openlifescienceai/medmcqa \
    --splits train,validation \
    --local_dir data
# Output: data/openlifescienceai/medmcqa/train.parquet, .../validation.parquet
# Format: mcq — cop (0-3) mapped to letter A-D; options from opa/opb/opc/opd fields
# Note: test split intentionally excluded (no ground_truth labels in MedMCQA test split)
```

### MMLU-Pro (Health + Biology)

```bash
python -m alphaapollo.data_preprocess.prepare_medical_mmlu_pro \
    --data_source TIGER-Lab/MMLU-Pro \
    --splits test \
    --local_dir data
# Output: data/TIGER-Lab/MMLU-Pro/test.parquet
# Format: mcq — 10 choices A-J; Health and Biology categories merged; category preserved in metadata
```

### PubMedQA

```bash
python -m alphaapollo.data_preprocess.prepare_medical_pubmedqa \
    --data_source qiaojin/PubMedQA \
    --splits train \
    --local_dir data
# Output: data/qiaojin/PubMedQA/train.parquet
# Format: open_ended — ground_truth is yes/no/maybe from pqa_labeled final_decision
```

### MedAgentsBench (updated)

MedAgentsBench was rewritten in Phase 3.1 to download from the official GitHub repository (the original HuggingFace Hub dataset is no longer maintained). Use the `--version` flag to select dataset size:

```bash
python -m alphaapollo.data_preprocess.prepare_medical_medagentsbench \
    --local_dir data \
    --version v2
# Output: data/stanfordmlgroup/MedAgentBench/test.parquet
# Format: open_ended — EHR-based tasks; ground_truth from sol[0]; v2=300 examples (default), v1=100 examples
```

> **Info**
> These adapters were introduced in Phase 3.1 (Dataset Adapters Extended). Their unit tests live in `tests/data_preprocess/` and run in-memory without network access.

---

## v2.0 Full Pipeline

This section covers the full v2.0 experiment pipeline that extends the v1.0 quickstart above. It requires 2×A100 GPUs and significant disk space for full-scale indexes. If you just want to test the pipeline on small-sample indexes, you can skip to [Step v2-2: RL Training with Validate Loop](#step-v2-2--rl-training-with-validate-loop).

### v2.0 End-to-End Checklist

Complete these steps in order to run a full paper-quality experiment:

1. **Build full-scale indexes** — 6-12h total, 2×A100 recommended (or skip for dev)
2. **Launch RL training with validate loop** — training runs OE eval every 200 steps automatically
3. **Monitor training** — watch `oe/pass_at_1`, `oe/pass_at_4`, `val/*/test_score` in wandb
4. **Run post-training multi-model experiments** — batch eval across multiple checkpoints
5. **Generate scatter plot for paper** — X=OE pass@k, Y=agentic accuracy
6. **(Optional) Run benchmark evals** — MMLU-Pro, PubMedQA, MedMCQA accuracy

---

### Step v2-1: Full-Scale Index Construction

The v1.0 quickstart uses small sample indexes (~50 PubMed abstracts, ~25 StatPearls records). For paper-quality retrieval results you need the full production indexes.

#### Hardware prerequisites

| Requirement | Spec |
|-------------|------|
| GPU | 2×A100 80GB recommended (for embedding step) |
| System RAM | ~64 GB (PubMed embedding pass loads docs into memory) |
| Disk | ~150 GB for full PubMed BM25 + FAISS indexes + XML cache |
| Time: `build_pubmed_full.py` | 6–12 hours (download + embed ~20M abstracts) |
| Time: `build_drugbank_full.py` | ~30 minutes (OpenFDA bulk download + embed ~256K records) |
| Time: `build_statpearls_full.py` | ~1 hour (HuggingFace dataset + embed ~30K articles) |

> **Note — Dev-sample fallback**
> If you don't have 2×A100, the v1.0 small-sample indexes built by `build_medical_index.py` still work for pipeline testing. Full indexes are only needed for paper-quality retrieval results. You can skip this entire section and proceed to [Step v2-2](#step-v2-2--rl-training-with-validate-loop).

#### Build PubMed full index (~20M abstracts)

Downloads NCBI MEDLINE baseline XML via FTP, encodes with PubMedBERT, and builds a bm25s + IndexIVFPQ index. Output: `data/medical/indexes/med_search_full/`.

```bash
python alphaapollo/tools/medical/build_pubmed_full.py \
    --output_dir data/medical/indexes \
    --ftp_cache_dir /tmp/pubmed_xml \
    --batch_size 256
# Expect: Index written to data/medical/indexes/med_search_full/
# Artifacts: bm25s/, docs.pkl, faiss.index (IndexIVFPQ), embeddings_meta.pkl
```

**Failure recovery:** The FTP download is resume-friendly — files already in `--ftp_cache_dir` with matching sizes are skipped. If the build fails during the embedding or FAISS step (e.g., OOM), delete the partial `data/medical/indexes/med_search_full/faiss.index` and `data/medical/indexes/med_search_full/bm25s/` before retrying. The downloaded XML cache in `--ftp_cache_dir` is preserved and reused on re-run.

#### Build DrugBank full index (~256K drug records)

Downloads all drug label records from the OpenFDA bulk API, builds bm25s + IndexFlatIP. Output: `data/medical/indexes/drug_kb_full/`.

```bash
python alphaapollo/tools/medical/build_drugbank_full.py \
    --output_dir data/medical/indexes \
    --cache_dir /tmp/openfda_cache \
    --batch_size 256
# Expect: Index written to data/medical/indexes/drug_kb_full/
# Artifacts: bm25s/, docs.pkl, faiss.index (IndexFlatIP), embeddings_meta.pkl
```

**Failure recovery:** Idempotent — safe to re-run from scratch. The OpenFDA download caches to `--cache_dir`; re-runs skip already-downloaded zip partitions. No partial artifacts to clean up.

#### Build StatPearls full index (~30K clinical guidelines)

Downloads the `ncbi/statpearls` HuggingFace dataset, builds bm25s + IndexFlatIP. Output: `data/medical/indexes/guideline_search_full/`.

```bash
python alphaapollo/tools/medical/build_statpearls_full.py \
    --output_dir data/medical/indexes \
    --batch_size 256
# Expect: Index written to data/medical/indexes/guideline_search_full/
# Artifacts: bm25s/, docs.pkl, faiss.index (IndexFlatIP), embeddings_meta.pkl
```

**Failure recovery:** Idempotent — safe to re-run. HuggingFace dataset download is cached locally by the `datasets` library; re-runs skip the download step automatically.

#### Wire full indexes into training config

After building, enable the full indexes by uncommenting these lines in `examples/configs/rl_medical_tool.yaml`:

```yaml
# In examples/configs/rl_medical_tool.yaml, under runner.overrides — uncomment:
- env.medical_training.med_search_index_path_full=data/medical/indexes/med_search_full
- env.medical_training.guideline_search_index_path_full=data/medical/indexes/guideline_search_full
- env.medical_training.drug_kb_index_path_full=data/medical/indexes/drug_kb_full
```

When `*_index_path_full` keys are set, `MedicalToolGroup` automatically uses the full index instead of the default small-sample path. No other config changes needed.

For multi-model experiments (Step v2-4), also add these same keys to your `models.yaml` under each model's `overrides`, or add them to the `global` block if all models should use full indexes:

```yaml
# In your models.yaml global block:
global:
  # ... existing keys ...
  agentic_base_config: examples/configs/test_medical.yaml
  # Add these to enable full indexes for agentic eval:
  extra_overrides:
    - env.medical_training.med_search_index_path_full=data/medical/indexes/med_search_full
    - env.medical_training.guideline_search_index_path_full=data/medical/indexes/guideline_search_full
    - env.medical_training.drug_kb_index_path_full=data/medical/indexes/drug_kb_full
```

---

### Step v2-2: RL Training with Validate Loop

The v2.0 RL training config runs OE pass@k and agentic tool evaluations automatically during training — no manual eval triggering needed. Launch training the same way as v1.0 (Step 3), but with the updated `rl_medical_tool.yaml` that includes validate loop keys:

```bash
python3 -m alphaapollo.workflows.rl --config examples/configs/rl_medical_tool.yaml \
    actor_rollout_ref.model.path=/path/to/your/model \
    data.train_files=data/MedQA-USMLE-4-options/train.parquet \
    data.val_files=data/MedXpertQA-Text/test.parquet \
    data.oe_val_files=data/medical/test_oe.parquet
# Expect: Training starts; OE eval triggers at step 200, 400, 600...
# wandb scalars: oe/pass_at_1, oe/pass_at_4 (OE eval); val/*/test_score (agentic eval)
```

The OE eval parquet (`data.oe_val_files`) must be in open-ended format (no MCQ answer choices). Generate it from the MedXpertQA test split if you haven't already:

```bash
python -m alphaapollo.data_preprocess.convert_mcq_to_open_ended \
    --input_parquet data/MedXpertQA-Text/test.parquet \
    --output_parquet data/medical/test_oe.parquet
```

#### Validate loop configuration

The key config values in `rl_medical_tool.yaml` (already set, shown for reference). These appear in the `runner.overrides` list in the YAML file:

```
- trainer.oe_freq=200          # Run OE pass@k eval every 200 training steps
- trainer.test_freq=100        # Run agentic tool eval every 100 training steps
- trainer.validate_log_path=data/medical/eval_outputs/validate_log.csv  # CSV backup
- data.oe_val_files=data/medical/test_oe.parquet  # OE-format eval set (no MCQ choices)
```

- `oe_freq=200`: every 200 steps, runs single-turn no-tool OE pass@k eval; logs `oe/pass_at_1` and `oe/pass_at_4` to wandb
- `test_freq=100`: every 100 steps, runs agentic tool eval on the `data.val_files` subset; logs `val/*/test_score` to wandb
- `validate_log_path`: all validate metrics are also appended to a local CSV at this path as a backup

#### Monitor training

Open your wandb project (`alphaapollo_medical` by default) and watch:
- `oe/pass_at_1` — OE accuracy at k=1 (should increase during training)
- `oe/pass_at_4` — OE accuracy at k=4 (higher ceiling than pass@1)
- `val/*/test_score` — agentic tool eval accuracy

The CSV at `validate_log_path` provides the same data locally if wandb is unavailable.

#### Standalone validate (no training)

To run a single validate pass on a trained checkpoint without triggering a full training run:

```bash
python3 -m alphaapollo.workflows.rl --config examples/configs/test_medical_validate.yaml \
    actor_rollout_ref.model.path=/path/to/your/checkpoint
# Expect: One agentic eval pass + one OE pass@k pass, then exits.
# Output: metrics printed to console, written to wandb, and appended to validate_log.csv
```

`test_medical_validate.yaml` sets `val_only=True`, `test_freq=1`, and `oe_freq=1` — it runs both eval types once and exits without any training steps.

---

### Step v2-3: Multi-Model Experiments

After training multiple checkpoints (or comparing against baselines), use the multi-model experiment harness to batch-evaluate all models and generate a paper-ready scatter plot.

#### 1. Create your models.yaml

Copy `examples/configs/models_example.yaml` as your starting point:

```bash
cp examples/configs/models_example.yaml experiments/my_models.yaml
```

Edit `experiments/my_models.yaml` to point at your checkpoints. Example with three models:

```yaml
global:
  n_samples: 64
  temperature: 0.6
  seed: 0
  ks: [1, 8, 16, 32, 64]
  dataset_path: data/MedXpertQA-Text/test.parquet
  oe_base_config: examples/configs/test_medical_oe_passk.yaml
  agentic_base_config: examples/configs/test_medical.yaml

models:
  - label: "Instruct Baseline"
    path: checkpoints/instruct/

  - label: "Standard RL step-500"
    path: checkpoints/rl_step500/
    overrides:
      n_samples: 32  # quick sanity check with fewer samples

  - label: "Med-Agent-R1"
    path: checkpoints/med_agent_r1/
```

Replace `checkpoints/instruct/`, `checkpoints/rl_step500/`, and `checkpoints/med_agent_r1/` with your actual checkpoint paths. The `global` block sets defaults; per-model `overrides` take precedence.

#### 2. Run multi-model evaluation

```bash
python run_multi_model_exp.py --config experiments/my_models.yaml \
    --eval-type both \
    --output-dir experiments/run-$(date +%Y-%m-%d)
# Expect: Per-model JSON files written to experiments/run-YYYY-MM-DD/
# Each JSON: {"pass_at_k": {...}, "agentic_accuracy": ..., "manifest": {...}}
```

Use `--eval-type oe` to run only OE pass@k, or `--eval-type agentic` for only agentic eval.

Expected output directory structure:
```
experiments/run-2026-03-24/
├── Instruct_Baseline_oe.json
├── Instruct_Baseline_agentic.json
├── Standard_RL_step-500_oe.json
├── Standard_RL_step-500_agentic.json
├── Med-Agent-R1_oe.json
└── Med-Agent-R1_agentic.json
```

#### 3. Generate scatter plot

```bash
python scatter_plot.py \
    --exp-dir experiments/run-$(date +%Y-%m-%d) \
    --models-config experiments/my_models.yaml \
    --oe-k 32
# Expect: scatter.png (600 DPI) and scatter.pdf written to experiments/run-YYYY-MM-DD/
```

`--oe-k` selects which pass@k value to use for the X axis (default: 64). The scatter plot axes are:
- **X axis**: OE pass@k (open-ended knowledge boundary; higher = model knows more without tools)
- **Y axis**: Agentic accuracy (tool-augmented accuracy on MedXpertQA; higher = model uses tools effectively)

The script validates that all model JSONs share identical `manifest` fields (temperature, n_samples, seed, dataset hash, prompt template). If manifests differ across models, the script exits with an error — this prevents mixing results from different eval runs on the same plot.

---

### Step v2-4: Benchmark Evals (Optional)

Three supplementary benchmarks are available for additional evaluation signal: MMLU-Pro (Health+Biology, 10-option MCQ), PubMedQA (yes/no/maybe classification), and MedMCQA (4-option MCQ). Each eval script reads an output parquet from `alphaapollo-test` and writes a JSON result with `pass_at_1`, `n_questions`, and `benchmark_name`.

Run `alphaapollo-test` against each benchmark dataset first (see Step 4 / v1.0 quickstart), then compute accuracy:

```bash
# MMLU-Pro (Health + Biology categories)
python -m alphaapollo.eval.eval_bench_mmlu_pro \
    --input data/medical/eval_outputs/mmlu_pro_output.parquet \
    --output data/medical/eval_outputs/mmlu_pro_results.json

# PubMedQA (yes/no/maybe — use train split, no labeled test split exists)
python -m alphaapollo.eval.eval_bench_pubmedqa \
    --input data/medical/eval_outputs/pubmedqa_output.parquet \
    --output data/medical/eval_outputs/pubmedqa_results.json

# MedMCQA (use train or validation split — test split has no ground truth)
python -m alphaapollo.eval.eval_bench_medmcqa \
    --input data/medical/eval_outputs/medmcqa_output.parquet \
    --output data/medical/eval_outputs/medmcqa_results.json
```

Each JSON result contains `pass_at_1` (overall accuracy), `n_questions`, `malformed_count`, and `benchmark_name`. The `benchmark_name` field (`"mmlu_pro"`, `"pubmedqa"`, `"medmcqa"`) makes results directly identifiable for cross-benchmark comparison tables.
