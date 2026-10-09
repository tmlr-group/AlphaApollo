# Yiming：Agent 与 Agent+STATE 实验运行指南

代码基线：已合并 [PR #601](https://github.com/tmlr-group/AlphaApollo/pull/601) 和 [PR #603](https://github.com/tmlr-group/AlphaApollo/pull/603) 的提交 `beddf50794a4cf3c2fb9a75f2bede33f72791f6e`。本说明还包含 `codex/state-shared-gpu` 分支的共卡补丁，目前待发布。核对日期：2026-10-09。

本轮比较 Agent 与 Agent+STATE 对官方 PerturbHD 候选扰动的排序结果。入口是 `examples/bio/agent_state_comparison/run.sh`，运行顺序为：

**准备数据和模型 → 配置环境 → 验证 STATE → 预检 → 推理 → 评分。**

本说明使用 #601/#603 的实验配置。Mini_Cell allocation CLI 和旧 Gene Discovery 的 N 轮/K 次工具配置属于其他实验入口。`yiming-tool-handoff.md` 仍用于工具开发分工。

**当前准备状态：工程环境已做实测，正式实验的全部资产尚未验证齐全。** 请按下表区分已完成的检查和待完成项。

| 内容 | 验证状态 | 启动正式实验前的动作 |
| --- | --- | --- |
| 主机代码环境 | Python 3.13.13；AnnData 0.13.4、NumPy 2.5.3、SciPy 1.18.1；已运行相关离线测试 | 在实际实验节点安装，并运行第 3 节检查 |
| 容器环境 | Podman 5.8.3；修正为 conmon 2.2.1 后，三次 8 MiB 二进制传输均完整 | 核对 Podman 实际使用的 conmon，并完成工程 benchmark |
| K562 工程数据与模型 | 两个独立 worker 在同一卡常驻；8 次推理的矩阵、元数据和 effects 与 native 完全一致，最低空闲显存 37.2 GiB | 按第 6 节验证本轮所选镜像和输入 |
| RPE1、HepG2、Jurkat 实际模型 | 尚未逐一加载和对照；四模型共卡路由仅通过离线测试 | 准备经审查的模型镜像，逐一验证，再进行共卡测试 |
| 正式实验资产 | 尚未完成真实 Ready freeze、模型资格、冻结 readout、TRAIN 证据和七库快照的完整预检 | 填入第 2 节真实资产，运行第 7 节预检 |
| 正式推理与评分 | 尚未运行 100/400 个付费 LLM 会话和 TEST 评分 | 预检通过后执行第 8–9 节 |

## 1. 确定实验范围

| 设置 | K562：`k562.yaml` | 四细胞系：`four_cells.yaml` |
| --- | --- | --- |
| 细胞系 | K562 | K562、RPE1、HepG2、Jurkat |
| 官方数据划分 | split 1 | 每个细胞系都用 split 1 |
| 每个细胞系的任务 | 全部 50 个 Hallmarks，保留冻结数据包中的完整候选列表 | 相同 |
| 比较方法 | `agent_only`、`agent_state` | 相同 |
| 实验会话数 | 100 | 400 |
| 每个会话的工具调用上限 | 50 次尝试，失败、拒绝和缓存命中也计数 | 相同 |
| 每个 Agent+STATE 会话的推理调用上限 | 1 次初始推理，最多 10 次追加推理 | 相同 |
| STATE 细胞数 | 输入 64 个对照细胞；每次推理生成 64 个对照细胞，每个候选生成 8 个目标细胞 | 相同 |
| 每次追加推理的候选数 | 最多 5 个 | 相同 |
| 并发上限 | 4 个实验会话、4 个 LLM 请求；每张 GPU 同时执行 1 次 STATE 推理 | 相同 |
| 全部会话累计 token 上限 | 1,200 万 | 4,800 万 |

一个**实验会话（episode）**对应一个细胞系、一个 Hallmark、一种方法和一个计算随机种子。随机种子控制计算，不改变官方训练集（TRAIN）、验证集（VAL）和测试集（TEST）的划分。

每次 LLM 请求最多使用 60,000 tokens，其中输出最多 16,384 tokens。每个会话最多使用 120,000 tokens、发送 51 次 LLM 请求。token 数包含输入与输出，API 费用按供应商返回的 `usage` 记录。

**K562 与四细胞系实验，正式评分范围只选一个。** 两者使用相同的 K562 测试集评分范围。如果目标是四细胞系，先用工程测试数据调通环境，再对完整四细胞系结果评分。先对正式 K562 评分会消耗该范围的评分次数，之后四细胞系实验无法再次对它评分。

### 按 GPU 资源选择推理模式

| `state_execution.mode` | 执行方式 | 使用条件 |
| --- | --- | --- |
| `native` | 每次推理创建容器并加载模型；默认模式 | 多个细胞系可以共用 GPU，同一张卡上的 STATE 调用串行执行 |
| `resident` | 每个模型有独立 worker，在整个实验运行期间保留在 GPU 上 | 多个模型可以共用 GPU；先验证所选模型及其共卡显存用量 |
| `resident_graph` | 模型常驻，并使用 CUDA Graph 减少重复前向计算的调度开销 | 同样支持共卡；还需验证各模型的 Graph 输出和额外显存占用 |

四细胞系可以分配到两张卡，例如 K562/RPE1 使用第一张，HepG2/Jurkat 使用第二张。在 `unit_assets.yaml` 中为同一卡上的细胞系填写相同的 `gpu`。runner 按实验任务选择对应模型；多个模型同时常驻，同一卡上的推理请求排队执行。启动时逐一加载模型，并检查实际剩余显存。

## 2. 准备数据、模型和配置文件

请向实验负责人获取以下内容，并确认每个文件的实际路径、SHA-256 校验值和审查记录。仓库中的模板用于说明格式，填写后才能运行。

| 准备项 | 配置位置 | 检查内容 |
| --- | --- | --- |
| 已验收的冻结数据包（Ready freeze） | `runtime.yaml: freeze_root` | 官方任务和数据划分、完整候选列表、50 个 Hallmarks、评分器配置齐全 |
| STATE 模型配置与审查记录 | `bindings_root`、`review_inventory` | 审查覆盖规范要求的八个模型；所选模型对本次任务为 `eligible`，包括候选覆盖、TRAIN/TEST 隔离、表达轴和许可证 |
| 每个细胞系的对照细胞 H5AD | `unit_assets.yaml: basal` | 恰好 64 行；`gene=non-targeting`；`cell_line` 为对应细胞系的小写名称；基因顺序与模型一致 |
| 冻结的 Hallmark 预测头 JSON（readout） | `readout` | 仅用官方 TRAIN 拟合，覆盖全部 50 个 Hallmarks，文件校验值与审查记录一致 |
| 每个 Hallmark 的公开 TRAIN 示例 | `train_examples` | `{pert, mean_diff}` 记录，覆盖全部 50 个 Hallmarks，扰动都属于官方 TRAIN |
| 已发布的 STATE TRAIN 预测 | `train_prediction` | 细胞系和基因顺序正确，包含 TRAIN 扰动与对照细胞；两种方法共用 |
| 分析工具配置与镜像 | `analysis` | 固定镜像校验值、元数据列、对照标签，以及解释结果使用的基因集 |
| 七个数据库的查询快照 | `database_snapshot` | SQLite 缓存和 YAML 配置的校验值正确，所需查询可以离线读取 |
| 测试集评分记录 | `evaluator_ledger_root` | 使用实验共享的持久记录，本次测试集评分范围尚未使用 |

`runtime.yaml` 中的相对路径以该文件所在目录为基准。`unit_assets.yaml` 中的文件路径以 unit assets 文件所在目录为基准。

文件的 `sha256` 字段填写 **64 位十六进制校验值，不加 `sha256:` 前缀**：

```bash
sha256sum /path/to/asset
```

镜像引用使用 `name@sha256:<digest>`。readout 的审查字段 `phenotype_projection_digest` 使用 `sha256:<文件校验值>`，由实验负责人同步审查记录。

如果需要导出已有的标准化器和线性预测头，查看 `export_readout.py --help`。导出保留已有预测头的计算，不重新拟合。正式 Hallmark 分数由这个冻结预测头计算。

`prepare_splits.sh` 可以从官方 ZIP 导入数据划分。之后还需完成 conform/build/freeze 流程，得到 Ready freeze。数据和模型未准备完整时，先做离线测试和工程验证；第 7 节的预检通过后再启动付费 LLM 推理。

## 3. 固定代码版本，配置环境

以下命令在 GPU 计算节点执行。如果使用 DAAI，先确认节点角色，再进入 Slurm 分配的计算节点。安装、Python、数据准备、Podman 和推理都在计算节点运行；master node 只执行允许的轻量管理操作和 Slurm 提交。

共卡补丁发布后，在新目录检出本轮代码。仅检出上述 main 基线仍会拒绝常驻模式共卡。先确认实验负责人已发布该分支，再执行：

```bash
git clone git@github.com:tmlr-group/AlphaApollo.git AlphaApollo-experiments
cd AlphaApollo-experiments
git fetch origin codex/state-shared-gpu
git checkout --detach FETCH_HEAD
git rev-parse HEAD

python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' \
  anndata==0.13.4 numpy==2.5.3 scipy==1.18.1 pyyaml

export PYTHON=python
export PYTHONPATH="$(pwd -P)"
comparison_dir="$(pwd -P)/examples/bio/agent_state_comparison"

"$PYTHON" -m unittest discover \
  -s examples/bio/agent_state_comparison -p test_experiments.py -q
```

保存 `git rev-parse HEAD` 输出的完整提交号，预检、推理和评分均使用该提交。成功条件：离线测试返回 0。容器提供 STATE 所需的 Torch 和 arc-state，主机 Python 环境负责运行实验脚本、读取数据和校验结果。本次实测主机为 Python 3.13.13，STATE 容器为 Python 3.12、Torch 2.7.0+cu126。

计算节点还需要可用的 rootless Podman、NVIDIA CDI，以及固定到校验值的本地 STATE 和分析工具镜像。查看 GPU：

```bash
podman --version
podman info --format '{{.Host.Conmon}}'
nvidia-smi --query-gpu=index,uuid,memory.total,memory.free --format=csv
```

在 `unit_assets.yaml` 中填入本次分配的 GPU 编号或 UUID。Slurm 作业只使用分配给自己的设备。模板中的 GPU 7 是示例，需要按当前机器和推理模式修改。

Podman 版本正确还不够，需要核对实际使用的 conmon。本次环境中，Podman 5.8.3 默认选择了系统 conmon 2.0.25，造成预测文件传输截断；改用安装目录中的 conmon 2.2.1 后传输对照通过。

如果当前节点也选中了旧 conmon，则在实验目录新建 `containers.conf`，填写正确二进制的绝对路径：

```toml
[engine]
conmon_path = ["/absolute/path/to/podman-installation/bin/conmon"]
```

让本次实验进程读取该配置，并确认实际版本：

```bash
export CONTAINERS_CONF_OVERRIDE=/absolute/path/to/experiment/containers.conf
podman info --format '{{.Host.Conmon}}'
```

该环境变量会传给 runner 启动的 Podman 子进程。配置方式见 [containers.conf 官方说明](https://github.com/containers/common/blob/main/docs/containers.conf.5.md)。使用这套配置完成第 6 节工程 benchmark，再运行正式预检。

## 4. 创建实验配置

新建一个目录保存本轮配置。预检、推理、评分各使用独立的新输出目录。替换下面的路径：

```bash
operator_root='/absolute/path/to/experiment-operator-directory'
mkdir "$operator_root"
cp "$comparison_dir/k562.yaml" "$operator_root/experiment.yaml"
# 若本轮选四细胞系，上面改为复制 four_cells.yaml。
cp "$comparison_dir/runtime.example.yaml" "$operator_root/runtime.yaml"
cp "$comparison_dir/unit_assets.example.yaml" "$operator_root/unit_assets.yaml"
```

在 `experiment.yaml` 中填入供应商实际支持工具调用的 LLM 模型 ID。保留原配置中的实验范围和预算：

```yaml
agent:
  model: REPLACE_WITH_MODEL_ID
  output_token_field: max_tokens
  request_options: {}
  # 其余字段保留原 recipe；此片段只展示需要编辑的位置。
```

在 `runtime.yaml` 中填写第 2 节的数据与模型路径，以及 API 地址：

```yaml
api_base: https://your-provider.example/v1
api_key_env: LLM_API_KEY
state_execution:
  mode: native
  gpu_memory_limit_gib: 12
  min_free_gib: 12
```

runner 会在 API 地址后追加 `/chat/completions`。接口需要支持函数工具调用、`tool_choice=auto/none`、非流式回复和 `usage.total_tokens`。

如果供应商要求，用 `max_completion_tokens` 替换 `output_token_field`。需要 `reasoning_effort` 或 `thinking` 时，将参数放入 `request_options`；两种方法使用相同配置。默认不发送这些参数。YAML 只保存密钥的环境变量名称，实际密钥在运行时从环境读取。

在 `unit_assets.yaml` 中填入每个所选细胞系的 `model_id`、`gpu` 和五个文件配置。K562 实验只读取 K562 节，四细胞系实验读取全部四节。预检会检查模型是否满足本次评测要求，请保留真实的训练成员信息。

## 5. 准备数据库查询快照

已有验证通过的快照时，直接填写快照路径和校验值。需要新快照时，在允许访问公共数据库的计算环境运行：

```bash
freeze_root='/absolute/path/to/ready-freeze'
"$PYTHON" "$comparison_dir/prepare_database.py" \
  --config "$operator_root/experiment.yaml" \
  --freeze-root "$freeze_root" \
  --out "$operator_root/database"

sha256sum "$operator_root/database/snapshot.yaml"
```

成功条件：`database/acceptance.json` 中 `status=snapshot_ready`。将快照路径和校验值写入 `runtime.yaml`：

```yaml
database_snapshot:
  path: database/snapshot.yaml
  sha256: REPLACE_WITH_64_HEX_FILE_SHA256
```

本轮使用 PubMed、Open Targets、STRING、UniProt、Reactome、GO 和 HPA，不启用 KEGG。

实验会话只读取冻结的查询结果。缓存缺失时不会改用在线查询。请用本轮代码准备并验证快照，包含补充上下文查询的响应，随后保留完整 SQLite 缓存。

## 6. 验证常驻推理与 CUDA Graph

使用 `native` 时，直接进入第 7 节。启用常驻模式前，为每个所选模型准备包含 `state_worker.py` 且已审查的镜像。

可以接收实验负责人准备好的镜像，也可以按[常驻 STATE 文档](https://github.com/tmlr-group/AlphaApollo/blob/beddf50794a4cf3c2fb9a75f2bede33f72791f6e/docs/apollo-bio/state-resident-runtime.md)构建。A100 构建脚本需要设置 `STATE_MODEL_DIR`、`STATE_BINDING`、`STATE_PYTHON`、`BIO_VC_IMAGE_TAG` 和构建临时目录。

准备好镜像后，更新本轮模型配置中的 `runtime_binding.image_reference`。checkpoint、模型定义和公开映射保持一致，并保存新镜像的审查记录。常驻模式所用镜像必须包含 worker。

### 运行工程 benchmark

使用已审查的公开或已发布数据：64 个对照细胞、与模型一致的完整基因顺序，以及至少 100 个不同候选的 TSV。TSV 前 100 行的 `num_cells` 均为 8。

```bash
"$PYTHON" examples/bio/benchmark_state_runtime.py \
  --binding /path/to/reviewed-native-state-binding.yaml \
  --optimized-image 'registry/state-resident@sha256:REPLACE_WITH_64_HEX_DIGEST' \
  --basal /path/to/engineering-basal-64.h5ad \
  --candidates /path/to/engineering-candidates.tsv \
  --gpus GPU_UUID_1 \
  --agents 4 --repeats 3 \
  --out "$operator_root/state-engineering-benchmark"
```

有两张已分配 GPU 时，可写成 `--gpus GPU_UUID_1 GPU_UUID_2`。

benchmark 比较 native、resident 和 resident_graph，检查不同随机种子、候选顺序和候选数量下的预测矩阵、元数据与 effects 是否一致。性能测试包括：

- 串行执行 100 次单候选推理。
- 一次推理处理 100 个候选。
- 四个模拟 agent 并发，每个依次对 100 个候选推理，再追加两次，每次 5 个候选。

默认重复三次。三轮模拟用于工程压测；正式实验仍保留完整候选列表和最多 11 次 STATE 推理调用的设置。

成功条件：命令返回 0，`summary.json` 中 `status=passed`，每张 GPU 的 `paired_matrix_metadata_effects=true`。保留各 GPU 的 `progress.json` 和完整结果文件，分别报告启动耗时与模型启动后的推理耗时。benchmark 不调用 LLM，也不执行测试集评分。

### 启用优化模式

所选模型通过对照后，在正式配置中启用常驻模式：

```yaml
state_execution:
  mode: resident
  gpu_memory_limit_gib: 12
  min_free_gib: 12
```

同一模型的 Graph 对照通过后，可改为 `resident_graph`。Graph 使用 FP32，关闭 TF32，保留原生批大小 B=1，支持 8 和 64 个细胞的计算窗口。首次捕获时比较普通前向计算与 Graph 的预测；不一致则 worker 退出。

两个显存参数分别表示：

- `gpu_memory_limit_gib: 12`：每个 worker 的 Torch allocator 上限为 12 GiB，不会提前预留 12 GiB。
- `min_free_gib: 12`：整张卡至少保留 12 GiB 空闲显存。

每个 worker 启动前，该卡必须仍有至少 **24 GiB 空闲显存**。已加载模型和 Graph 的实际显存占用会影响后续 worker 的准入。每次前向计算前和每次请求结束后再次检查至少 12 GiB 空闲显存。正式配置保持每张 GPU 同时执行一次 STATE 推理、最多四个 LLM 请求。

## 7. 运行预检（preflight）

```bash
bash "$comparison_dir/run.sh" summary "$operator_root/experiment.yaml"
bash "$comparison_dir/run.sh" preflight \
  "$operator_root/experiment.yaml" "$operator_root/runtime.yaml" \
  "$operator_root/preflight"
```

summary 应显示 100 或 400 个实验会话、`tool_cap_per_episode=50`、`STATE_calls_per_state_episode=11`。

预检检查数据包身份、模型评测资格、对照细胞、冻结预测头、公开 TRAIN 输入、数据库查询、评分器配置，以及测试集评分范围是否已使用。

- `native` 预检不启动 STATE。
- 常驻模式预检会启动、加载并验证 worker，随后关闭。
- 两种预检均不调用 LLM，不生成 STATE 预测，也不使用测试集评分次数。

成功条件：返回 0，终端输出和 `preflight/preflight.json` 中 `status=preflight_passed`。保存 `state-runtime.json`，其中 `schema_version=2`，`workers` 按实验任务记录 GPU 与模型 manifest。共卡任务仍应分别出现，逐一核对模型身份、推理模式和显存设置。

预检不需要 API key，但需要提前填好 API 地址、模型 ID 和全部数据配置。如果失败，修复报错后使用新的预检输出目录再运行。

## 8. 运行推理（infer）

使用同一代码版本、同一配置和新的推理输出目录。runner 从环境变量读取 API key，不自动加载 `.env`：

```bash
set +x
read -rsp 'LLM API key: ' LLM_API_KEY
export LLM_API_KEY
bash "$comparison_dir/run.sh" infer \
  "$operator_root/experiment.yaml" "$operator_root/runtime.yaml" \
  "$operator_root/inference"
unset LLM_API_KEY
```

`infer` 会重新执行预检。常驻 worker 在整个实验运行期间保留，各实验会话分别保存自己的结果文件和 STATE 调用记录。

成功条件：返回 0，生成 `inference/predictions.lock.json`，其中 `status=complete`，覆盖全部 100 或 400 个实验会话。

### STATE 何时执行？

对 `agent_state`，协调器在首次 LLM 请求前自动执行**初始推理（scout）**：为完整候选列表中的每个扰动生成 8 个细胞，再通过冻结预测头计算 Hallmark 分数。

之后，agent 可以调用 `state_predict` 执行**追加推理（append）**。每次选择 1–5 个候选，每候选生成 8 个细胞，最多追加 10 次。agent 决定实际追加次数；11 次是初始与追加推理的总上限。

初始推理计入 STATE 调用次数，不占用 agent 的 50 次工具尝试。每次追加推理同时计入一次 STATE 调用和一次工具尝试。若完整候选数为 C，目标细胞生成上限为 `8*C+400`。分析已有预测不会增加 STATE 调用次数。

`agent_only` 使用七个公共工具，并读取与 Agent+STATE 相同的公开 TRAIN 证据。它的 STATE 推理调用次数为 0。它不使用 `state_predict`、`response_analyze` 和 `effect_to_hit_rank` 三个新增工具。

查看 `scout.json`、`state-budget.json` 和工具调用记录，可确认 STATE 的执行情况、调用次数与生成细胞数。

### 保存运行记录

日志自动保存：

```text
inference/
  preflight.json
  state-runtime.json
  predictions.lock.json
  episodes/<episode-digest>/
    identity.json
    model-input.json
    messages.json
    request-N.json / api-N.raw / api-N.json
    tool-N.json
    scout.json / state-budget.json      # STATE episodes
    artifacts/
    inflight.json
    scores.json
    receipt.json
```

保留整个推理目录，包括失败记录、原始 API 响应、供应商返回的推理内容、工具输入输出、H5AD 和 sandbox 执行记录。API 认证 header 不写入请求文件，大文件放在实验存储中。

发生失败时，已启动的会话保存实际资源消耗，尚未启动的任务取消。当前 runner 不自动续跑，也不自动重试计费状态不确定的 API 请求。请保留失败目录、定位原因；重新推理时使用新输出目录，并核对测试集评分记录。

## 9. 运行评分（grade）

确认全部会话的 `receipt.json` 状态为 `completed`，所有候选分数有限，且 `predictions.lock.json` 为 `complete`，再运行：

```bash
bash "$comparison_dir/run.sh" grade \
  "$operator_root/experiment.yaml" "$operator_root/runtime.yaml" \
  "$operator_root/inference" "$operator_root/grade"
```

评分使用与推理阶段相同的代码、实验配置、运行配置、提示词、工具参数定义、数据与共享评分记录。

Grade 先校验全部预测和文件校验值，再对每个细胞系评分一次，同时评估两种方法。K562 使用一次测试集评分，四细胞系使用四次。评分器执行失败也会计入已使用次数；不要删除或重置共享记录。

成功条件：返回 0，`grade/acceptance.json` 中 `status=graded`，会话数正确，`new_TEST_claims` 为 1 或 4。结果还包括各细胞系 JSON、评分记录、`macro` 和 `paired_delta`。

报告 Recall@5% budget 与 Recall@20% FDR，分别列出各细胞系结果、各细胞系等权平均的结果（macro mean），以及 `Agent+STATE − Agent` 的差值。实验完成的标准是设置符合实验要求、结果完整；差值可以为正或为负。

## 10. 常见问题

| 现象 | 检查与处理 |
| --- | --- |
| 缺少 `state_runtime` 模块 | 确认代码版本和 editable 安装目录正确，并按第 3 节设置 `PYTHONPATH` |
| `missing or changed bound file` | 检查相对路径基准、文件内容与 SHA-256；文件变化后更新审查记录 |
| `STATE ineligible/unresolved` | 检查训练成员、完整候选覆盖、预测头审查与许可证；由实验负责人补充证据或更换合格模型 |
| `protected TEST scope already consumed` | 保留共享记录，使用已有评分结果，并联系实验负责人核对本轮评分范围 |
| 数据库预检失败或缓存缺失 | 用本轮代码准备七个数据库的完整快照，确认所需查询与上下文能离线读取 |
| `resident mode requires one unit per GPU` | 使用包含共卡补丁的代码版本；旧 main 基线仍有限制 |
| `sandbox output changed while copying to the host` | 检查 Podman 实际使用的 conmon；修正环境后重新运行工程对照，确认文件完整 |
| worker 无法启动或身份不匹配 | 检查镜像是否包含 worker、镜像校验值、CDI，以及默认要求的 24 GiB 空闲显存 |
| Graph 形状或输出一致性检查失败 | 保留工程结果，检查模型与 8/64 个细胞的原生计算窗口，通过验证后再启用 Graph |
| API 超时或未生成完整预测封存文件 | 检查原始响应、`inflight.json` 与失败记录；保留计费不确定的请求记录，修复后重新安排推理 |
| Grade 报配置或代码变化 | 使用推理阶段固定的代码、配置与数据，核对文件校验值后再决定是否评分 |

## 11. 完成后交付什么

- 固定的 Git 提交、Python 和依赖版本、实验配置与运行配置副本，以及文件校验值。API key 单独保管。
- 预检结果、STATE 工程对照和 GPU 资源记录；常驻模式还需镜像校验值与 worker 身份记录。
- 完整推理目录、各会话的交互记录、结果文件、STATE 调用记录和预测封存文件。
- 评分目录、测试集评分记录、两项 Recall 指标、平均值和配对差值。
- 失败与未完成项。速度结果使用本轮可复现 benchmark；历史“98 分钟 offload”对照需补齐原输入和 offload 设置。

## 代码与验证依据

- [本轮 runner 与运行说明](../../examples/bio/agent_state_comparison/README.md)：实验配置、数据绑定、预检、推理和评分。
- [STATE 常驻实现说明](state-resident-runtime.md)：共卡模型路由、显存限制、worker 生命周期、输出一致性和 benchmark。
- 两套 summary 分别为 100/400 个会话、50 次工具尝试和最多 11 次 STATE 推理；含共卡补丁的离线 `test_experiments.py` 共 27 项通过。
- 相关 Bio 工具、Podman、Bio 示例和实验 runner 回归测试共 843 项通过、9 项跳过；修改后的 runner 另行通过 27 项测试、Ruff 和 diff 检查。
- 共卡实测使用两个独立 K562 worker，分别为 resident 和 resident_graph。四类输入为 100 候选初始推理、5 候选追加、改变顺序与种子的追加、单候选推理，共 8 次；预测矩阵、元数据和 effects 均与 native 完全一致。
- 两个 worker 的启动耗时分别为 21.95/22.20 秒；测试期间最低空闲显存为 38,103 MiB，结束后恢复为 40,465 MiB。该结果验证了 K562 双 worker 共卡；四细胞系实际模型仍需单独验证。
- 本次未运行三次重复的完整 100 单候选压测，也未完成正式资产的真实 preflight、付费 LLM 会话和 TEST 评分。启用正式实验前，完成第 2、6、7 节要求。
