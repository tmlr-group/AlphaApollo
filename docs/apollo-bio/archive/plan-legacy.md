# Apollo-Bio 历史计划与实验记录

> [!warning] 已归档
> 本文件保存 2026-08-15 前的实施计划、实验结果与失败分析，不是当前执行计划。
> 当前计划见 [`../plan.md`](../plan.md)。

> [!abstract] 本文定位
> `design.md` §0 是当前唯一的目标与 benchmark 合同。本文先规划公开 Perturbation Extrapolation
> 的 Replogle–Nadig gene track 与 Tahoe-100M drug track，再保留旧 selection loop 开发过程中已经发生的实验、失败判断和死路。
> 后半部分是历史日志，不是正式结果；其中任何 `effect_real`、rank 或 p 值都不属于当前 benchmark。

- 分支：`apollo-bio`
- 基线：`origin/main@8c14db7c`（与 `design.md` §5 基线证据一致）
- 落点：`alphaapollo/workflows/bio/`

## 0. 可执行目标与剩余任务

### 0.1 Definition of done

当前 demo 完成不是“LLM、STATE 和 UI 都跑过”，而是 Apollo-Bio 使用 STATE 对两个冻结的外部
split 产生全部 non-panel predictions，并由隔离 evaluator 对隐藏实测细胞复算：

```text
G1: Replogle reference + query control/panel → STATE → non-panel predicted cells → six measurements
D1: Tahoe reference + query control/panel → STATE → non-panel predicted cells → six measurements
```

最终交付至少包含 upstream manifest、method-visible input refs、完整 candidate ranking、predicted-cell
artifacts、measurement artifacts、control scores、tool trajectory 和 provenance report。Apollo-Bio
不增加 task-specific metric 或 overall score。

### 0.2 具体工作包

| ID | 任务 | 产物 | 验收 |
| --- | --- | --- | --- |
| B0 | 冻结 upstream | Perturbation Extrapolation code/splits、STATE、cell-eval、Replogle–Nadig 与 Tahoe-100M revisions/hashes/licenses | URL/revision/schema/metric IDs 写入 manifest，upstream 变化不静默跟随 |
| B1 | 上游复现 dry run | Rhaister/mean controls/half-sample reference 的公开 split logs | 至少各跑一个 gene/drug split；solution 与 method workspace 隔离 |
| B2 | STATE compatibility | 两个 track 的 gene/HVG/context/control/perturbation/dose compatibility report | 全部 non-panel rows 可表示；不支持时 fail closed，不删 test rows |
| B3 | G1 adapter 与 run | Replogle inputs → genetic STATE → predicted cells/statistics/ranking | 对 4 个公开 splits 逐步跑通；隐藏 Perturb-seq 只进入 evaluator |
| B4 | D1 adapter 与 run | Tahoe inputs → ST-Tahoe → predicted cells/statistics/ranking | 对 5 个公开 splits 逐步跑通；隐藏 treated cells 只进入 evaluator |
| B5 | 固定 evaluator | 六类 measurement 的 per-condition/per-context/per-split artifacts | 与冻结上游实现数值一致；不改 metric、阈值或聚合 |
| B6 | Apollo orchestration | agent 读取合同、检索候选、编排 STATE、提交全部 predictions | 不读 solution；不能只提交成功案例；非法调用最多按既定策略修复 |
| B7 | 可复算报告 | rankings、predictions、six measurements、controls、runtime、provenance | 同一 artifact 离线复评一致；不生成自定义 overall score |

当前 B0–B7 均未完成。现有 STATE selection loop 不能作为这些 work package 的验收证据。

### 0.3 明确的评测边界

- G1/D1 的 task、panel/non-panel split 与 measurement 全部来自冻结的 Perturbation Extrapolation upstream。
- G1 是 Replogle–Nadig context-specific gene-perturbation discovery；D1 是 Tahoe-100M context-specific phenotypic drug discovery。
- STATE 必须实际产生 predicted cells；不能由查表、LLM judgement 或另一个 baseline 冒充。
- `effect_real`、rank sum、random-null p-value 不进入任何当前结果表。
- 原 `open/listed`、`fake/released/real` 是 historical prototype 参数，不映射成上游 benchmark modes。
- checkpoint 不覆盖上游 split 时记录 incompatible；不通过缩小 candidate universe“接通”。
- evaluator workspace 可以读取 solution；agent/method workspace 不能。日志和 UI 也不得泄漏 solution。
- 任意新 gene/drug 只能作为 out-of-benchmark hypothesis；没有隐藏湿实验 measurement 就不能计分。

### 0.4 实施顺序

1. B0：固定 upstream code、split files、STATE/cell-eval revisions、数据版本与 hashes。
2. B1：先复现公开 baseline/control 和 six-measurement evaluator，同时验证 solution isolation。
3. B2：对两个 released checkpoints 做完整 compatibility matrix；不通过时先解决模型/数据合同。
4. B3：先用一个 Replogle split 跑通 G1，再扩展到 4 splits。
5. B4：先用一个 Tahoe split 跑通 D1，再扩展到 5 splits；大数据阶段允许按 upstream recipe 分批推理。
6. B5：冻结 evaluator artifacts 并与上游结果对齐后，才接 agent、candidate explanations 和 UI。
7. B6/B7：agent 必须提交全部 non-panel predictions；报告展示原始 six measurements 与 baselines。

### 0.5 原始 v1 实施范围（历史记录）

**做：** 一个能反复运行的 `LLM 提议扰动 → STATE 预测 → 打分 → 结果回灌 LLM → 下一轮` 闭环，且该闭环对**三类扰动**都成立：

- **T1 gene perturbation** —— CRISPRi 基因敲低（`design.md` 的现有主线）
- **T2 molecular perturbation** —— 化合物 + 浓度扰动（新增）
- **T3 cytokine perturbation** —— 原代免疫细胞的细胞因子扰动（实施中新增）

**明确推迟（不是砍掉，是排到 v2）：**

| 推迟项 | 为什么现在不做 |
| --- | --- |
| 七个 `ToolSpec` / `ToolBridge` / 白名单分发 | 本版 LLM 只需要产出一个结构化 proposal，不需要工具发现与选择 |
| Evo 2 / `sequence.get` / GRCh38 FASTA | 序列证据不参与 LLM↔VC 闭环 |
| scanpy 工具化 | 数据准备本版当成离线一次性脚本，不进闭环 |
| `cell-eval` CLI | 先用本地打分函数闭环；见 §4.3 |
| reviewer / 多 agent | 单 agent 闭环先跑通。**2026-08-14 决定：planner 与 reviewer 都是 sonnet subagent，Qwen 与 Gemma 不进本项目**，见 §5 |
| Gradio UI / replay bundle | 闭环没稳定之前做 UI 是浪费 |

## 1. 闭环长什么样

```mermaid
flowchart LR
    SEED["dataset 摘要<br/>候选扰动列表"] --> LLM["LLM<br/>提议一个扰动"]
    LLM --> V["校验<br/>在 checkpoint pert map 内 + 未试过"]
    V -->|ok| VC["STATE Virtual Cell<br/>predict 表达"]
    V -->|reject| LLM
    VC --> S["打分<br/>effect_real / effect_pred / Pearson Δ / DEG overlap"]
    S --> SUM["结果摘要"]
    SUM --> LLM
    S --> RUN["runs/bio/&lt;run_id&gt;/"]
```

**一轮 = 一次 `generate` + 一次 STATE 推理 + 一次打分。**

- 输入 LLM 的上下文：dataset 摘要 + 候选空间 + 历史各轮的 `(扰动, 分数)`。
- LLM 输出固定 JSON（字段随任务而异，见 §2）。
- 校验不通过（不在 checkpoint 的 perturbation map 里、或已试过）→ 把原因回灌，重来一轮，**不调 STATE**。
- 终止：`stop: true` 或达到 `--rounds N`。

### 1.1 本版最大的简化：structured output，不是 tool-calling

LLM 在这个闭环里只做一件事——产出一个 proposal。用 `GenerationRequest` 拿到文本再解析 JSON 就够了，直接省掉 `ToolSpec` → `to_openai_tool()` → `normalize()` → `ToolBridge.dispatch` → `DefaultEnvironment` → `AlphaApolloAgentRuntime` 整条链，也绕开了附录 A 记录的 `PUBLIC_TOOL_IDS` 校验坑。

v2 需要「LLM 自己选工具」时再把这条链接回来；那时 `vc.py` 的两个函数原封不动变成工具实现，闭环逻辑不用重写。

## 2. 初始两个任务与后来新增的 T3

下表记录最初冻结的 T1/T2；实施中加入的 T3 cytokine 见 §2.7。三个名字和候选集合只属于历史
selection experiment，不映射为当前 G1/D1 external benchmark tracks。

两个任务共用同一份 `loop.py`、`score.py`、`vc.py`。**差异只有一个 `Task` 常量和一个 `if`**——这正是本版要证明的东西：闭环与扰动类型无关。它还顺带覆盖了 `design.md` §6.2 P1 里的 Gene Discovery 与 Drug Discovery 两条。

| | **T1 gene perturbation** | **T2 molecular perturbation** |
| --- | --- | --- |
| 数据集 | `arcinstitute/Replogle-Nadig-Preprint`，K562 essential（revision 见 `design.md` §5.3） | `tahoebio/Tahoe-100M` |
| checkpoint | `arcinstitute/ST-HVG-Replogle` `fewshot/k562`（revision/SHA 见 `design.md` §5.4） | `arcinstitute/ST-HVG-Tahoe` rev `ca6b7519`（**不是** `ST-Tahoe`，那个 404，见 §2.3） |
| 扰动身份 | Ensembl gene ID / gene symbol | `drugname_drugconc`：化合物 + 浓度 + 单位三元组，形如 `[('8-Hydroxyquinoline', 0.05, 'uM')]`（注意 `", "` 的空格） |
| `pert_col` | 数据检查后写入 manifest，**不猜**（`design.md` §5.4） | `drugname_drugconc` |
| control | `non-targeting` | `[('DMSO_TF', 0.0, 'uM')]`（完整字面值，非裸名） |
| 候选空间 | checkpoint `pert_onehot_map.pt` 里的 gene ∩ 切片中出现的 gene | checkpoint drug map ∩ 切片中出现的 `drugname_drugconc` |
| 额外需固定 | — | cell line（Tahoe 覆盖 50 个 cancer cell line，必须先冻结一个） |
| LLM proposal | `{"gene": "...", "reason": "...", "stop": false}` | `{"drug": "...", "conc": 0.05, "unit": "uM", "reason": "...", "stop": false}` |
| 数据状态 | ✅ 已就位（S2a，零下载） | ⏸️ 搁置，见 §2.4 |

### 2.1 对代码的影响：一个 dataclass 加一个函数

关键观察：**STATE 只认 `pert_col` 里的一个字符串。** 所以「扰动」在这个闭环里就是一个 `str`，不需要类层次。两个任务的差异只在「怎么从 LLM 的 JSON 拼出这个 str」——那是一个函数里的一个 `if`，不是一套多态。

```python
@dataclass(frozen=True)
class Task:
    name: str            # "gene" | "molecular"
    adata: Path
    model_dir: Path
    pert_col: str
    control: str
    candidates: tuple[str, ...]   # 合法 pert 值全集
    mode: str = "listed"          # "listed" 印候选表 | "open" 不印，见 §2.6

def to_pert_value(task: Task, proposal: dict) -> str:
    if task.name == "gene":
        return proposal["gene"]
    return str([(proposal["drug"], float(proposal["conc"]), proposal["unit"])])
```

T2 那行必须逐字符复刻 Tahoe 的字面格式——拼错的话 STATE 匹配不到扰动，可能不报错而静默返回 control。取 Python 对象的 repr 而不是手拼字符串，正是因为手拼那版漏了 `", "` 里的空格；详见 §2.3。`test_task.py` 对它做字符串级断言。

两个 `Task` 实例就是两行常量，和 `to_pert_value` 一起放在 `task.py`。**不建 `TaskSpec` 抽象、不往 dataclass 里塞 callable、不为两个变体造 Protocol。** 两个分支的 `if` 比一套多态短、也更容易看出两个任务到底差在哪。等真有第三、第四个任务再谈抽象。

`loop.py` 只吃 `Task`，不认识 gene 也不认识 drug。CLI 用 `--task gene|molecular` 选。

### 2.2 T2 的数据难点：Tahoe-100M 是 429 GB

`design.md` §6.3 明令「不做 Tahoe-100M 全量下载」，实测规模印证了这一点：parquet 格式、`expression_data` 表约 95.6M 行、全量约 429 GB，官方教程也建议用 streaming 而非下载。

本版做法：**只取一个 plate / 一个 cell line 的切片**（Tahoe 的 plate 编号 1–14），streaming 读取后落成一个小 h5ad，走与 T1 完全相同的 mini-subset 流程。新增 `scripts/prepare_tahoe_subset.py`。切片必须同时包含 `DMSO_TF` 对照与若干药物处理细胞，否则闭环没有 control 也没有 held-out real。

### 2.3 T2 已核实（2026-08-14）

之前标为待核实的五项已全部查清，完整记录在 `examples/bio/README.md`。三个结论值得单独拎出来：

**① 仓库名是错的。** `arcinstitute/ST-Tahoe` 返回 **404，根本不存在**——公开摘要里那个名字是错的。真实仓库是 `arcinstitute/ST-HVG-Tahoe`（2000 HVG 空间，与我们已有的 `ST-HVG-Replogle` 同构）与 `ST-SE-Tahoe`（state embedding 空间）。revision `ca6b751972493f8448e3256d1340ae70ad43e1e7`，非 gated，仓内带 `MODEL_LICENSE.md`。

**② 整库 514 GB，但推理只需 ~1.08 GB。** 随发布的 `adata_pred/adata_real` 是 **69.35 GB × 2**（fewshot）或 111.23 GB × 2（zeroshot），所以让 T1 白嫖的 `--vc released` 捷径在 T2 上不成立。

**③ `drugname_drugconc` 的字面格式我原先写错了。** checkpoint 真实 pert map 里是：

```text
[('(R)-Verapamil (hydrochloride)', 0.05, 'uM')]
[('DMSO_TF', 0.0, 'uM')]
```

**逗号后有空格**，而我按网页摘要拼的是 `[('Paclitaxel',1.0,'uM')]`——没有空格，在生产里会静默匹配不到任何扰动。control 也不是裸的 `DMSO_TF` 而是完整字面值。

修法反而更简单：`to_pert_value` 直接构造 Python 对象取 repr（`str([(drug, float(conc), unit)])`），天然带 `", "` 分隔，也天然处理 `(R)-Verapamil (hydrochloride)` 这种自带括号引号的药名。**拿真实 pert map 的 1138 个 key 逐个反解再渲染，1138/1138 逐字符还原。** 测试夹具也换成了真实字面值，并特意保留 `(R)-Verapamil` 作边界用例。

这条是「照着二手资料写、不对 ground truth 验证」会付出什么代价的直接证据——也说明 `design.md` 把这五项标成必须当场核实是对的。

### 2.4 T2 表达数据：仍未决

没有小份 Tahoe 数据。按代价排序：

| 来源 | 体积 | 说明 |
| --- | --- | --- |
| `arcinstitute/Tahoe-Preprint` `holdout_plate3.h5` | 16.2 GB | 最小的自足单元；14 个 holdout plate，16–61 GB |
| `tahoebio/Tahoe-100M` | ~429 GB parquet | 可 streaming，只拉到用的 shard；但要自己重建成 checkpoint 的 2000 HVG 空间 |
| `arcinstitute/State-Tahoe-Filtered` | 3.3 TB | 不考虑 |

`design.md` §6.3 明令不全量下载，所以是「一个 16.2 GB 的 plate」与「streaming 切片」二选一。无论选哪个，第一次真跑前都要拿实际 `obs` 列确认 control 标签与上面的字面值一致。

**2026-08-14 决定：T2 数据暂时搁置，原因是网络而非设计。** 本机出网在传输层挡掉了 Hugging Face：

```text
DNS   hf-mirror.com  -> 160.16.86.14      解析正常
TCP   160.16.86.14:443                     Connection timed out
DNS   huggingface.co -> 2a03:2880:...      解析正常
TCP   :443                                 Connection timed out
对照  pypi.org / files.pythonhosted.org    直连 200
```

不是 DNS 污染，所以**换镜像域名无效**；只有本地代理能过。在不使用代理的前提下，`ST-HVG-Tahoe` 的 1.08 GB 与任何 Tahoe 表达数据都取不到。

**换更小的本地数据也不成立。** 本机 `virtual_cell/experiments/op3_pilot/data/de_train.h5ad`（183 MB）是 OpenProblems 的小分子扰动数据，看似合适，实则不满足闭环的任何一条：文件里**没有 `X` 矩阵**（是 DE 统计量而非表达量），每个 (药, 细胞类型) 只有一行、是聚合值不是单细胞，没有剂量列，那 8 行 `control` 是 Belinostat/Dabrafenib 这类阳性对照而非溶剂对照，而且没有任何配套 checkpoint。

> [!note] 这段判断只记录旧 selection loop 当时的数据筛选，不适用于当前 G1/D1。当前任务必须
> 读取冻结 Perturbation Extrapolation split 指定的 control/panel cells，并严格隔离 non-panel solution。

**因此 T2 停在「格式已对 ground truth 验证、数据未取」这个状态**，代码侧不欠债：`to_pert_value` 对 1138 个真实 key 全部逐字符还原，测试夹具用的是真实字面值。取到数据后接上即可。

#### 2026-08-14 当天稍晚：死结解开，有两条路

上面那段结论只成立了几个小时。**封锁的是 Hugging Face 这一个域，不是出网本身**，而 Arc 已经把数据搬走了：

**路线 A — 零下载，今天就能跑。** 本机上一份 2.4 GB 的目录（7/26 某次 pilot 留下）不是模型权重，是 **Arc 自己发布的 eval 输出**。核实过：`C32_pred_de.csv` / `C32_real_de.csv` 各 1,470,000 行 = 735 个 drug×dose 条件 × 2000 基因，带 `target_mean` 与 `reference_mean`——正好是 `score()` 需要的三个向量；control 字面值就是 `[('DMSO_TF', 0.0, 'uM')]`，与 `PRESETS` 一致。**用我们自己的 `score()` 复算 Arc 的 `pearson_delta`：0.9523 vs 0.9534。** 所以 §2.3 ② 说的「`--vc released` 在 T2 上不成立」只对 `adata_pred/adata_real` 那条路成立，走 released 的 `*_de.csv` 是成立的。

**路线 B — 直连下载。** Arc 已迁到 **Google Cloud 公开桶** `gs://arc-institute-virtual-cell-atlas`（前缀 `tahoe100M/2025-02-25/`），`storage.googleapis.com` 本机直连可达。14 个 plate 全在，最小的 plate3 是 **13.2 GB**（比上表记的 16.2 GB 还小）。checkpoint 则在 **ModelScope** 的 `arcinstitute/ST-HVG-Tahoe`，字节数 `1,071,782,247`，与 HF 记录**完全一致**，已下载完成。

选 plate3 的依据不是体积而是覆盖度：把每个 plate 的 `drugname_drugconc` 与 735 个 eval 条件取交集，plate10/11 最高（70/96），plate3 是 64/96 且体积最小；plate12 只有 1/96，是明确的坑。链路约 1.2 MB/s，16 路并行不提速（瓶颈在链路不在连接数），plate3 约需 3 小时。

**换别的数据集这条路仍然走不通**，而且理由和网络无关：约束不是「找一份药物扰动数据」，而是候选必须落在 checkpoint 的 pert map 和 2000-HVG 空间里。sciPlex3、LINCS 换进来一个条件都匹配不上，只剩 `fake` predictor，等于没有 VC。要用它们就得自己训模型，那是 v1 范围外。

### 2.4b T2 跑起来了，以及它推翻了我一个判断

**卡点不是数据不够，是格式。** 上面说「`--vc released` 今天就能跑」只对了一半：数值确实都在，但 release 发的是 `*_de.csv`，而 `mean_expression` 读的是 h5ad。补了 `scripts/prepare_tahoe_released.py`——CSV 每行已经是「该条件的平均表达」，而 `mean_expression` 做的就是按标签取平均，所以**一个条件写成一行伪细胞是精确等价而非近似**。735 个 C32 条件全部落在 checkpoint 的 pert map 里。

于是 molecular 任务第一次在真实数据上跑通，**剂量这一维也第一次真正进了 loop**——而且它被当作反馈用起来了：第 12 轮 `Doxorubicin 1.0 uM` 被拒并告知「只有 0.05/0.5/5.0」，第 16 轮就改提 `5.0 uM` 并命中（rank 19/735）。

#### 探索性单次结果：T2 proposer 的 rank sum 优于随机 null

> [!warning] 非正式 benchmark 结论
> 本节是 prompt 与统计口径尚在迭代时得到的单次事后分析。它证明“结果可以被排名和证伪”，
> 但没有满足 `design.md` §0.5 的冻结协议与重复要求，不能表述成 Apollo-Bio 已稳定优于随机。

C32 的效应量分布比 T1 宽得多：`2.45 – 53.34`，中位数 `7.71`。sonnet 六轮命中的结果：

| 提案 | effect_real | 排名 | 分位 |
| --- | --- | --- | --- |
| Homoharringtonine 5.0 µM | 44.96 | **2 / 735** | 99.7 |
| Bortezomib 5.0 µM | 29.16 | 7 / 735 | 99.0 |
| Dinaciclib 5.0 µM | 25.29 | 16 / 735 | 97.8 |
| Doxorubicin 5.0 µM | 23.86 | 19 / 735 | 97.4 |
| Bortezomib 0.5 µM | 19.38 | 27 / 735 | 96.3 |
| Pimitespib 5.0 µM | 14.22 | 80 / 735 | 89.1 |

**六个全部 ≥ 89 分位。**均匀随机抽 6 次全部落在前 11% 的概率约 `1.7e-6`；best-of-6 的期望分位只有 85.7，它拿到 99.7。其中 Dinaciclib 与 Pimitespib 抄自 context 给看的 12 个样本，**但四个自己想的（含第 1 名 Homoharringtonine）全部 ≥ 96 分位**。

**为什么 T2 行而 T1 不行？**因为在 T2 上这个问题真的能靠生物学回答：「哪个药让转录组变化最大」的答案类是教科书级的——蛋白酶体抑制剂、翻译抑制剂、拓扑异构酶毒物，在最高剂量。T1 的「哪个必需基因敲低让 K562 变化最大」则是一个平坦、难预测的地形。**同一个 agent、同一套 context 机制，任务可答性不同，结果就完全不同。**

#### 我判断错了一件事：细胞系并不是关键

我原以为 context 不说细胞系对 T2 是致命的——理由是 C32 是黑色素瘤系、效应量第 1 名 `Encorafenib 0.5 µM = 53.34` 正是 BRAF 抑制剂。做了 A/B（同数据同任务，只差一句话）：

| 臂 | 尝试 | 命中 | 最好的一轮 | 排名 |
| --- | --- | --- | --- | --- |
| A 只字未提 | 24 | 6 | Homoharringtonine 5.0 µM `44.96` | **2 / 735** |
| B 明写「未告知，别假设谱系」 | 27 | 6 | Homoharringtonine 5.0 µM `44.96` | **2 / 735** |
| C 明说 "C32, a BRAF-mutant melanoma line" | 19 | 5 | Bortezomib 5.0 µM `29.16` | 7 / 735 |

**告诉它反而略差，而明写「未告知」与只字未提没有可测差别**（两臂都独立地找到同一个 rank 2）。 而且不是它没接住这条信息——它确实提了 `Vemurafenib 5.0 µM`（BRAF 抑制剂），推理方向完全正确，但那条只排 103/735。真正的第 1 名 Encorafenib 是**另一个** BRAF 抑制剂、而且在**更低的** 0.5 µM。

原因想明白了：**目标函数问的是「转录组整体位移多大」，而不是「哪个药对这个细胞系更有选择性」**。位移最大的一类是泛细胞毒药物（蛋白酶体/翻译/拓扑异构酶抑制剂 + 最高剂量），它们**与谱系无关**。谱系特异性决定的是选择性与疗效窗口，不是位移幅度。所以不知道细胞系的那一臂自发地押了泛细胞毒——那恰好是对的策略。

`--system` 还是保留：说出被扰动的是什么，本来就该是 context 的一部分，它也确实产生了正确的谱系推理；未给时明写「未告知，不要假设某个谱系」而不是默默省略。**但不能声称任何一条提升了成绩——每臂 n=1，这三个数分不开。**

三臂唯一稳定的共同点反而是**剂量反馈在起作用**：B 臂两次靠它救回来——`Ixazomib 5.0` 被拒告知「只有 0.05/0.5」→ 改提 `0.5` 命中 rank 13；`Homoharringtonine 1.0` 被拒告知剂量表 → 改提 `5.0` 命中 **rank 2**。C 臂第 0 轮 `Bortezomib 0.1` 同理。**这条 T1 上根本不存在的信息通道，是 T2 表现好的一部分原因。**

真要让细胞系起作用，得换目标函数：问「哪个药在这个细胞系上比在其他细胞系上更有效」。那需要跨细胞系的对照（release 里有 C32/HOP62/HepG2-C3A/Hs 766T/PANC-1 五个），排到下一步。

> [!warning] 后来的修正（见 §2.7）
> 「告诉它反而略差」这句依赖于拿**最好一轮的排名**当统计量。改用**秩和**（六轮排名之和对照随机抽样）结论就翻过来：C 臂平均排名 32.0，A 臂 52.8。**两个统计量指向相反，这本身就是「每臂 n=1 分不开」的实证**——上面那句 hedge 是对的，但小标题不该按任一统计量写成方向性判断。
>
> 更要紧的是**这条不能推广**：T3 上同样的 A/B 差别巨大而且方向相反（不说细胞类型＝低于随机，说了＝优于随机）。为什么，见 §2.7。

### 2.4c T2 的 `--vc real` 通了，但通的方式跟计划的完全不同

按计划，plate3 下完 → 切片 → 用真 checkpoint 推理。**四件事一件都没按计划走。**

**一、plate3 下完了，但是坏的。** 16 个分段合计比源文件多 350 MB：断点续传从段首而不是当前末尾接，**每段把自己开头的 ~21.9 MB 又抄了一遍**。长度看着像下完了，直接拼就是一个能打开、内容全错位的 h5ad。二分定位每段第一个错字节后确认了「重复头」的结构，丢头重拼，p006 另有一处 4 MB 坏区从源重取。**验证不靠推理**：GCS 在 `x-goog-hash` 里发布了对象 md5，拼装时同步算，`267aedec…6b` 逐字符相符。重下只花了 8 MiB。

**二、`--inspect` 证实了两条、否掉了一条。** control 字面值确实是完整的 `[('DMSO_TF', 0.0, 'uM')]`（不是 config 里的裸名），细胞系列取 `cell_name`（与 checkpoint 的 `cell_type_key` 一致）。但**第三条塌了**：plate 的 `obsm` 是空的，`X` 是 62,710 宽。plate 里根本没有 checkpoint 要吃的 2,000 维 HVG 矩阵。

**三、那 2,000 个基因是哪些，Arc 没公开。** 查了五处都没有：`var_dims.pkl` 的 `gene_names` 是全部 62,710；eval CSV 的 `feature` 只是下标 0–1999；released `adata_real.h5ad` 的 `var` 也是 `'0'..'1999'`；atlas 桶的 `metadata/` 只有 obs；训练 config 指向 Arc 内网的 `/data/tahoe_se/`。而 `state tx preprocess_train` 是 `normalize_total → log1p → highly_variable_genes(n_top_genes)`，**从你给它的 adata 里选**——拿我们的切片跑会选出另一组 2,000，模型照样输出、照样打分，错得没有声音。所以 `prepare_tahoe_subset.py` 现在是**明确拒绝**而不是绕过。

试过反解（用 eval CSV 的 `reference_mean` 对着 plate 的 DMSO 均值匹配，五个细胞系做指纹，再用「HVG 保持基因顺序」的单调约束做对齐）。**放弃了，因为前提过不了自己的算术**：他们的 top 值在我们这边找不到对应量级的基因，对齐出来的隐含常数在特征间差了 e^2.2。记在这里是因为这是条死路，别人不必再走一遍。

**四、真正的出路是 release 里一直就有的两个文件。** `eval_best.ckpt/` 下除了 CSV 还有 `adata_real.h5ad` 与 `adata_pred.h5ad`，各 **69 GB**——我们之前只看了 CSV。它们已经在 2,000-HVG 空间里，正是 T1 那条路（`prepare_bio_data.py` 读的就是 Replogle release 的同名文件）。69 GB 下不动，但 **HDF5 是可随机寻址的**：`h5py` + `fsspec` 走 HTTP range，先读 obs 选行，再只读那些行。1,500 个细胞的子集**只花了 24 MB**。

`scripts/prepare_state_eval.py` 做这件事。写之前的检查里，**有一条抓到的是我自己的 bug**：行号排了序、标签没跟着排，写出去的文件每个细胞都会顶着别人的条件。这正是这类脚本存在的理由。

于是 T2 的 `--vc real` 跑通（1,500 细胞 / 24 条件 + control，每轮一次独立 `state tx infer`，exit 0，约 10 秒，冷启 15.8 秒）。同一批细胞上与 Arc 自己发布的预测对照：

| 条件 | 我们自跑推理 | Arc 发布的预测 |
| --- | --- | --- |
| Daidzin 0.5 µM | +0.644 / 0.400 | +0.659 / 0.440 |
| Cysteamine 5.0 µM | +0.573 / 0.520 | +0.596 / 0.480 |
| Raltitrexed 5.0 µM | +0.640 / 0.420 | +0.632 / 0.500 |

（pearson_delta / deg_overlap）。差距与 T1 同源：STATE 采样细胞是随机的。

**代价要说清楚**：这些是 Arc 评测用过的细胞，不是没见过的细胞。「在未见细胞上跑」这句话仍然欠着，欠的正是那 2,000 个基因的身份；plate3 已经完好地躺在本地，等的就是它。

### 2.7 第三个任务（cytokine）：它先证伪了我自己的测量

T3 是为了分辨一件事才加的：**T1 open 与运气无异、T2 明显优于运气**，这是任务性质，还是那两个数据集的偶然。`ST-HVG-Parse` 是**细胞因子作用于原代免疫细胞**，按**细胞类型**（不是细胞系）留出，split_0 留出 `B_Intermediate_Memory`，62 个可打分条件。

答案是：**两个都不是，而且我第一版的答案是错的——错在 control 只取了 60 个细胞。**

#### 先撤回一个结论：那张「动态范围差 5 倍」的表是量错的

第一版我算了每个数据集 `effect_real` 的分布，得到 T2 = 6.92、T1 = 2.18、T3 = 1.39，并据此写下「T1/T3 本来就没多少可赢的」。**这条作废。**

`effect_real = ‖真实均值 − control 均值‖`。control 均值本身有噪声，而**到一个带噪声的点的距离是被系统性抬高的**（E‖a−b̂‖² = ‖a−b‖² + var(b̂)）。control 越薄，抬得越多，**低端被抬得最厉害，于是整个分布被压扁**。实测（T3，同一条件、同一预测，只改 control 细胞数）：

| control 细胞数 | IL-13 的 effect_real | pearson 的 sd |
| --- | --- | --- |
| 10 | 4.07 | 0.020 |
| 20 | 3.23 | 0.026 |
| 30 | 2.91 | 0.028 |
| 60 | 2.53 | — |

在 T1 上用**全部 10,691 个 control 细胞**对照 60 个，直接看到压扁：

| control | n | 最小 | 中位 | 最大 | 最大/中位 |
| --- | --- | --- | --- | --- | --- |
| 全量 10,691 细胞 | 968 | 0.99 | 2.56 | 9.34 | **3.65** |
| 60 细胞 | 968 | 2.18 | 3.25 | 9.58 | 2.95 |

改用各 release 自己发布的 `reference_mean` 重算，得到 T1 = 3.65、T3 = 4.95、T2 = 6.92——看着「三个任务同量级」。**但这一版同样不能用**，而且第二个毛病比第一个隐蔽：

**h5ad 和 CSV 不在同一个空间里。** 同一份 Parse 数据，h5ad 的 control 均值中位是 0.00560、最大 2.37；CSV 的 `reference_mean` 中位 0.00587、最大 **9.60**。中位对得上、最大差 5 倍，这是**非线性变换**的指纹——h5ad 是 `log1p` 压过的（loop 打分就在这个空间），CSV 是线性的（它自己的 `fold_change = target/reference` 也只有在线性空间才成立）。`最大/中位` 是比值，能免疫「乘一个常数」，**免疫不了取对数**。

所以两版表都是混着量的：v1 混了 control 厚度，v2 混了空间。

> **结论：跨任务的「动态范围」比较，我现在给不出可信的数，两个版本一起撤回。** 要做对得统一两件事——同一个空间、同一种 control——那意味着把三个 release 各自的完整 eval 都按同一条路重算，还没做。

**排名是活着的那部分。** 我们 60-cell control 的排名对 Arc 全量 control 的排名，Spearman 只有 **0.628**（前十重合 8/10）；T3 上 IL-4 在我们表里第 3，在 Arc 表里是**第 1**。把 control 加到 256 之后，同样 24 个条件上 Spearman 升到 **0.957**——**跨空间也对得上**，这正说明排名对空间差异不敏感、对 control 厚度敏感。所以下面所有 p 值都用排名统计，而且一律对着 Arc 的分布算。

#### 修法：control 不是「条件之一」

`prepare_state_eval.py` 新增 `--control-cells`，默认 **256**（checkpoint 自己的 `cell_set_len`），与 `--cells`（默认 60）分开。理由写在 `pick()` 的 docstring 里：**每一个指标都是对着 control 量的，STATE 还要拿它当 basal 起点**，把它当成第 25 个条件平均对待是没道理的。

验收（同样 24 个条件，只改 control 厚度）：

| control | 对 Arc 排名的 Spearman | 该子集的 effect_real 中位 |
| --- | --- | --- |
| 60 细胞 | 0.782 | 2.23 |
| 256 细胞 | **0.957** | 1.19 |

`--vc real` 与 Arc 发布预测的 Δpearson 也从 0.115 / 0.020 / 0.154 收到 0.105 / 0.051 / **0.028**——不过那是两组不同的条件（候选集变了、种子选的不一样），**只能当趋势看，不是受控对照**。

#### 统计量也得换

原来 T2 用的是「最差一轮的分位」推 p 值，那只在**每一轮都高**时才锐利。T3 的形状是「四轮很好、两轮中游」，用最小值打分会把它判死。改成**秩和**（picks 的排名之和，对照 62 选 6 的随机抽样，20 万次 Monte Carlo）：

排名一律**对着 Arc 的全量 control 分布**算，不用我们子集里那份薄的：

| run | 命中 | 秩和 | 随机期望 | p |
| --- | --- | --- | --- | --- |
| T2 不说细胞系 | 6 / 735 | 317 | 2208 | ≈5e-6（MC 分辨率下限） |
| T2 说了细胞系 | 5 / 735 | 160 | 1840 | ≈5e-6 |
| **T3 不说细胞类型** | 6 / 62 | **232** | 189 | **0.85 —— 低于随机** |
| **T3 说了细胞类型** | 6 / 62 | **83** | 189 | **0.0049** |

#### T3 的 A/B 与 T2 方向相反，而且理由是对的

不说细胞类型时，它提的是 TNF-alpha、IFN-beta、IL-1beta、TGF-beta1、IL-17A、TRAIL——**通用炎症因子**，排名 11 / 39 / 43 / 35 / 45 / 59，比随机还差。

说了「intermediate memory B cell」之后，它提 **IL-4（rank 1/62）、IL-10（2）、IL-13（7）**——**整个集合里效应最大的两个，它都提了**。

> **探索性观察：细胞系/细胞类型这条信息有没有用，可能取决于目标函数的赢家是否依赖谱系。** T2 的高排名候选多为泛细胞毒药物（蛋白酶体/翻译抑制剂 + 最高剂量），T3 的高排名候选则是谱系相关细胞因子；单次 run 出现了「低于随机」与「p=0.005」的差别。该解释需要按 `design.md` §0.5 重复后才能成为结论。

那 T1 为什么还是不行？动态范围这个解释已经被自己否掉（3.65 与 4.95 同量级），剩下的差别是**可答性**：CRISPRi 敲低 968 个必需基因里哪个位移最大，不是靠教科书生物学能推的；而「B 细胞对哪个细胞因子反应最大」是。**T3 提供的正是这个对照**——同样小的候选集、同样的动态范围，给对了 context 就能拿第 1 名。

#### `--vc real` 通了，但复现没有 T1/T2 那么紧

三轮 exit 0、约 10 秒一轮（A800）。同一批细胞上跟 Arc 发布的预测比：

| 条件 | 我们自跑 | Arc 发布 | Δpearson |
| --- | --- | --- | --- |
| IFN-lambda2 | +0.496 / 0.380 | +0.611 / 0.440 | −0.115 |
| IL-8 | +0.471 / 0.400 | +0.491 / 0.220 | −0.020 |
| IL-13 | +0.464 / 0.220 | +0.618 / 0.320 | −0.154 |

T1/T2 的差是 0.002–0.023，这里有两条超过 0.1。**追查了，是同一个 control 问题，不是接线错误**：

- 我们的推理是**确定性的**：同一个输入文件跑两次，三条指标到小数点后三位完全一致。所以差异只能来自输入。
- 唯一由我们自由选的输入就是 control。把 60 个 PBS 换成其中 30 个（前 30 / 后 30 / 隔一取一），同样三个条件的 pearson 变成 0.581 / 0.581 / 0.618（原 0.496），IL-13 从 0.464 到 0.620——**摆动 0.156，正好是与 Arc 那条差距的量级**。
- 而且 `effect_real` 跟着一起动（IL-13 2.53 → 3.06），它根本不经过模型：动的是 control 均值本身。

所以差距**已定位到 control 太薄**，`--control-cells 256` 就是针对它的修法。但仍然只能说「跑通了」不能说「复现了」——**修完之后的复现度还没重测**。

#### 两个必须记下的口径问题

- **`SAMPLE_SIZE = 12` 在 62 个候选里占 19%，在 735 里只占 1.6%。** open 模式给的样例在 T3 上是大得多的提示，跨任务比较时这条不可忽略。
- **每臂仍然 n=1。** T3 的 A/B 差得比 T2 大得多（0.93 对 0.011），但要当成结论，得重复。

### 2.5 两个任务串行，不并行

两个 checkpoint 不共卡（`design.md` §5.5 已有 GPU 预算警告）。`--task` 一次只跑一个，run 目录也分开。想比较两个任务时比的是**闭环行为**（proposal 合法率、被拒后是否换、几轮收敛），不是两组生物学指标——后者口径不同，不可比。

### 2.6 两种提法：`listed` 与 `open`

到 S3 为止，两个任务都是**选择题**：候选集整份印在 context 里，还附一句「照抄，否则拒绝」。T1 是 24 选 1，T2 是 735 选 1，agent 在读菜单点菜。这不是设计偏好，是被 ground truth 的可得性逼出来的——VC 只认 checkpoint 自己的 pert map，打分又要求有真实细胞，两个集合一交就只剩这么多。

`--mode open` 打开它，改的是两处，不是一处：

| | `listed`（默认） | `open` |
| --- | --- | --- |
| 候选表 | 整份印在 context 里 | **不印**，只给一句空间描述和「其中 N 个可打分」 |
| 目标 | 找**预测得最准**的扰动（`pearson_delta` / `deg_overlap`） | 找**真实响应最强**的扰动（`effect_real`） |
| T1 空间 | 24 | 968（全量 Replogle K562 ∩ checkpoint map） |
| 任务性质 | VC 保真度基准 | 发现任务 |
| 拒绝理由 | 会列出可用的药/剂量 | **不列**——列了就等于把菜单还回去 |

**为什么必须两处一起改。** 只把候选表藏起来、目标不动，任务就变成「猜 STATE 在哪个基因上预测得准」——那不是能靠生物学先验回答的问题，只能瞎猜。换成 `effect_real` 之后，任务变成「哪些基因敲低会让 K562 剧烈变化」，这是 agent 真能推理的（核糖体、剪接体、蛋白酶体……），而且**仍然是硬可验证的**：`effect_real` 由真实细胞算出，不是模型评模型，没有 LLM 当裁判。

**代价要说清楚。** `listed` 模式里 VC 是被考核的对象；`open` 模式里 VC 的预测（`effect_pred`）和真实答案（`effect_real`）在同一轮里一起返回，所以 VC 并没有替谁省下实验——它是被**旁证**的。真正「用 VC 筛选、只把少数送去验证」的两段式，要等候选批量提议（一轮多个）才成立，那是 v2。现在 context 里对这一点是照实说的：`effect_pred` 被描述成「如果细胞没被测量，你只能依赖的东西」。

`effect_real` 用 L2，和全量 Replogle 那次效应量普查同一口径（968 个可打分扰动，l2 从 BUB1 的 0.985 到 SUPT6H 的 9.342），所以单轮结果可以直接放回那条分布里看分位，而不是只能和同一次 run 的其他轮比。

第三个旋钮——**剂量**——还没动：`{drug, conc, unit}` 里剂量是有结构的连续轴，剂量-响应关系可以推理而不必枚举。T2 数据到位后再接。

#### 第一次 open 跑出来是 0/6，而且这是个真发现

第一版 `open` 只说了「968 个可打分」，不给任何样本。sonnet 六轮提了 `TP53 / MYC / GATA1 / POLR2A / KIF11 / RPL5`，**六轮全被拒**。查了一下原因，问题不在 agent：

| 提议 | 在 checkpoint map（2024） | 在本数据集（968） |
| --- | --- | --- |
| TP53、POLR2A | ❌ 压根没有 | ❌ |
| MYC、GATA1、KIF11、RPL5 | ✅ | ❌ |
| RPS12、KRR1、SUPT6H、PSMB2 | ✅ | ✅ |

可打分集合是 Replogle **essential 基因库的一个随机半数**（2024 → 968），成员长这样：`ACTR8, C9orf78, EXOSC7, GNL3L, NAA25, NPM3, PFDN6, SNRNP27, VPS51`——全是冷门复合物亚基。agent 按「著名基因」检索，**著名 ≠ 必需基因库里的随机半数**，所以命中率接近零。

**这不是提示词没写好，是任务不可答。**「猜某个 held-out 切片包含哪些基因」不是生物学问题，是数据集记账问题；一轮花在这上面，测的不是推理。

第一版修法是在 context 里**随机抽 12 个成员给它看**（`SAMPLE_SIZE = 12`，seeded 所以可复现，且抽样与效应量无关、不泄漏答案）。12/968 = 1.2%，离菜单还很远。

**第二次跑：3/6，但方式不对。** 命中的三个是 `MOB4 / NIFK / URB1`——**全部来自那 12 个样本**；三个真正自己想的（`POLR2A / SF3B1 / BOP1`）全被拒。样本没有教会它推总体，只是变成了一个更小的菜单。而 `SF3B1`（剪接体核心）、`BOP1`（核糖体生成）作为「必需基因」的猜测其实完全正确，只是恰好落在被 held out 的那一半。

**所以真正的修法是改计费口径，不是给更多样本。** open 模式下「提了个不在切片里的基因」不再消耗一轮：告诉它、然后再问一次。理由写在代码里——**哪一半被 held out 是掷硬币，不是它能避免的错误，为此扣一轮等于在考数据集记账**。重复提议和格式错的回复仍然照扣，因为那两样确实是它自己的问题。free retry 有上限（最多 `rounds` 次），所以永远猜不中的 proposer 会停，不会一直钓。

context 同时改成照实说：「可打分的只有 968 个，大约是这个 checkpoint 训练集的一半，另一半在本数据集里没有细胞；哪一半是划分的偶然，**猜到另一半不扣你的轮次**」。

**第三次跑：行为对了。** 八次提议 `POLR2A / RPL11 / EFTUD2 / SF3B1 / BOP1 / NCAPD2 / SMC2 / SMC4`——**没有一个来自那 12 个样本**，而且能看出它在按假说走（RNA Pol II → 核糖体 → 剪接体 → 核糖体生成 → 凝缩蛋白复合物，命中 NCAPD2 后立刻试同复合物的 SMC2、SMC4）。命中 2/8。

把六次被拒的拆开看，才知道墙有多厚：

| 被拒原因 | 数量 | 例子 |
| --- | --- | --- |
| **根本不在 checkpoint 的库里** | 4 | POLR2A、SF3B1、BOP1、SMC4 |
| 在库里，但本切片没有细胞 | 2 | RPL11、EFTUD2 |

也就是说 Replogle 这个 essential 库本身就不含 POLR2A / SF3B1 这类教科书级必需基因——**库的构成也是筛选设计的产物，同样不可从生物学推出**。两类都不该扣轮次，现在的实现两类都免费（判据是「不在 `task.candidates` 里」，天然覆盖两者）。

命中率 25% 意味着一轮平均要试四次，所以 free retry 的上限从 `rounds` 放宽到 `MISS_BUDGET * rounds`（`MISS_BUDGET = 4`）——第三次跑就是撞上旧上限才在 2 轮时停的，不是 agent 放弃了。

#### 第四次跑：机制成立了，然后立刻证伪了 agent 自己的假说

15 次提议、**6 轮全部跑满**、命中率 40%。这次它明确说出了自己是怎么推的（原文节选）：

> Sampled scorable genes cluster around nucleolar/ribosome-biogenesis and core essential complexes (NIFK, URB1, WDR36, NCAPG2)... CRISPRi Perturb-seq screens consistently show **ribosome-biogenesis knockdowns among the largest global expression shifts**

然后它就照这条假说系统地搜：`PES1 → BOP1 → WDR12`（PeBoW 复合物的三个成员，一个不落）、`RRS1 / NOP56 / PWP2 / MDN1 / NPM1 / GNL3 / DKC1`，外加上游的 `POLR1A`（pre-rRNA 转录）。**这是一次专家级的、有假说驱动的通路搜索**，不是采样也不是抄。

**但它的分数比 random 还差一点。**

| | 命中 | 最好的一轮 | 分位 | 均值分位 |
| --- | --- | --- | --- | --- |
| random（开卷） | 6/6 | CNOT3 `7.21` | 91.4 | — |
| sonnet 第四次 | 6/15 | RRS1 `6.03` | 79.3 | 70.8 |

原因不是搜得不好，而是**假说本身在这个数据集上是错的**。把所有可打分的核糖体生成基因拉出来，全部挤在 `4.62 – 6.21`；而分布顶端是另一批东西：

```text
SUPT6H 11.00  CHMP3 10.43  PAF1 9.86  CNOT1 9.78  MED30 9.66
SNRPD1  9.57  PHB2   9.54  SUPT5H 9.49  HSPA9 9.41  EIF2S3 9.24
```

转录延伸（SUPT6H / PAF1 / SUPT5H）、Mediator（MED30）、CCR4-NOT（CNOT1）、剪接体（SNRPD1）——**核糖体生成一个都没进前十**。它六轮全部落在中位数以上（55–79 分位）却永远够不到尾部，因为它把整个预算押在了一条通路上；random 靠铺开反而抽到了更好的一个。

**这才是这个 loop 应该产出的东西。** 一条听起来完全合理的专家先验（"敲核糖体生成 → 全局变化最大"），被真实数据在 15 次提议里证伪了，而且证据是可复算的。`listed` 模式永远得不到这个结果——那里 agent 只是在菜单上挑。

代价也要记下来：**押单一通路会封住上限**。要同时拿到"有假说"和"够到尾部"，需要在 context 里给出探索/利用的压力（比如显式告知剩余轮次、或对重复通路降权），那是下一步。

**还有一条必须写明的口径问题：`random_proposer` 在 open 模式下是开卷的。** 它从 `task.candidates` 里取样，永远不可能提出一个不可打分的东西。所以「random vs claude」在**命中率**这一项上不可比——random 恒为 100%，那是 oracle，不是基线。可比的只有第二段：在都能命中的前提下，谁挑到的 `effect_real` 更高。

**而在第二段上，六轮什么也证明不了。** 把每轮的 `effect_real` 放回 968 个真实效应量的分布里（同一 24 细胞子集重算，中位数 5.05、90 分位 6.96、最大 11.0）：

| run | proposer | 命中 | 最好的一轮 | 分位 | 同次数纯随机的期望分位 |
| --- | --- | --- | --- | --- | --- |
| `d508` | random（开卷） | 6/6 | CNOT3 `7.21` | 91.4 | 85.7 |
| `591c` | sonnet（样本可抄） | 3/6 | NIFK `6.21` | 81.8 | 75.0 |
| `ec75` | sonnet（自己提，旧上限） | 2/8 | SMC2 `5.87` | 76.4 | 66.7 |
| `fa5d` | sonnet（自己提，跑满） | 6/15 | RRS1 `6.03` | 79.3 | 85.7 |

均匀随机抽 n 次，最大值的期望分位是 n/(n+1)。四次 run 全都落在各自期望附近，最后一次还略低——**没有任何一方显示出优于运气的迹象**。要谈头对头，需要的是更多轮次和重复 run，而不是把这四行读成排名。这一条比结果本身重要：现在这个规模的实验，只够验证机制跑通，不够支持任何比较性结论。

## 3. 复用哪些 v3 接入点

缩到三个，都在 `origin/main@8c14db7c` 上实际核对过：

| 需求 | 复用对象 | 位置 | 备注 |
| --- | --- | --- | --- |
| 调模型 | `GenerationBackend.generate(GenerationRequest) -> GenerationResponse` | `alphaapollo/common/generation/protocol.py:25` | 单方法 Protocol；`OpenAICompatibleBackend` 已导出 |
| 存预测 | `ArtifactStore.put_file` | `alphaapollo/common/execution/artifact_store.py:103` | content-addressed，不读进内存 |
| 运行目录 | `RunDirLayout` | `alphaapollo/reasoning/rundir.py:26` | `traj.jsonl / artifacts / summary.json`，与 `design.md` §10 对齐 |

**本版不用：** `AlphaApolloAgentRuntime`、`DefaultEnvironment`、`ToolBridge`、`ToolSpec`、`reasoning/workflows/` 整条 build 链。没有工具就不需要 Environment 循环。

`TrajectoryStore`（`common/trajectory/store.py:40`）建议接上，成本约 5 行；但闭环逻辑不依赖它——`loop.py` 收一个可选 recorder 回调，测试里传 `None`。

## 4. 最小文件集：5 个源文件 + 3 个测试

S0 与 S1 已落地，行数为实际值：

```text
alphaapollo/workflows/bio/
├── __init__.py     公开入口                                        20 行
├── task.py         Task + PRESETS + to_pert_value()                67 行
├── vc.py           fake_predict() / state_predict() 两个函数        86 行
├── score.py        Pearson Δ + DEG overlap，一个函数                23 行
└── loop.py         run_round() 单轮 + run_loop() 批量              114 行
scripts/
├── run_bio_loop.py           批量 CLI：--task / --vc / --rounds     84 行
├── probe_bio_agent.py        分步 CLI：start / context / submit     92 行
└── prepare_tahoe_subset.py   T2 切片（S2 阶段，未写）
tests/workflows/bio/
├── conftest.py     生成微型 h5ad 夹具
├── test_task.py    to_pert_value() 字符串级断言 + 候选表往返
├── test_loop.py    闭环、非法提议回灌、去重、终止、run_round 复用
├── test_score.py   完美/反相关/零方差/top_k 越界
└── test_vc.py      确定性、产物落盘、state CLI 的 argv 组装
```

**全模块 2 个 dataclass（`Task`、`Prediction`），0 个 Protocol，0 个 class 继承。** 其余都是函数。源码合计 394 行，测试 33 项。

`run_round(task, proposal, history, predict)` 是单轮的全部逻辑，`run_loop` 只是套一个 for。分步 CLI 复用同一个 `run_round`，历史从 JSON 读回——所以「已试过」是从 history 里 `status == "scored"` 的记录推出来的，没有第二份状态。

### 4.1 代码风格：奥卡姆剃刀

三人共写，这几条是硬约定：

- **两个实现用两个函数，不用 Protocol + 两个类。** `--vc fake|real` 在 CLI 里选一个函数传进 `loop.py`，这就是全部的多态需求。
- **dataclass 只装数据。** 不放 callable、不放行为、不写 `__post_init__` 类型校验。v3 的 `common/` 里那套 `__post_init__` 逐字段 `isinstance` 检查是公共合同的需要，bio 是应用层，不抄。
- **只写会真的发生的检查。** 本版只有一条真检查：提议的扰动必须在 `task.candidates` 里。传 map 外的 gene 或 drug，STATE 会崩或静默返回 control，而这正是 LLM 最容易犯的错。其余的类型断言、None 兜底、`try/except` 包一切一律不写——让它崩，栈更好读。
- **不为「以后可能」留接口。** 第三个任务出现时再抽象；`design.md` 的终态由 v2 接回，不靠 v1 预埋。
- **pipeline 从上往下读得通。** `loop.py` 的主函数应当是一串顺序调用：`propose → validate → predict → score → record`，不藏在多层调度里。

### 4.2 `vc.py`：两个函数，不是两个类

```python
def fake_predict(task: Task, pert: str, out_dir: Path) -> Prediction: ...
def state_predict(task: Task, pert: str, out_dir: Path) -> Prediction: ...
```

- `fake_predict`：确定性，写一个结构合法但极小的 h5ad，返回可复现的伪分数。闭环、CLI、测试先全跑在它上面，两个任务都能用。
- `released_predict`：读 Arc 随 checkpoint 发布的 `adata_pred.h5ad`，按扰动取均值。**这是真 STATE 输出，但它是查表不是推理，不满足 `design.md` 的模型运行 Gate**——该 Gate 明说「仅仅完成权重下载或 import 不算通过」。它的价值是让闭环在没有 GPU、没装 `arc-state` 的情况下就跑在真模型行为上。测试里有一条防止它退化成直接返回真实数据（那样会永远满分）。
- `state_predict`：subprocess 调官方 `state tx infer`，`--model_dir` 与 `--pert_col` 从 `Task` 取；记录 argv、exit code、stdout/stderr、checkpoint hash、wall time。

`--vc fake|released|real` 在 CLI 里挑一个传给 `run_loop`。三个都是普通函数，没有 Protocol。

`Prediction` 是第二个也是最后一个 dataclass：预测文件路径 + 分数 + 一个 `meta: dict` 装 argv/hash/耗时。不为 meta 里的每个字段建字段。

### 4.3 领域对象：三个缩到两个

`design.md` §3 的八个领域对象，本版闭环只需要 `Task`（吸收了 `DatasetRef` 的字段）与 `Prediction`。`Perturbation` 就是一个 `str`——见 §2.1。`ReferenceSequence` / `ModelCall` / `Evaluation` / `Evidence` / `Claim` 本版不建，v2 接回时再按 `design.md` 补。

### 4.4 `score.py`：先本地打分，`cell-eval` 排到 v2

`design.md` 要求用 Arc 官方 `cell-eval` 作固定外部评测器且 Apollo 不得修改——那条约束在**对外报数**时必须成立。但本版分数只用于**把结果喂回 LLM 驱动下一轮**，不对外声称是 benchmark 结果，所以先写 ~50 行本地 Pearson Δ + top-DEG overlap。

**代价说清楚：** 本版分数不能写进任何对外材料，也不能标成 `cell-eval` 指标。v2 换 `cell-eval` 时函数签名不变，只换实现。

## 5. 所有 LLM 角色都是 sonnet subagent（硬约束）

> [!important] 2026-08-14 决定：`design.md` §5.5 整节作废
> **planner 与 reviewer 都由 Claude sonnet subagent 承担。** `Qwen3.6-27B` 与 `Gemma 4 31B IT` 不进这个项目——不是「开发期不用、现场再用」，是彻底不用。

原先的方案要自托管两套 BF16 权重：Qwen 约 `55.6 GB`、Gemma 约 `62.5 GB`，合计 `118.1 GB`，两个 vLLM endpoint。`design.md` §5.5 自己就警告过「不要承诺一张 80 GB GPU 同时常驻两个模型」，还要求 8/17 前实测串行换载的 wall time 是否仍满足 8 分钟硬 Gate。换成 subagent 之后，这些全部消失：

| 原方案的负担 | 换掉之后 |
| --- | --- |
| 118.1 GB 权重下载 + 至少 180 GB 工作磁盘 | 0 |
| 两个 vLLM endpoint、双卡或串行换载 | 0，GPU 只留给 STATE |
| 每改一次 prompt 或 schema 都要等服务重载 | 秒级迭代 |
| 现场 endpoint 不可用 → degraded mode | 不存在这个失败模式 |
| `models.yaml` 的 planner/reviewer 段、两个 revision、双 endpoint E2E、两个 smoke test | 全部作废 |

**落实方式：**

- 三个 LLM 角色都是可注入的函数，签名互相同构，`loop.py` 一个都不认识后端是谁：

  ```python
  propose(context: str) -> dict    # planner：提议下一个扰动
  review(context: str) -> dict     # reviewer：只读，返回结构化 verdict
  predict(task, pert, out_dir)     # Virtual Cell
  ```

- **subagent 通过 `scripts/probe_bio_agent.py` 驱动闭环**，三个子命令 `start / context / submit`：`context` 打印该给 LLM 看的东西，`submit` 吃一个 JSON proposal 跑一轮并回记录。状态全在一个 JSON 文件里，agent 自己什么都不用记，用它自己的 Bash 就能当 planner。
- **没有任何 pytest 依赖任何 LLM endpoint。** 干净机器上不起任何服务，`pytest tests/workflows/bio/` 必须全绿。
- reviewer 的三条硬约束（只读、不能调生物工具、不能改 metrics 或 held-out 数据）沿用 `design.md`，但**靠不给它工具来保证**——结构性的，比 prompt 约束可靠。
- LLM 行为验证跑在 `--vc fake` 上，两个任务各跑一遍，验四件事：proposal JSON 合法率、是否重复提议、被拒后是换一个还是硬顶、`stop` 时机。**T2 额外验一条**：是否会自造一个不在候选表里的浓度——分子任务特有的失败模式。

> [!warning] 要向团队说清楚的一点
> 这条改动把 `design.md` 「四个模型」的叙事变成了「两个生物模型 + 一个通用 agent」。演示口径要跟着改：现场展示的是 **Apollo 能否正确编排 STATE（以及 v2 的 Evo 2）**，而不是「我们自托管了 Qwen 和 Gemma」。`design.md` §5.5、§9 的 8/15 与 8/17 两条 Gate、§11 里关于 provider/revision/endpoint 的验收项都需要重写。

### 5.1 S1 探针实际挖出了什么

三轮探针：两个任务各 8 轮常规、molecular 6 轮对抗、gene 8 轮盲测（外层 prompt 不告诉它任务和优化方向）。

**两个真 bug：**

1. **`conc: 1` 静默失败，`conc: 5e-2` 静默通过。** `to_pert_value` 直接 f-string 原始 JSON 值：`1` 是 int，渲染成 `[('Erlotinib',1,'uM')]`，与候选里的 `1.0` 字面不等而被拒；`5e-2` 被 json 解析成 float `0.05`，`str()` 恰好匹配而通过。同一类「数字写法不同」，两种相反结局，接口没有任何提示。修法是 `float(proposal["conc"])`。
2. **三种失败塌成一句话。** 药不存在、剂量不在表、单位写错，全返回 `"not a candidate perturbation for this checkpoint"`。探针明确说：它会把这句读成「Paclitaxel 这个药不可用」而**放弃整个药**，尽管该药还有两个剂量没试过。loop 手里有完整候选表，能诊断而不只是拒绝，于是改成 `"Paclitaxel is listed at 0.1 uM, 1.0 uM, 10.0 uM -- copy one of those exactly"` / `"no drug named 'Aspirin' here; available: ..."`。

**四处 prompt 缺陷：**

| 缺陷 | 谁发现 | 修法 |
| --- | --- | --- |
| 从没说哪个方向好——两个 agent 都承认只是因为外层 prompt 告诉了它们 | gene + molecular | 两个指标各一行定义，含范围与 `higher is better` |
| 两个指标打架时听谁的（盲测 8 轮里出现 3 次） | 盲测 | 加一句 `pearson_delta decides`，并说明它有符号 |
| 分子候选显示成 `[('X',0.1,'uM')], [('Y',...)]`，「读起来像 repr 出了 bug」，且没说元组三个位置对应哪三个字段 | molecular | 渲染成 `drug=X  conc=0.1  unit=uM`，历史行走同一个 `show()` |
| 从没说重复会被拒、必须照抄候选、`stop` 是什么效果 | 三个都提 | 各加一行规则 |

**一处夹具问题：** `deg_overlap` 恒为 1.000——夹具 40 个基因 < `top_k=50`，取的是全集。加到 120 个基因后有了区分度（0.38–0.50）。`TOP_K` 提成 `score.py` 的常量，context 说明文字直接引用，不会漂移。

盲测复验通过：agent 只看 context 就说清了任务与优化方向，且是「在提交任何东西之前就确信了」。

**方法论上的一个教训：** 第一轮探针跑到一半时改了 `loop.py`，agent 撞到过一次 `NameError` 并指出两个阶段跑的不是同一份代码。后续要么等探针结束再改，要么在副本上跑。

### 5.2 真数据探针（S2a 之后）

在 24 个真实 K562 扰动 + Arc 发布的真实 STATE 预测上跑了 10 轮。

**改后的 context 站住了：** agent 明确说目标、指标和方向都来自 context 本身，唯一要自己提供的是"这一轮试哪个生物学假说"——那本来就是任务，不是 prompt 缺口。

**agent 确实在用领域知识，不是瞎选。** 它先试核糖体蛋白（RPL24/RPL23/RPS12），再试核糖体生成因子（NLE1/KRR1），然后专门挑 EIF2B5 与 QARS 检验「ISR 通路」假说能否推广到非核糖体基因，最后用线粒体（HSPA9/PMPCB）和转录（GTF2H1）做跨通路对照。结果印证了假说：翻译/ISR 簇 0.79–0.90，转录 0.762、线粒体加工 0.814。这正是 `design.md` §12 说的「Agent 能理解生物领域对象」，而且是可复现地展示出来的。

**一条我写错、被数据推翻的 prompt 指导。** 盲测提出「两个指标打架时听谁的」，我加了 `pearson_delta decides`。做错配对照（用 A 的预测去比 B 的真实数据）时发现这句是错的：

| 预测 | 对照 | pearson_delta | deg_overlap |
| --- | --- | --- | --- |
| HSPA9 | HSPA9（配对） | **+0.899** | 0.740 |
| HSPA9 | RPS12 | +0.420 | 0.280 |
| KRR1 | KRR1（配对） | **+0.791** | **0.860** |
| KRR1 | RPS12 | +0.790 | 0.680 |

`HSPA9` 判别干净，但 `KRR1` 配对 0.791、错配到 `RPS12` 是 0.790——`pearson_delta` 完全区分不开，反而是 `deg_overlap` 能分（0.860 vs 0.680）。RPS12 与 KRR1 同属核糖体相关，扰动特征本就相似，这是真生物学。**教训：prompt 里的启发式规则也需要证据，不能凭直觉写。**

**下一个缺口（已识别，未修）：** 真数据探针指出 context 定义了两个指标、也说了会分歧，但没有把两个数变成一个排名的规则，也没有噪声尺度（RPL23 与 HSPA9 差 0.002 算不算差别）。这次没有再发明启发式，而是在 context 里写明**故意不给合成分数与阈值，因为定死它就是一个本 loop 无权做出的科学判断**——`design.md` 把裁决权交给 `cell-eval`，v1 自造一个加权分数只会在 v2 接入 evaluator 时自相矛盾。

真要给尺度，可行且有数据支撑的做法是**错配基线**：用 A 的预测比 B 的真实数据，在本数据集上给出 `pearson≈0.31–0.47 / deg≈0.22–0.30` 的参考带。这条排进 v2。

### 5.3 `--proposer claude`：一条命令跑完一次 LLM 驱动的 run

S1/S2 的探针都是**我在外面手动驱动** `probe_bio_agent.py` 的 `start / context / submit`。这条路证明了接口是通的，但留下一块短板：`run_bio_loop.py` 里 `random_proposer` 是写死的，**没有开关**，所以「一键跑一次 LLM 驱动的完整 run 并留下 `summary.json`」做不到，`random` 与 `claude` 的头对头也就一直没跑成。

`--proposer random|claude` 补上这块。`claude_proposer` 就是 §5 那三个可注入函数里的 `propose`，后端换成 `claude --print`：

- **不给任何工具**（`--allowed-tools ""`）。答案就摊在本机的 `.h5ad` 里，能读文件的 agent 不是在做这个任务——它必须靠自己知道的生物学，而那正是要测的东西。同理换掉默认 system prompt，免得 Claude Code 的工具说明混进来。
- **回复解析不了不算崩，算被拒的一轮。** 提取回复里的第一个 JSON 对象（模型爱包 ```json 围栏或前后加话）；提不出来就返回一个缺字段的 proposal，由既有的校验层拒掉并记录。**proposal JSON 合法率本来就是 §5 要测的四件事之一**，崩掉等于把这个测量扔了。
- **`--proposer-model` 可换**，默认 `sonnet`。

`summary.json` 里新增 `proposer` 与 `mode` 两个字段，所以 run 目录本身就说明了那次跑的是谁、用哪种提法——头对头不必靠外部记账。

### 5.4 Workbench：只读地看一次 run，并且没有用 Gradio

`design.md` §7 冻结的是 Gradio `Blocks` 双栏。实现出来的是同样的双栏，但用标准库的 `http.server` 起——`python scripts/run_bio_ui.py --runs runs/bio`。两条理由：

- **这个界面读的是已经跑完的 run**，没有回调、没有流式、没有服务端会话要维护。一页就是一个目录的函数，为此背一个 websocket 运行时不划算。
- **这台机器上没有 gradio**，装它会在一个已经钉了 vllm / verl / sglang 的 checkout 里重解 fastapi、pydantic 和 huggingface-hub。为了排版承担这个风险不值得。

真正值钱的部分在 `ui/run_view.py`：它把一次 run 变成一个纯 dict，不 import 任何界面框架。要换 Gradio，换的是把这些字段绑到 widget 上，不是重写。

三个刻意的取舍，都是同一条原则——不让截图比 run 本身说得多：

- **被拒的轮次留在时间线里。** proposer 提了什么、被怎么回绝，正是下一轮据以推理的东西；只画计分轮等于展示一次没发生过的 run。
- **open 模式的免费 miss 是调暗，不是隐藏。** 它不花预算，但它确实是模型提出来的。标题里 spent 与 free 分开计数。
- **`vc` 和 run id 并排显示。** `fake` 是种子替身、`released` 读 Arc 发布的预测、只有 `real` 在本机跑了 checkpoint。一张不带这个字段的截图，说明不了到底有没有模型参与。

`design.md` §7.1 的 `Run / Stop / Finalize` 和 `--mode live` 没有做：那几个控件驱动的是 v2 workflow，今天能跑的是 `run_bio_loop.py`，加一个按钮去 shell 它等于多出第二条没测过的起跑路径。§7.3 的 `traj.jsonl` 同理——v1 闭环不产 `TrajectoryEvent`，界面读的是它真写下的 `summary.json` 和 artifacts；等 v2 产出 trajectory，加的是 `run_view.py` 里的一个读取函数，组件不动。

判定 open 模式哪一轮是免费的，靠的是回绝语句的开头 `not a candidate: `——这个前缀现在是 `loop.py` 里的一个常量 `NOT_A_CANDIDATE`，只有成员资格回绝会写它。`summary.json` 不存候选集合，所以事后没有别的办法把「猜到另一半库里去了」和「重复提议」区分开。

## 6. 分步

| 阶段 | 内容 | 完成判据 |
| --- | --- | --- |
| **S0** ✅ | `task.py` + `score.py` + `vc.py` + `loop.py` + 批量 CLI + 33 项测试 | 已达成：两个 `--task` 都用 `--vc fake` 跑通；非法提议被拒且回灌；候选耗尽后是重复拒绝而不是崩 |
| **S1** ✅ | `probe_bio_agent.py` 分步 CLI；sonnet subagent 跑了 8+8 轮常规、6 轮对抗、8 轮盲测 | 已达成，挖出 2 个真 bug 和 4 处 prompt 缺陷，全部已修并钉成测试——见 §5.1 |
| **S2a** ✅ | T1 真数据 | 已达成，且**零下载**：ST-HVG-Replogle 本机已有全套（2.5 GB，7/24 某次 pilot 留下）。checkpoint SHA-256 与 `design.md` §5.4 钉的值逐字符相符；`pert_col` 确为 `gene`、control 确为 `non-targeting`（读出来的，不是猜的）；`prepare_bio_data.py` 五道检查全过，切出 1500×2000 / 24 扰动的 mini subset。见 §5.2 |
| **S2b** ✅ | T2 真数据 | 已达成，走的不是计划里那条路：`prepare_tahoe_released.py`（CSV→h5ad，735 个 C32 条件）跑通 `--vc released`；`prepare_state_eval.py` 用 HTTP range 从 69 GB 的 released eval AnnData 里只取 1,500 个细胞（24 MB），跑通 `--vc real`。plate3 已下完并 md5 校验通过，但**它进不了模型**——2,000 维 HVG 的身份没有公开，见 §2.4c |
| **S3** ✅ | `state_predict` 接真 `state tx infer`（三个任务） | 已达成（gene 任务）：`--vc real --rounds 3` 跑通，每轮一次独立 CLI 调用、约 9 秒、exit 0、各自产物；自跑推理复现 Arc 发布的预测（pearson 差 0.002–0.02）。装 arc-state 必须锁 `torch==2.7.1` 与 `transformers==4.57.6`，见 `examples/bio/README.md`。**molecular 任务同样已达成**（见 §2.4c）：三轮 exit 0、约 10 秒一轮，与 Arc 发布的预测在同一批细胞上对照相符。**cytokine 任务跑通但复现更松**（Δpearson 到 0.154），差距未追查，见 §2.7 |
| **S4** ✅ | LLM 真正开着闭环跑：`--proposer claude` 一条命令跑完一次 run 并留下 `summary.json`；`--mode open` 把选择题换成发现任务 | 机制已达成；探索性单次结果为 T2 秩和 317（随机期望 2208，p≈5e-6）、T1 未见优于随机、T3 对 system context 敏感。正式统计结论仍待 B1–B6。 |
| **UI** ✅ | Workbench：`run_bio_ui.py` 起双栏只读界面，读 run 目录 | 已达成。12 个真实 run（T1/T2、三种 `--vc`、两种 `--mode`）全部渲染；9 项测试，含一项跑真 CLI 再读产物、以及 `?run=` 不能读出 `--runs` 之外。取舍与偏离 `design.md` §7 的理由见 §5.4 |
| **v2** | 回到 `design.md`：工具层、Evo 2、`cell-eval`、reviewer（sonnet subagent，见 §5） | — |

S0 与 S1 不依赖任何下载和 GPU，可以立刻开始；S2a/S2b 的下载与之并行。

## 7. 风险

| 风险 | 触发信号 | 止损 |
| --- | --- | --- |
| T2 的 `drugname_drugconc` 字面格式拼错 | STATE 匹配不到扰动，或静默返回 control | `test_task.py` 做字符串级断言；S2b 用切片里的真实字面值反查一次 |
| Tahoe 切片取不到足够的 drug ∩ checkpoint map | S2b 交集为空或过小 | 换 plate / 换 cell line 重取；候选空间下限写进 `prepare_tahoe_subset.py` 的退出条件 |
| `ST-Tahoe` 的 revision/许可证与预期不符 | S2b 核实 §2.3 时发现 | 立即停 T2 的对外口径，闭环继续跑 `--vc fake` |
| LLM 反复提议同一扰动，闭环空转 | S1 观察到重复率高 | 历史已试项显式写进 prompt 并在校验层去重（已在 §1 闭环里） |
| STATE checkpoint 与 mini subset 不兼容 | S2a 兼容性检查失败 | 停止，不补列不重排（`design.md` §5.3） |
| 本地打分与 `cell-eval` 口径不一致 | v2 换 evaluator 后曲线变形 | 本版分数不对外，只驱动闭环；§4.3 已声明 |

## 8. 第一步

1. `task.py`：`Task` + 两个实例 + `to_pert_value()`。纯数据、零依赖。
2. `test_task.py`：先把 T2 的字面格式钉死，再写别的。
3. `score.py` + `vc.py` 的 `fake_predict()`：让两个任务都有东西可跑。
4. `loop.py` + `scripts/run_bio_loop.py`：两个 `--task` 都用 `--vc fake --rounds 3` 跑通。
5. `test_loop.py`：闭环、拒绝回灌、去重、终止。
6. 然后才是 S1 的 sonnet subagent 接入。

---

## 附录 A：v2 接回工具层时的已核对结论

以下都在 `origin/main@8c14db7c` 上读过代码，v2 直接用，不必重查。

**可复用的接入点：**

| 需求 | 对象 | 位置 |
| --- | --- | --- |
| 工具描述 | `ToolSpec` + `.to_openai_tool()` | `common/execution/tools/specs.py:40` |
| 工具分发 | `ToolBridge` 协议（只需 `dispatch`） | `common/environment/default/tool_bridge.py:160` |
| 白名单/预算/refusal 语义 | `GatewayToolBridge.dispatch` 可照抄 | 同上 `:207` |
| 工具调用解析 | `normalize()` | `common/execution/tools/ingress.py:25` |
| 工具事件自动落盘 | `DefaultEnvironment(event_sink=TrajectoryEnvironmentEventSink(store))` | `common/environment/default/environment.py:62`、`events.py:228` |
| 身份绑定 | `RuntimeEnvironmentAdapter` | `common/environment/runtime_adapter.py:34` |
| 带工具的 agent 循环 | `AlphaApolloAgentRuntime(..., tools=[...])` | `reasoning/runtimes/alphaapollo_runtime.py:71` |
| LLM turn 落盘 | `emit_model_turns` / `emit_tool_events` | `reasoning/workflows/runtime_events.py:35,104` |
| 工具产物 lineage | `ToolCallRecord.artifacts: list[ArtifactRef]` | `schema/models.py` |

**三个坑：**

1. **不要走 `build_workflow` / workflow config 路径。** `reasoning/workflows/config.py:239` 把 tool grant 校验成 `{"python_code", *PUBLIC_TOOL_IDS}`，而 `PUBLIC_TOOL_IDS`（`specs.py:19`）是七个 coding tool，bio tool ID 必被拒。应直接组合 `AlphaApolloAgentRuntime` + `DefaultEnvironment` + `TrajectoryStore`——同一批公开类，不是第二套 runtime，也不要扩大全局 `PUBLIC_TOOL_IDS`。
2. **不要 import `build.py:666` 的 `_production_env`。** 私有，且写死 `execution_mode="isolated"`（面向 podman 沙箱里的 coding tool）。用公开类重写等价的 ~20 行，`execution_mode` 另取名、不挂 `workspace_provider`：STATE 要 GPU、输入是大 h5ad，进不了 coding sandbox。
3. **`ToolSpec.source` 默认值是 Pi 的 commit。** bio ToolSpec 必须显式传 `source="apollo-bio"`，否则 provenance 里会声称来自 `earendil-works/pi`。

**分支冲突：** `common/refactor-target-tree-revision` 删掉了 `reasoning/workflows/runtime_events.py`（-144 行）及一批 reasoning 测试，而 `design.md` §4.3 把该文件标为 `[R]` 复用。`apollo-bio` 因此基于 `origin/main`；v2 接回时若仍要用 `runtime_events`，把依赖收在一个文件里。

## 附录 B：T2 外部事实来源

- STATE 训练数据含 Tahoe-100M、Parse-PBMC、Replogle-Nadig，覆盖基因与药物两类扰动 —— [Arc Institute: STATE](https://arcinstitute.org/news/virtual-cell-model-state)
- `arcinstitute/ST-Tahoe` checkpoint 与 `state tx infer --pert_col drugname_drugconc` 调用形式 —— [ST-Tahoe on Hugging Face](https://huggingface.co/arcinstitute/ST-Tahoe)
- Tahoe-100M 规模（~95.6M 行 expression_data、约 429 GB、parquet）、`drugname_drugconc` 字面格式、`DMSO_TF` 对照、plate 1–14 —— [Tahoe-100M dataset](https://huggingface.co/datasets/tahoebio/Tahoe-100M)
- Tahoe-100M 覆盖 50 个 cancer cell line、1,200 个药物扰动 —— [Arc Institute: Tahoe open-sources Tahoe-100M](https://arcinstitute.org/news/arc-vevo)
