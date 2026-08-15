# Apollo-Bio 历史 README 快照

> [!warning] 已归档
> 本文件保存 2026-08-15 前的 prototype 说明与实验记录，不是当前任务合同。
> 当前入口见 [`../README.md`](../README.md)。

> [!important] 当前目标与正式 benchmark 口径
> 以 [`design.md`](design.md) §0 为准。当前 demo 复用公开 Perturbation Extrapolation benchmark：
> 在 Replogle–Nadig 和 Tahoe-100M 的固定 panel/non-panel splits 上，用 STATE 做细胞背景特异的
> 基因与药物扰动发现。任务、split、隐藏 solution 与 measurements 均来自固定 upstream。

它类比“基因和药物版推荐系统”：细胞背景是用户，gene knockdown 或 drug-dose 是候选，少量 panel
实验是历史行为，STATE 预测所有 non-panel candidates，隐藏的湿实验结果负责验收。

- **G1 Gene perturbation discovery**：Replogle–Nadig，预测 query context 中全部隐藏 CRISPRi
  perturbations 的细胞响应并给出完整 gene ranking。
- **D1 Phenotypic drug discovery**：Tahoe-100M，预测 query cell line 中全部隐藏 drug-dose
  perturbations 的细胞响应并给出完整 drug-dose ranking。

正式报告使用上游六类 measurements：Spearman Effect Size、Perturbation Discrimination、Pearson Δ、
PR-AUC、Spearman LFC 和 DE Overlap，不生成自定义 overall score。Agent 与 STATE 只能读取 reference、
control 和 panel inputs；non-panel solution 只进入隔离 evaluator。当前仓库还没有跑通这两个正式任务。
下面的 gene/molecular/cytokine loop 是历史 prototype，只能说明闭环机制，不再作为当前 demo 或
benchmark 结论。

---

## 1. 历史 prototype：扰动选择闭环（非当前 benchmark）

```
propose → validate → predict → score → record
```

`--vc fake | released | real`：种子替身 / 读 Arc 发布的预测 / 在本机跑 checkpoint。
`--mode listed | open`：印出候选让它选 / 不给候选让它想；两者都只属于历史 selection experiment。
`--proposer random | external`：种子随机走 / 外部 agent（走仓库的 `ExternalAgentRuntime`，
`--agent claude_code|pi|fake`，一律不给工具、替换 system prompt）。

一条命令跑完一次并留下 `summary.json`：

```bash
python scripts/run_bio_loop.py --task molecular \
  --adata examples/bio/data/tahoe_C32_real_mini.h5ad \
  --model-dir /path/to/ST-HVG-Tahoe/fewshot/state_generalization_X_hvg \
  --vc real --proposer external --mode open --rounds 6
```

---

## 2. 历史 prototype runner：已完成

| 能力 | 状态 | 证据 |
| --- | --- | --- |
| 闭环本体（提议/校验/预测/打分/记录） | ✅ | 三个任务、三种 predictor、两种提法都实跑 |
| T1 gene（CRISPRi，Replogle K562） | ✅ | `--vc real` 三轮 exit 0、约 9 秒/轮；自跑推理复现 Arc 发布的预测（pearson 差 0.002–0.02） |
| T2 molecular（drug × dose，Tahoe C32） | ✅ | `--vc real` 三轮 exit 0、约 10 秒/轮；同一批细胞上与 Arc 发布预测对照相符 |
| LLM 驱动 | ✅ | `--proposer external`，走 main 的 `ExternalAgentRuntime`；proposal 合法率与被拒后的改提行为都在 `summary.json` 里 |
| 发现任务（不给候选） | ✅ | `--mode open`，越界提议免费重试并计数 |
| T3 cytokine（细胞因子，Parse B_Intermediate_Memory） | ✅ | 62 个细胞因子 + PBS；`--vc real` 跑通；open 模式 A/B 秩和 p=0.005（说了细胞类型）对 0.85（没说） |
| Workbench（只读看 run） | ✅ | `run_bio_ui.py`，12 个真实 run 全部渲染；每轮一张 `input → asset → claim` 卡片 |

**探索性观察**（细节见 `plan.md` §2.4b、§2.6、§2.7；均待正式 suite 复验）：

- **T2 单次 run 的 rank sum 优于随机 null**：六轮秩和 317，随机期望 2208，p≈5e-6；最好一轮 rank 2/735。
- **T3 上给对 context 就能拿第 1**：说了「intermediate memory B cell」之后，它提的 IL-4 与
  IL-10 正是全集合里效应最大的两个（秩和 83 对期望 189，p=0.005）；不说，低于随机（p=0.85）。
  **这条信息有没有用，取决于目标函数的赢家依不依赖谱系**——T2 的赢家是泛细胞毒药物，
  与谱系无关，所以说不说都一样。
- **一个我们自己的测量 bug，比上面任何一条都重要**：control 只取 60 个细胞时，
  `effect_real` 被系统性抬高（IL-13：10 个 control 细胞算出 4.07，60 个算出 2.53），
  排名与 Arc 全量 control 的排名 Spearman 只有 0.628。加到 256 后升到 0.957。
  `--control-cells` 已成为独立参数，默认 256。**据此撤回了「三个任务动态范围差 5 倍」
  那条结论**，详见 `plan.md` §2.7。
- **剂量维度真的被用起来了**：被拒并告知合法剂量后改提并命中，T1 上不存在这条信息通道。
- **两个专家先验被证伪**（核糖体生物合成不是最大效应；「细胞系不重要」不是通则），
  这正是闭环该产出的东西。

### 代码

```
alphaapollo/workflows/bio/
  task.py      三个任务的差异全在这里（pert_col、control、字段、候选集）
  vc.py        三个 predictor，都是函数不是类
  score.py     pearson_delta / deg_overlap / effect_pred / effect_real
  loop.py      一轮的五步 + 两种提法的 context + 外部 agent proposer
  ui/          Workbench：run_view 出纯 dict，components 出 HTML，app 起服务
scripts/
  run_bio_loop.py         批量跑一次 run
  probe_bio_agent.py      分步驱动（外部 agent 当 proposer）
  run_bio_ui.py           起 Workbench
  bio_weights.py          读 checkpoint 的 pert map（torch 只在这里）
  prepare_bio_data.py     T1 mini subset
  prepare_tahoe_released.py  T2：eval CSV → h5ad（`--vc released`）
  prepare_state_eval.py      T2/T3：HTTP range 从 released eval AnnData 取子集
  prepare_tahoe_subset.py    T2：原始 plate 切片（**当前拒绝执行**，见 §4）
```

三个任务共用同一个闭环，`loop.py` 不认识其中任何一个。唯一的特例是 **molecular**：
它的扰动是「药 + 剂量 + 单位」拼成的字面元组，其余任务的扰动就是提议时那个标签，
所以代码里写的是 `if task.name != "molecular"`，而不是逐个任务列举。

约束：`alphaapollo/workflows/` 不许 import torch / ray / vllm / verl / sglang，
所以读权重的代码在 `scripts/`（`tests/common/test_import_boundaries.py` 钉住）。

**proposer 走 main 的 `ExternalAgentRuntime`**（#198），不再自己 `subprocess` 调 CLI：
每个任务一个干净 workspace、`AgentTask.tools=()` 是声明出来的授权、session runner 可注入
（测试不需要任何 CLI）、回复从 `stream-json` 的 turns 里取而不是从 stdout 里刮。
**codex 不在可选之列**：它的原生工具删不掉（`docs/reasoning/external-agent-tool-bridge.md`
的 "Native tools removable" 一栏），而答案就在本机的 `.h5ad` 里——能读文件的 agent 不是在做
这个任务，是在查答案。所以 `external_proposer` 直接拒绝它，而不是跑完给一组看起来一样、
含义不同的数。

---

## 3. v2：待实现

v1 打穿的是**一条竖线**（真数据 → 真模型 → 真 GPU → LLM 真在驱动 → 可证伪的结论）。
v2 要补的是**横向的工具编排**——`design.md` 描述的那张图。

| 能力 | 为什么要 | 完成判据 |
| --- | --- | --- |
| 工具层：7 个 `ToolSpec` + 白名单分发 | 现在 LLM 只会「填一个 JSON」，不会「选一个工具」。选择行为是 v2 要测的东西 | 未列出的 tool name 被拒；每个工具先校验参数再动手；一次 run 的 tool call 全部可追溯 |
| reviewer 角色 + 一次修复 | 现在没有任何东西复核结论。注入一个参数错误应该能被发现并重试 | 注错→reviewer 报出→自动改一次→通过，全过程在 run 里 |
| `cell-eval` 接入 | 现在用自写的 `score.py`。对外报数要用领域公认的评测 | 同一个 run 上 `cell-eval` 与 `score.py` 的指标并列，差异有解释 |
| Evo 2 + `sequence.get` | design 的第二个生物模型，一个字节都还没下 | 锁定 GRCh38 窗口的 FASTA + manifest；variant smoke path 跑通 |
| `TrajectoryEvent` / `ArtifactRef` | 现在 run 目录是自定义的 `summary.json`，不是 v3 的合同 | Workbench 改读 `traj.jsonl`（`run_view.py` 加一个读取函数，组件不动） |
| replay | 断网/断 API 时回放**真实历史 run**，显式标记 `REPLAY` | 不是预制动画；标记不可关闭 |

**明确不做**：训练/微调任何模型、Tahoe 全量下载、用 Evo 2 分数替代表达预测、通用 LIMS。

---

## 4. 两个已知欠债

**一、T2 跑的是 Arc 评测用过的细胞，不是没见过的细胞。**
checkpoint 吃 2,000 维 HVG 空间，而**哪 2,000 个基因没有公开**（`var_dims.pkl` 是全部 62,710；
eval CSV 与 eval AnnData 都只给下标 0–1999；atlas 桶只有 obs；训练 config 指向 Arc 内网）。
`state tx preprocess_train` 是从你给的 adata 里现选 HVG，重跑会选出另一组，静默算错。
plate3 已下完并 md5 校验通过，躺在本地等这件事解决。反解试过，失败了，死路记在 `plan.md` §2.4c。

**二、每个 A/B 都还是 n=1。** T3 的 A/B 差得很大（p=0.93 对 0.011），T2 的三臂却分不开——
换个统计量方向就翻（`plan.md` §2.4b 的修正）。**要把任一条当成结论，得重复跑。**
另外 open 模式给的样例是固定 12 个，在 62 个候选里占 19%、在 735 里只占 1.6%，
跨任务比较时这条不可忽略。

---

## 5. 分工

沿用 `design.md` §8 的边界，按**剩余**工作重排：

| Owner | 负责 | 完成判据 |
| --- | --- | --- |
| ruiqiu | 工具层与 agent 角色：7 个 `ToolSpec`、白名单分发、reviewer、错误修复、trajectory 事件 | 无 UI 也能从 CLI 走完「选工具→调用→复核→修一次」 |
| yiming | 数据与评测：`cell-eval` 接入、Evo 2 输入（GRCh38 FASTA + manifest）、HVG 身份、第三个任务的数据 | 指标可复现；checksum 与 manifest 齐全；plate3 能进模型 |
| xieyi | 展示与打包：Workbench 改读 `traj.jsonl`、产物/证据面板、replay、启动脚本 | UI 展示的每个字段都来自真实 run；故障时可切到明确标记的 replay |

边界：ruiqiu 不写 UI；xieyi 不改模型接线；三人共享的只有 task schema、tool schema 和展示字段。

---

## 6. 记录在哪

- **`design.md`** — 冻结前的完整设计（领域对象、工具 schema、UI 分区、模型版本）。
  它描述的是 v2 的目标形态；其中 Qwen/Gemma 自托管、`models.yaml`、8/19 现场时间表**已作废**，
  §7 的 Gradio 与 `traj.jsonl` 两条与实现有偏离，理由在 `plan.md` §5.4。
- **`plan.md`** — v1 的实施记录，**包括失败的判断和死路**（细胞系并非关键、HVG 反解失败、
  open 模式四次迭代）。这些不删：它们是这个项目最贵的部分。
- **`examples/bio/README.md`** — 数据、权重、环境、怎么跑，含实测数字。
