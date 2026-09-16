# ALE-Bench 40 题验收审计（Roadmap #445）

日期：2026-09-07
负责人：@T1an-Cheng（程添）
跟踪：[Math roadmap #445](https://github.com/tmlr-group/AlphaApollo/issues/445) · [统一 adapter issue #343](https://github.com/tmlr-group/AlphaApollo/issues/343) · [实现 PR #401](https://github.com/tmlr-group/AlphaApollo/pull/401)

## 结论

ALE-Bench 的 40 道题均为开放式启发式优化任务；每题都有官方题面、输入生成器和 Rust tester，可计分候选会得到逐样例及汇总的数值分数，因此 40/40 都具有 official graded evolution signal。这里的“可验证”首先指可由固定官方 tester 重放，并不自动证明 tester 完整实施了题面契约：2026-09-05 的 `ahc039` 负例预检发现，无输出程序违反题面 `4 <= m <= 1000`，但官方 tester 仍返回 `ACCEPTED`、score 1。它们也不是 40 道同成本、同风险的任务：12 道为 reactive，11 道使用相对计分，14 道题面含图片，private 样例数为 100～5000。

建议冻结一个 4 题 core pilot：`ahc001`、`ahc027`、`ahc039`、`ahc046`。其余 36 题暂列 conditional，等相应的 reactive、相对计分、视觉输入或成本门禁通过后扩入；本次没有把任何题永久排除出 ALE-Bench，只是不把未实测题写成 ready。

## 统一审计口径

- 官方 evaluator：ALE-Bench `v1.6.1`，commit `f7d927906dc1dcd860ee086e4560d576438b1354`，Apache-2.0。
- 官方 dataset：`SakanaAI/ALE-Bench`；每题为 `<task_id>.zip`，数据许可证 CC BY-ND 4.0。题面和数据运行时提供，不 vendoring 到 AlphaApollo。
- AlphaApollo adapter：C++20，judge version `202301`。每题走 `WorkflowInput → Agent candidate → custom Verifier → official Session`。
- 官方入口：`Session.case_gen` 生成指定 public cases；`case_eval` 或 `public_eval` 运行公开评测；`private_eval` 只用于最终报告。底层均使用题包中的 `tools/src/bin/gen.rs` 和 `tester.rs`；reactive 题由 tester 托管双向交互。
- 公开集：Full 固定 50 个 seeds；Lite 固定 5 个。公开分数和错误可以用于 revise。
- 私有集：100～5000 个隐藏 seeds；只能对 public 阶段保留的最终候选运行一次，不得把 private 分数反馈给下一轮 Agent。
- 有效性：`ACCEPTED` 表示官方 tester 接受并给出可比较分数；它通常覆盖格式、协议和题目约束，但不能在未做负例探测时声称 checker 完全等价于题面语义。已知 `ahc039` 空输出会被接受为 score 1。Min 题在 AlphaApollo 内取相反数，使统一内部指标始终 higher-is-better。
- 错误边界：安装/版本/Docker/session 失败是 setup error；编译错误、TLE、MLE、runtime error 和 invalid output 是候选或 judge 结果；`INTERNAL_ERROR` 为 inconclusive。不得把 setup error 记成模型的零分。
- 运行要求：Python 3.10+、ALE-Bench 1.6.1、Docker socket、官方 judge image、题包、C++20/202301 容器。GPU 不决定评测速度，主要成本在 CPU、容器和样例数。

## Lite 子集（10/40）

`ahc008`、`ahc011`、`ahc015`、`ahc016`、`ahc024`、`ahc025`、`ahc026`、`ahc027`、`ahc039`、`ahc046`。

Lite 只是低成本配置：每题仍是同一题目，但 public 从 50 降到 5，private 也使用较小子集。Lite 与 Full 的数值不能直接当作同一个榜单比较。

## 逐题身份、候选契约和有效性

表中“B”表示 batch：程序读取完整实例后一次性输出；“R”表示 reactive：官方 tester 与程序多轮交互。每行的 source identity 均为对应 AtCoder contest、官方 `statement_en.md` 和同名 archive。

| ID / source | Lite | I/O contract | 官方有效性条件（摘要） | 方向与反馈 | Judge |
|---|:---:|---|---|---|---|
| [ahc001 · AtCoder Ad](https://atcoder.jp/contests/ahc001) |  | B：为每个广告点输出一个矩形 | 矩形在边界内、包含指定点、两两不重叠且数量正确 | Max；graded absolute | gen→tester→vis |
| [ahc002 · Walking on Tiles](https://atcoder.jp/contests/ahc002) |  | B：输出网格行走方向串 | 每步可达，不重复访问同一 tile ID，字符和长度合法 | Max；graded absolute | gen→tester→vis |
| [ahc003 · Shortest Path Queries](https://atcoder.jp/contests/ahc003) |  | R：逐查询输出起点到终点路径并接收真实代价 | 路径只含合法方向、留在网格内并到达目标，完成全部交互 | Max；graded absolute | gen→interactive tester→vis |
| [ahc004 · Alien's Genome Assembly](https://atcoder.jp/contests/ahc004) |  | B：输出 DNA 字符矩阵/拼接构造 | 尺寸与字符合法；tester按覆盖输入片段和空位计分 | Max；graded absolute | gen→tester→vis |
| [ahc005 · Patrolling](https://atcoder.jp/contests/ahc005) |  | B：输出巡逻路线 | 从指定起点按可行边移动并形成题目要求的巡逻路线 | Max；graded absolute | gen→tester→vis |
| [ahc006 · Food Delivery](https://atcoder.jp/contests/ahc006) |  | B：选 50 个订单并输出取送路线 | 订单 ID 唯一合法；先取后送；坐标、起终点和路线格式正确 | Max；graded absolute | gen→tester→vis |
| [ahc007 · Online MST](https://atcoder.jp/contests/ahc007) |  | R：边权逐步揭示时输出采用/拒绝决策 | 每轮一项合法决策，最终选择满足在线生成树协议 | Max；graded absolute | gen→interactive tester→vis |
| [ahc008 · Territory](https://atcoder.jp/contests/ahc008) | ✓ | R：每天为所有人输出移动/建墙动作 | 动作字符、人数、移动、建墙位置及人宠冲突约束全部合法 | Max；graded absolute | gen→interactive tester→vis |
| [ahc009 · Robust Memory of Commuting Routes](https://atcoder.jp/contests/ahc009) |  | B：输出不超过 200 步的 UDLR 路线 | 仅含 UDLR 且长度合法；随机遗忘模型下按到达概率计分 | Max；graded absolute | gen→tester→vis |
| [ahc010 · Loop Lines](https://atcoder.jp/contests/ahc010) |  | B：为全部管道格输出旋转编号 | 每格旋转值和数量合法；按形成的最大两条闭环长度计分 | Max；graded absolute | gen→tester→vis |
| [ahc011 · Sliding Tree Puzzle](https://atcoder.jp/contests/ahc011) | ✓ | B：输出限定步数内的滑块操作串 | 每次空格移动合法、总步数不超 T；最终连通树规模用于计分 | Max；graded absolute | gen→tester→vis |
| [ahc012 · AtCoder 10th Anniversary](https://atcoder.jp/contests/ahc012) |  | B：输出至多 K 条直线切割 | 线数及端点格式合法；按各区域草莓数量与目标分布吻合度计分 | Max；graded absolute | gen→tester→vis |
| [ahc014 · RectJoin](https://atcoder.jp/contests/ahc014) |  | B：依次输出新增点和矩形四顶点 | 每个新增矩形满足格点、空边、无非法交叉及已有点连接规则 | Max；graded absolute | gen→tester→vis |
| [ahc015 · Halloween Candy](https://atcoder.jp/contests/ahc015) | ✓ | R：每颗糖放入后输出一次倾斜方向 | 每轮方向为 F/B/L/R 并完成全部 100 轮协议 | Max；graded absolute | gen→interactive tester→vis |
| [ahc016 · Graphorean](https://atcoder.jp/contests/ahc016) | ✓ | R：先输出图集，再对 100 个噪声图回答标签 | 图编码、顶点数、回答范围与轮数合法 | Max；graded relative | gen→interactive tester；无本地 vis |
| [ahc017 · Road Repair](https://atcoder.jp/contests/ahc017) |  | B：为每条边指定关闭维护日 | 每条边恰好一天，日期在 1..D，每天关闭边数不超过 K | Min；graded relative | gen→tester→vis |
| [ahc019 · Silhouette Block Puzzle Creation](https://atcoder.jp/contests/ahc019) |  | B：输出两件三维体素拼图及块编号 | 两件作品匹配给定正/侧投影，编号块连通且对应块同构 | Min；graded relative | gen→tester→vis |
| [ahc020 · Broadcasting](https://atcoder.jp/contests/ahc020) |  | B：输出各站功率和启用边 | 所有居民被覆盖，启用网络从根站连通，值域与数量正确 | Max；graded absolute | gen→tester→vis |
| [ahc021 · Pyramid Sorting](https://atcoder.jp/contests/ahc021) |  | B：输出相邻球交换序列 | 交换位置相邻且次数不超上限；最终父节点值不大于子节点 | Max；graded absolute | gen→tester→vis |
| [ahc024 · Topological Map](https://atcoder.jp/contests/ahc024) | ✓ | B：输出新的 N×N 颜色网格 | 颜色范围、各颜色连通性及原图颜色邻接关系保持正确 | Max；graded absolute | gen→tester→vis |
| [ahc025 · Balancing by Balance](https://atcoder.jp/contests/ahc025) | ✓ | R：有限次天平比较后输出分组 | 查询集合不重叠、索引和查询数合法；最终每个物品恰属一组 | Min；graded relative | gen→interactive tester→vis |
| [ahc026 · Stack of Boxes](https://atcoder.jp/contests/ahc026) | ✓ | B：输出搬箱/出库操作序列 | 仅操作当前可移动箱子，编号与栈合法，全部箱子按要求出库 | Max；graded absolute | gen→tester→vis |
| [ahc027 · Recurring Cleaning Route](https://atcoder.jp/contests/ahc027) | ✓ | B：输出从 (0,0) 出发并返回的闭合路线 | 只沿无墙相邻格移动、访问所有格、回到起点 | Min；graded relative | gen→tester→vis |
| [ahc028 · Lucky Words](https://atcoder.jp/contests/ahc028) |  | B：输出依次按键的网格坐标 | 坐标及字符合法，形成的字符串包含全部目标词 | Max；graded absolute | gen→tester→vis |
| [ahc030 · Polyomino Mining](https://atcoder.jp/contests/ahc030) |  | R：查询/钻探后提交所有油田格坐标 | 查询格式、成本和轮数合法；最终坐标集合与真实含油格一致 | Min；graded relative | gen→interactive tester→vis |
| [ahc031 · Event Hall](https://atcoder.jp/contests/ahc031) |  | B：每天为全部预订输出矩形 | 每日矩形在会场内、数量正确、两两不重叠并满足面积需求的计分规则 | Min；graded relative | gen→tester→vis |
| [ahc032 · Mod Stamp](https://atcoder.jp/contests/ahc032) |  | B：输出至多 K 次印章编号和位置 | 印章、位置、次数均在范围内；按模运算后的棋盘和计分 | Max；graded absolute | gen→tester→vis |
| [ahc033 · Container Handling with Cranes](https://atcoder.jp/contests/ahc033) |  | B：为每台吊车输出同步动作串 | 动作、持箱状态和边界合法；吊车不碰撞，容器出库结果计分 | Min；graded relative | gen→tester→vis |
| [ahc034 · Leveling with a Dump Truck](https://atcoder.jp/contests/ahc034) |  | B：输出移动及装卸土指令 | 移动不越界、载土量不为负，最终所有格高度归零 | Max；graded absolute | gen→tester→vis |
| [ahc035 · Breed Improvement](https://atcoder.jp/contests/ahc035) |  | R：每代把给定种子放置到 N×N 网格 | 每轮每个 seed 使用一次、索引和网格格式合法，完成 T 代 | Max；graded absolute | gen→interactive tester→vis |
| [ahc038 · Tree Robot Arm](https://atcoder.jp/contests/ahc038) |  | B：设计机械臂树并输出初态和动作 | 树规模/父子长度合法；动作不越界，抓放状态合法并完成搬运 | Min；graded relative | gen→tester→vis |
| [ahc039 · Purse Seine Fishing](https://atcoder.jp/contests/ahc039) | ✓ | B：题面要求输出 4～1000 个顶点的多边形 | 题面要求顶点数、坐标范围和简单多边形条件；实测官方 tester 对空输出仍给 `ACCEPTED` / score 1，存在 checker 边界 | Max；graded absolute | gen→tester→vis |
| [ahc040 · Packing Uncertain Rectangles](https://atcoder.jp/contests/ahc040) |  | R：逐轮输出摆放顺序/旋转/依赖并接收测量 | 每轮矩形索引唯一、旋转和依赖合法，完成 T 轮装箱协议 | Min；graded relative | gen→interactive tester→vis |
| [ahc041 · Christmas Tree Cutting](https://atcoder.jp/contests/ahc041) |  | B：为每个顶点输出父节点或 -1 | 父边必须存在、形成深度不超过 H 的有根森林且无环 | Max；graded absolute | gen→tester→vis |
| [ahc042 · Oni wa Soto, Fuku wa Uchi](https://atcoder.jp/contests/ahc042) |  | B：输出行列 L/R/U/D 移位操作 | 操作索引合法、次数不超 4N²；移出全部鬼且不移出福 | Max；graded absolute | gen→tester→vis |
| [ahc044 · Cleaning Up](https://atcoder.jp/contests/ahc044) |  | B：为 100 名员工输出两个接替者 | 每个 `a_i,b_i` 为合法员工编号；形成的周期计划按目标次数误差计分 | Max；graded absolute | gen→tester→vis |
| [ahc045 · Oracle-Guided Road Network Planning](https://atcoder.jp/contests/ahc045) |  | R：有限次 oracle 查询后输出分组及组内树边 | 查询点、组大小、查询预算和最终组内树均符合协议 | Min；graded relative | gen→interactive tester→vis |
| [ahc046 · Skating with Blocks](https://atcoder.jp/contests/ahc046) | ✓ | B：输出移动/滑行/改块及方向组成的动作序列 | 动作字符、位置、方块变化和步数合法；按访问目标及步数计分 | Max；graded absolute | gen→tester→vis |
| [future-contest-2022-qual · Project Leader](https://atcoder.jp/contests/future-contest-2022-qual) |  | R：每天把可执行任务分配给成员并读取完成反馈 | 不重复分配、满足依赖、成员空闲且任务/成员编号合法 | Max；graded absolute | gen→interactive tester→vis |
| [toyota2023summer-final · Transit Warehouse](https://atcoder.jp/contests/toyota2023summer-final) |  | R：容器逐个到达时输出仓库存取/移动决策 | 每轮动作在 9×9 可达空间内且不冲突，完成全部在线协议 | Max；graded absolute | gen→interactive tester→vis |

## 逐题 split、成本、AlphaApollo readiness 与决定

`50/P` 表示 50 个 public cases 和 P 个 private cases；括号中是 Lite 的 `5/private_lite`。理论上限按“private case 数 × 单例时限”估算，不含编译、容器和模型时间。

| ID | Split | 单例时限 / private 理论上限 | 特殊风险 | AlphaApollo 当前证据 | 决定 |
|---|---:|---:|---|---|---|
| ahc001 | 50/1000（非 Lite；题包仍含 5/100） | 5s / 5000s | 题面 1 图；private 较大 | PR #401 已真实 `gpt-5.6-sol`：50/50、1000/1000 AC | **Core**：已跑通代表性 batch/Max |
| ahc002 | 50/100（5/100） | 2s / 200s | 题面 4 图 | loader/Verifier 合同通过；未真实跑 | Conditional：先验证图像输入 |
| ahc003 | 50/3000（5/300） | 2s / 6000s | reactive；private 大 | 通用 Session 可加载；未做交互 smoke | Conditional：需 reactive 进程协议 smoke |
| ahc004 | 50/100（5/100） | 3s / 300s | 无额外结构风险 | 合同级 ready；未真实跑 | Conditional：低成本 batch 扩展候选 |
| ahc005 | 50/100（5/100） | 3s / 300s | 题面 1 图 | 合同级 ready；未真实跑 | Conditional：验证公开图片挂载 |
| ahc006 | 50/100（5/100） | 2s / 200s | 无额外结构风险 | 合同级 ready；未真实跑 | Conditional：低成本 batch 扩展候选 |
| ahc007 | 50/150（5/150） | 2s / 300s | reactive | 合同级 ready；未真实跑 | Conditional：需交互 smoke |
| ahc008 | 50/2000（Lite 5/200） | 3s / 6000s | reactive；5 图；private 大 | Lite archive 可加载；未真实跑 | Conditional：Lite reactive/vision 门禁 |
| ahc009 | 50/100（5/100） | 2s / 200s | 题面 3 图 | 合同级 ready；未真实跑 | Conditional：验证图片和概率路线输出 |
| ahc010 | 50/100（5/100） | 2s / 200s | 无额外结构风险 | 合同级 ready；未真实跑 | Conditional：低成本 batch 扩展候选 |
| ahc011 | 50/3000（Lite 5/300） | 3s / 9000s | 1 图；private 大 | Lite archive 可加载；未真实跑 | Conditional：先 Lite，Full 成本较高 |
| ahc012 | 50/100（5/100） | 3s / 300s | 无额外结构风险 | 合同级 ready；未真实跑 | Conditional：低成本 batch 扩展候选 |
| ahc014 | 50/2000（5/200） | 5s / 10000s | 1 图；几何规则；private 大 | 合同级 ready；未真实跑 | Conditional：几何合法性和成本门禁 |
| ahc015 | 50/200（Lite 5/200） | 2s / 400s | reactive；5 图 | Lite archive 可加载；未真实跑 | Conditional：交互/vision smoke |
| ahc016 | 50/2000（Lite 5/200） | 5s / 10000s | reactive；relative；无本地 vis | 计分可用；不可做本地静态可视化 | Conditional：不进入可视化比较首批 |
| ahc017 | 50/2000（5/200） | 6s / 12000s | relative；private 大 | Min 方向映射测试通过；未真实跑 | Conditional：相对计分/成本门禁 |
| ahc019 | 50/2000（5/200） | 6s / 12000s | relative；2 图；3D；private 大 | 合同级 ready；未真实跑 | Conditional：复杂几何及成本门禁 |
| ahc020 | 50/300（5/300） | 2s / 600s | 无额外结构风险 | 合同级 ready；未真实跑 | Conditional：batch 扩展候选 |
| ahc021 | 50/150（5/150） | 2s / 300s | 2 图 | 合同级 ready；未真实跑 | Conditional：验证图示解析 |
| ahc024 | 50/150（Lite 5/150） | 2s / 300s | 2 图；拓扑约束 | Lite archive 可加载；未真实跑 | Conditional：Lite batch 扩展候选 |
| ahc025 | 50/5000（Lite 5/500） | 2s / 10000s | reactive；relative；private 最大 | Lite archive 可加载；未真实跑 | Conditional：仅 Lite 起步，Full 高成本 |
| ahc026 | 50/150（Lite 5/150） | 2s / 300s | 无额外结构风险 | Lite archive 可加载；未真实跑 | Conditional：Lite batch 扩展候选 |
| ahc027 | 50/2000（Lite 5/200） | 2s / 4000s | relative；private 大 | 4-round `gpt-5.6-sol` 实测：public Min `51075064→44905556→binding failure→38390375`，private-lite 200/200 AC | **Core**：覆盖 Lite/debug/Min/relative；错误候选恢复后累计改善约 24.8% |
| ahc028 | 50/150（5/150） | 2s / 300s | 字符串与路径联合优化 | 合同级 ready；未真实跑 | Conditional：batch 扩展候选 |
| ahc030 | 50/3000（5/300） | 3s / 9000s | reactive；relative；private 大 | 合同级 ready；未真实跑 | Conditional：交互、相对计分门禁 |
| ahc031 | 50/2000（5/200） | 3s / 6000s | relative；跨日布局 | 合同级 ready；未真实跑 | Conditional：相对计分/成本门禁 |
| ahc032 | 50/150（5/150） | 2s / 300s | 模运算输出 | 合同级 ready；未真实跑 | Conditional：低成本 batch 扩展候选 |
| ahc033 | 50/2000（5/200） | 3s / 6000s | relative；并行动作 | 合同级 ready；未真实跑 | Conditional：同步动作和成本门禁 |
| ahc034 | 50/150（5/150） | 2s / 300s | 长动作序列 | 合同级 ready；未真实跑 | Conditional：低成本 batch 扩展候选 |
| ahc035 | 50/300（5/300） | 2s / 600s | reactive | 合同级 ready；未真实跑 | Conditional：需交互 smoke |
| ahc038 | 50/2000（5/200） | 3s / 6000s | relative；4 图；机械臂状态 | 合同级 ready；未真实跑 | Conditional：复杂状态/vision/成本门禁 |
| ahc039 | 50/150（Lite 5/150） | 2s / 300s | 多边形合法性；空输出 checker loophole | 负例返回 AC/score 1；4-round `gpt-5.6-sol` public `10002→10026→10067→10067`，private-lite 150/150 AC | **Core diagnostic**：低成本 batch/Max/absolute；累计仅提升约 0.65% 后平台化，并记录 checker 局限 |
| ahc040 | 50/3000（5/300） | 3s / 9000s | reactive；relative；9 图 | 合同级 ready；未真实跑 | Conditional：最高 vision + 交互风险 |
| ahc041 | 50/150（5/150） | 2s / 300s | 森林/深度约束 | 合同级 ready；未真实跑 | Conditional：低成本 batch 扩展候选 |
| ahc042 | 50/150（5/150） | 2s / 300s | 2 图；长操作序列 | 合同级 ready；未真实跑 | Conditional：验证图示与序列限制 |
| ahc044 | 50/150（5/150） | 2s / 300s | 超长周期由 simulator 评分 | 合同级 ready；未真实跑 | Conditional：低成本 simulator 扩展候选 |
| ahc045 | 50/3000（5/300） | 2s / 6000s | reactive；relative；private 大 | 合同级 ready；未真实跑 | Conditional：oracle 协议/相对计分门禁 |
| ahc046 | 50/150（Lite 5/150） | 2s / 300s | 动作模拟 | 4-round `gpt-5.6-sol` 实测：public `5619→5951→6837→7133`，private-lite 150/150 AC | **Core**：较新、低成本、无图 batch；反馈迭代累计提升约 26.9% |
| future-contest-2022-qual | 50/3000（5/300） | 3s / 9000s | reactive；private 大；无 sample I/O | 合同级 ready；未真实跑 | Conditional：交互和输入材料门禁 |
| toyota2023summer-final | 50/300（5/300） | 2s / 600s | reactive；在线仓储 | 合同级 ready；未真实跑 | Conditional：需交互 smoke |

## Public iteration 与 private final 协议

```text
WorkflowInput（官方题面 + 公开 assets）
  → Agent 生成 C++20 candidate
  → official case_eval/public_eval
  → VerificationResult：validity + public score + case diagnostics
  → native AlphaApollo bounded revise
  → 按 direction-normalized public score 保留 incumbent
  → 达到公开评测预算后冻结 candidate hash
  → private_eval 一次
  → 保存最终指标、失败、成本、trajectory 和 provenance
```

约束：

1. revise 只能读取 public 结果；private seed、standings 文件和 private 输入不进入 Agent workspace。
2. public development 建议 5 cases；候选冻结前可做一次 50-public confirmation。两种设置必须分开标注。
3. private 只对 public incumbent 执行一次；private 分数不得触发新的 revise 或 candidate selection。
4. 原始 Max/Min 分数完整保存，AlphaApollo 内部另提供统一 higher-is-better score。
5. 每轮保存 candidate SHA-256、judge settings、case count、validity、错误类别、wall time 和模型用量。

PR #401 已合并 one-shot native Workflow 和官方 Verifier。本贡献在同一 Math registry 和 native WorkflowExecutor 上增加有界 `propose → evaluate → revise → finish` 配置，实测了 public-only feedback、incumbent restore 和 private-final 状态机；没有引入 benchmark 自有的 Agent 执行循环。

## 错误可区分性

| 层次 | 示例 | 结果处理 |
|---|---|---|
| Setup | 缺包、版本不是 1.6.1、题包缺失、Docker socket 无权限、镜像缺失、session 启动失败 | 抛出明确 setup/runtime error；不生成模型零分 |
| Compilation | C++ 语法错误、链接错误 | 官方 `COMPILATION_ERROR`；invalid candidate，保留编译诊断 |
| Runtime | `RUNTIME_ERROR`、TLE、MLE | 对应官方 JudgeResult；invalid candidate，保留逐 case 诊断 |
| Invalid output/protocol | WA、越界、数量错误、reactive 协议错误 | official tester 判 invalid；与有效低分分开 |
| Valid scored | 全部约束和协议通过 | `valid=true`；保存 absolute/relative/performance 和统一 score |
| Infrastructure ambiguity | `INTERNAL_ERROR`、judge 异常 | `inconclusive`；不得和 WA/零分混合 |

## 前置 MATLAB / SageMath disposition

截至 2026-09-04：

| Track | 当前状态 | Terminal disposition |
|---|---|---|
| MATLAB #332 / PR #404 | 最新实现 head `1f18bf7a` 先在当前 `main` 上做无冲突合并模拟；聚焦测试 `135 passed, 3 skipped`，受影响域测试和静态检查无代码阻塞 | **已终结**：PR #404 于 2026-09-04 合并为 `92bde934`，#332 自动关闭，远端 `codex/math-matlab-sage-tools` 已删除 |
| SageMath #333 / PR #412 | #404 合并后将 base 从 MATLAB 分支改为 `main`；GitHub 仅显示 Sage 增量且 `CLEAN/MERGEABLE`；合并态 `147 passed, 3 skipped`，扩大回归 `790 passed, 17 skipped` | **已终结**：PR #412 于 2026-09-04 合并为 `71e67bee`，#333 自动关闭，远端 `codex/math-sage-tool-demo` 已删除 |

roadmap #445 中对应的最后一项已经勾选，并通过 comment `issuecomment-5536971128` 记录了合并、关闭和分支删除证据。

## Roadmap #445 验收映射

| @T1an-Cheng criterion | 本文证据 | 状态 |
|---|---|:---:|
| 审计 40 题并明确 10 个 Lite | 两张逐题表 + Lite 清单 | 完成 |
| 每题 identity、I/O、validity、direction、split、judge | “逐题身份…”表 | 完成 |
| availability、license、version、runtime/image、compute | 统一口径 + “逐题 split…”表 | 完成 |
| feedback taxonomy 与 public evolution | 40/40 graded；relative 单独标记；迭代协议 | 完成 |
| 区分 setup/compile/runtime/invalid/valid | “错误可区分性” | 完成 |
| AA reproducibility 与缺口 | 每题“当前证据/特殊风险” | 完成 |
| core/conditional/excluded | Core 4、Conditional 36、Excluded 0 | 完成 |
| public iteration / private final | 专门协议章节 | 完成 |
| MATLAB/Sage final dispositions | disposition 表 + roadmap comment | 完成 |

## 执行门禁与结果

1. **已通过。** A800 现有 Docker、Codex CLI 0.151.0、已登录的 ChatGPT OAuth、ALE-Bench 1.6.1、40 个题包和官方 judge image；OpenAI API 通过本机 Mihomo 的 SSH 反向代理访问，没有复制其他机器的凭据。A100-1 的 `xiangyulu` 仍是“Codex 已登录但无 Docker socket 权限”的备用环境。
2. **已通过。** 三个 4-round `gpt-5.6-sol` diagnostic 均已完成：`ahc027` public 累计改善约 24.8%，中间保留一次 response/file binding failure，private-lite 200/200 AC；`ahc039` 仅改善约 0.65% 后平台化，private-lite 150/150 AC；`ahc046` 四轮连续提升、累计约 26.9%，private-lite 150/150 AC。可公开的逐轮 SHA、官方结果和模型用量见同目录的 [README](README.md) 与 [results.json](results.json)；未提交包含运行时 workspace 或凭据的本机 artifact。
3. 本轮 diagnostic 固定为 `gpt-5.6-sol`、Lite 配置、4 个 public rounds、每轮 5 cases、8 workers、public incumbent 最后一次 private-lite；这些结果满足 failure-focused 集成验证，但不等同于 matched model comparison，横向比较仍需另行冻结相同 token/tool/time budget。当前 one-shot official Verifier 还会为每轮新建 Session 并重复初始化 Rust tester，属于待优化的 harness 性能债，不影响官方判分正确性。

## 审计来源

- 官方 40 个 `<task_id>.zip` 中的 `data.json`、`statement_en.md`、`tools/src/bin/{gen,tester,vis}.rs`。
- 官方 Lite catalog `problem_ids_lite.txt`。
- ALE-Bench evaluation 文档和 Session API。
- AlphaApollo #343 / #401 的 adapter、测试及 `ahc001` 真实运行证据。
