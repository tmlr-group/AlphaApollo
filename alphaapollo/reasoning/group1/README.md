# Group 1 · Reasoning control core

单分支 propose → verify → revise 的控制核心。这里放 Group 1 自己的分工、上手说明和设计边界,
不影响 `reasoning/` 下其他 group 的东西。

## 这一片是什么

- `loop.py` — `SingleBranchLoop`:propose → verify → revise 驱动。审计事件 + artifact 落盘,
  FP=0 认证门。
- `session.py` — `ProblemSession`:GT 隔离的 eval 接缝。
- `solver.py` — `GenerationSolver`:无工具的生成 solver,跑在 `common.generation` 上。
- `eval/` — AIME2024 adapter + 整数答案 checker + benchmark harness + 数据集快照。
- `protocols.py` — `Solver` / `Verifier` 缝(Group 0 提供,loop 只依赖它,不依赖具体实现)。

## 三块怎么对接

| 块 | 分支 / PR | 谁 |
|---|---|---|
| loop + session + solver + eval | `reasoning/single-branch-loop`(本 PR) | Jinbo |
| verifier | #125 `feat/reasoning-basic-verifier` | Shiyang |
| 架构 base | #134 `refactor/architecture-vnext` | Group 0 |

三块只在 `reasoning/__init__.py` 的导出行重叠(各加各的)。loop 吃 `Verifier` protocol,不吃 #125 的实现
—— 互补,无平行契约。

## 分工(草案,可讨论)

| 人 | 负责 | 后续 |
|---|---|---|
| **Jinbo** | loop / session / eval + 三平面 + 架构收口 | 维护 loop+eval;平面③ generation 接线(和 Learning 对齐,不搬回 reasoning);更多领域 adapter |
| **Yiming** | reasoning loop 问题排查 + 后续功能 | 先熟悉(见下)→ loop 不变量加固/排查 → 加功能:多轮 solver、终止/修订策略、trajectory viewer |
| **Shiyang** | verifier 本体 | 确定性检查器(认证核心)· 多数决 · 类型化 witness · 脱敏 · #125 的 review |

接缝:Jinbo 的 `verify(candidate)` ← Shiyang 的 verifier;Yiming 在 loop 内部演进(不碰 verifier 本体、
不碰 schema);契约变更走 #134 additive schema review。

## 上手(给新加入的人)

### 第一步:跑起来 + 复现
1. checkout 本分支,`python -m pytest tests/reasoning/ -q` → 全绿。
2. 读 `loop.py` 顶部的 **Trust boundaries** 段 —— 这是整个设计的心脏。
3. 想改 loop 之前,先挑一个不变量改坏、看哪个测试红,最快摸清哪些地方不能碰:
   - `test_verifier_cannot_mutate_the_authoritative_candidate`
   - `test_dangling_candidate_artifact_is_rejected_before_event`
   - `test_returned_result_is_an_independent_snapshot`

### 必须先懂的 5 件事
1. **共享契约是权威** —— Candidate/Report/VerifierResult/TrajectoryEvent/Package 全来自
   `alphaapollo.schema`;reasoning 只拥有 policy,不造第二套。
2. **GT 隔离是投影 + 数据流规则** —— gold 只在 loop 外 `score_answer`/`check_aime_answer`;
   `ProblemView` 结构性无 gold。
3. **认证比"报告说 PASS"严格得多** —— 打包要 is_solve + 聚合 PASS + 至少一个 trust≥2 + witness +
   fp_risk==0,且 witness 从 store 解析。
4. **轮次/事件顺序 = 审计模型** —— round 0 propose,之后 revise;每 candidate 唯一 id 指向上一个;
   事件序 ProblemUnderstood → (HypothesisCreated → VerifierPassed/Failed)* → 可选 SolutionPackaged。
5. **信任边界** —— solver/verifier 不可信(深拷贝防死 + resolve 所有外部 ref);recorder 可信
   (不防恶意 recorder,已在 `loop.py` docstring 写明)。

### 扩展 loop 的入口
- 新 solver/verifier 行为 → 走 `protocols.py`,别教 loop 认具体后端。
- 终止/修订策略 → `run` 周围的小 helper,每个生命周期转移配有序事件测试。
- packaging/证据 → `_package`;别把 loop 变成组件注册表。
- 新持久跨模块字段 → 走 #134 additive schema review,不在 reasoning 自造。

## 现状 / deferred

已完成:loop + session + solver + eval,CPU 测试全绿,GT 结构隔离,FP=0 结构门 + 基准级 fail-closed。

未做 / 故意延后:工具版 solver/verifier(等 sandbox #102/#108)· 平面③ generation 接线(归 Learning)·
多分支 / 预算 / checkpoint / UI · 真正能盖章的 verifier(#125,Shiyang)。认证那一环等 verifier 产真 witness
才触发;当前管线完整、对 gold 打分。
