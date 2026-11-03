# 四工程连续重构与 Mac mini 验证计划

编制日期：2026-11-03（Asia/Hong_Kong）。状态：实施中，正在建立合并后运行基线；代码迁移与各阶段验收尚未完成。

依据：[协调 issue #626](https://github.com/tmlr-group/AlphaApollo/issues/626)、[已合并 RFC #627](https://github.com/tmlr-group/AlphaApollo/pull/627)、[本地边界 RFC](alpha-system-boundaries.md)、当前三个工程的源代码、测试、包元数据与近期合并记录。本文补充执行次序与验收方法，不取代 RFC，也不把 Proposed 文档的合并解释成全部接口已获准破坏性变更。

## 当前进度

最后更新：2026-11-03（Asia/Hong_Kong）。**正式重构已完成 0/12 步；P0 正在执行。** 正在隔离工作目录准备开发环境并验证合并后基线；各仓实际检查分别记录，Apollo 详情见 [执行记录](alpha-system-refactor-apollo-progress.md)。源码审计和计划复核不等同于运行测试通过。

| 序号 | 批次 | 工作 | 当前状态 |
| --- | --- | --- | --- |
| 1/12 | P0 | 合并后基线、环境与必要缺陷修复 | 进行中：隔离环境与运行基线 |
| 2/12 | P1 | Core 最小包与两个真实消费者 | 待开始 |
| 3/12 | P2 | 公共 API、输入隔离与进程生命周期 | 待开始 |
| 4/12 | P3 | AIME 完整评测切片迁 Diana | 待开始 |
| 5/12 | P4 | 统一 Hebe namespace 与来源验证 | 待开始 |
| 6/12 | P5 | Hebe evaluator / measurement 迁 Diana | 待开始 |
| 7/12 | P6 | 共享执行、工具、环境、内存机制迁 Core | 待开始 |
| 8/12 | P7 | 其余存量 benchmark / dataset 迁移 | 待开始 |
| 9/12 | P8 | 现有 CLI / GUI 迁 Core 交互包 | 待开始 |
| 10/12 | P9 | 训练算法与通用运行时分层 | 待开始 |
| 11/12 | P10 | 本地改进、实际加载及失败恢复闭环 | 待开始 |
| 12/12 | P11 | 最终组合回归、兼容登记与交付 | 待开始 |

执行期间在步骤启动、完成、测试失败或出现阻塞时更新此表，并在对话中报告“当前步骤 / 正在做什么 / 已验证结果 / 下一项”。长步骤继续显示子任务与测试结果；并行步骤分别列出。P8a/P8b 属于 P8 的子任务，不增加主步骤数量。完成计数是验收通过的步骤数，不按步骤等权推算时间百分比；部分通过、跳过和缺少平台验证均不记为整步完成。

此表在执行本任务时维护，不代表已启动后台运行或自动监控。

## 1. 执行结论与完成范围

建议把这次工作作为一个持续推进的重构项目，按“建立合并后基线 → 最小 Core 发布链 → 公共 API 和输入隔离 → 单一 Hebe 来源 → 评测归属迁移 → 共享机制与交互层迁移 → 训练分层 → 完整组合验收”连续执行。每个批次都有可恢复的代码组合和证据；后续批次不必等全部无关问题关闭。

**整个存量重构的完成标准**是：当前已有能力迁到正确 owner，消费者、资源、配置、历史数据读取和测试一起迁移；四仓可独立安装；Mac 支持范围完成真实验证；原来需要 Linux/CUDA/模拟器的路径保留独立验收记录。不能用“文件已搬完”或“Mac 单测通过”代替完整兼容结论。

建立三个明确里程碑，防止中途缩小范围而仍声称全部完成：

| 里程碑 | 交付范围 | 可以作出的结论 |
| --- | --- | --- |
| M1：四仓基础主链 | Core 独立包、Diana 与 Apollo 两个真实消费者、AIME 迁移、唯一 Hebe namespace、一个本地非训练改进闭环、一个 Core 交互入口 | 选定基础切片在该 Mac 配置可用；这是 RFC 11 月 13 日优先范围 |
| M2：存量职责迁移 | 清单内全部已有 benchmark/dataset/evaluator、共享机制、现有用户 CLI/GUI、已有训练方法完成 owner/caller/resource/test 迁移 | 存量代码结构迁移完成；必须附每个可选后端的实际支持状态 |
| M3：平台完整验收 | M2 所影响的 Linux/CUDA/分布式/真实模拟器路径在对应主机完成必要验证 | 才能声称这些原生后端也通过本次重构验收 |

M1 后继续执行 M2，不把 AIME pilot 当成所有 benchmark 已完成。M3 中本机不能执行的检查保持未完成，不能记为通过。新建完整 TUI、全面科学置信度校准、Diana/Core/Hebe 自改进、高可用多 GPU serving、所有算法的 Mac 移植是 RFC 的后续能力建设，与存量迁移分别追踪。Mac SFT/LoRA 可以接在主链之后，单独验收。

## 2. 本次已经确认的事实

### 2.1 代码与机器基线

| 项目 | 本次观察 |
| --- | --- |
| Apollo | `a7697092b32cbdef519597c76f1edda128c7b99e`，main；只有未跟踪 `.pnpm-store/`，保持原样 |
| Diana | `64e1ff754ed98e3319ec4bf6c29b2d96bcf7753c`，main，干净 |
| Hebe | `e5bfc10ad66b72535bfcb5d56618d2c4e3526f9f`，main，干净 |
| Core | 仓库已存在，main 尚无提交、无产品文件 |
| Hebe → Diana | gitlink/pin 均指向上述 Diana SHA；本机子模块尚未初始化 |
| verl | Apollo 和 Hebe 当前均固定 `1876b06d0a3e4e71e06230be10af14492ca8a75b`；尚未初始化 |
| 机器 | Mac mini，Apple M4，10 核（4P+6E），16 GB，arm64，macOS 26.5.2 |
| 磁盘 | 本次观察约 109 GiB 可用；执行时重新测量 |
| 默认 Python | Homebrew 3.14.6；该解释器没有安装四个工程，不能作为已就绪开发环境 |
| 可用辅助运行时 | 桌面应用随附 Python 3.12.14、Node 24.22.1；Node 未在当前 shell 的普通 PATH 中 |
| 其他工具 | Git、clang、Docker CLI、`/usr/bin/sandbox-exec` 存在；开工前复核 `docker info` 成功，daemon 版本 29.6.1；所需镜像及具体 harness 运行仍未验证；uv/cmake 未在 PATH 中 |
| 模型缓存 | 存在 llama.cpp b11960 目录、Qwen2.5 0.5B Q4_K_M 与 Qwen3 4B Q4_K_M 文件；本次未重新算 hash、启动或推理 |
| 模型端口 | 本次 doctor 在 8080/8000/11434 未连接成功；不能据此断言机器没有其他服务 |
| 联合兼容 | `docs/development/compatibility.md` 明确尚无联合验证组合 |

本次实际执行了 Git 状态/历史/子模块查询、硬件和工具探测、stdlib doctor、关键源码阅读和静态检查。Apollo 的 1,097 个已跟踪 Python 源码/测试文件 AST 可解析；Diana/Hebe 审计范围内的 Python AST 也可解析。这不等于逐行覆盖全部代码或验证运行行为。**没有执行 pytest、构建 wheel、浏览器产品验收或真实模型测试。** doctor 的 Apollo/Hebe import-origin 条件因未安装而不满足；硬件探针部分返回 null，机器型号与内存来自另一次系统信息读取。

### 2.2 不能照抄旧文档的地方

1. [Diana #124](https://github.com/tmlr-group/AlphaDiana/issues/124) 在 Chrome 实查已于 11 月 3 日关闭为 **not planned**，不是实现完成。其 AIME/Apollo 技术方案可复用；新执行记录引用它并注明状态，不自行重开、不把它列为已交付前置项。
2. RFC 9.1 中 Hebe 仍用旧 verl pin 的叙述是历史快照；当前两仓 pin 已相同。重构中保持现有 pin，不顺手升级。
3. Mac 文档中的旧分支、旧 main SHA 和历史测试数字不代表今天的整合版本；尤其 `mac-daily-workbench.md` 明确保留部分验收缺口。
4. 最近 Apollo #605、#620、#622、#640、#645，Diana Pi 超时/context 修复、dashboard/VLA 合并，以及 Hebe #55–#63 的 history/Pi/EvoX 修改，需要按当前组合重测。尚未静态证实这些合并引入特定运行时缺陷。

## 3. 决定执行顺序的具体风险

以下区分“已确认结构/接口差异”和“需要运行验证的后果”；它们不是对当前 main 全部失败的断言。

| 风险及源码证据 | 执行安排与验收 |
| --- | --- |
| Apollo `pyproject.toml:205` 同时打包 `alphaapollo*`、`alphahebe*`；`scripts/check_package.py:25` 还要求二者同属 Apollo distribution | 取消内嵌发行前先适配真实调用、修改 package/doctor/wheel 检查；两种安装顺序均只能有一个 Hebe owner |
| 内嵌 Hebe 49 个 Python 文件中 34 个相同、15 个不同；独立 `run_prompt_search` 要求 `optimizer_resolver`，Apollo `applications/optimization/adapters/prompt.py:104` 未传 | 先做真实 caller → standalone runner → registry 测试；现有 mock runner 测试会掩盖断裂，不足以作为切换依据 |
| Hebe `integrations/diana/provenance.py:59` 要求实际导入来自精确 pin 的干净 Git 源；wheel 不被接受 | 增加明确的开发源快照与不可变 wheel 身份协议，保留错源/漂移拒绝；不通过删除 guard 或路径注入解决 |
| Diana `BenchmarkTask` 含 ground_truth；`benchmarks/base.py:110` 默认 public_task 原样返回 | Apollo adapter 必须按 allowlist 构造公开输入；检查 prompt、metadata、附件、文件挂载、日志和工具上下文均不含保护数据 |
| Apollo AIME 和 Diana AIME 的 ID 优先级、revision 绑定、gold 校验和 scorer 不同 | 冻结数据与保存输出；在 Diana 内保留有明确版本的迁移协议，禁止用现有 numeric 悄悄替换 integer_answer |
| Diana 与 Hebe 都注册 `evox_native`；Diana registry 静默覆盖 | 基线记录实际 class/module/digest；切换后只保留 Diana 实现，测试导入顺序不再决定 evaluator |
| Apollo `workflows/data.py:40` eager import grader/prepared loader；`config.py:58` 引入 BioGradingConfig | 先分纯执行与可选评测/数据入口，再迁评测，否则 Apollo 基础推理会被迫依赖 Diana |
| Apollo `workflows/selection.py:22` 使用无 gold 的答案提取/等价比较进行在线投票 | 正式 scorer 迁 Diana，在线推理原语保留/按真实复用抽 Core；不能整包移走 grader |
| `workbench/recovery.py:72` 对整个 Apollo 代码/资产及相对路径散列，绑定 package origin | 从首次 Core 接入就记录所有实际执行包；先升级 reader/身份协议，再迁 writer；历史聊天可读不等于可自动续跑 |
| GUI worker/资源路径写死 Apollo，服务调用私有 runtime/recovery API | 先提取 backend 公共操作 API；展示、静态资产和客户端迁 Core，权限/运行数据/恢复权威留 Apollo |
| Hebe `ModelTrainingRequest` 只支持 sft/grpo 且强制 SamplingPlan；verl jobs 强制 GPU/evaluation envelope | 先按方法拆 inputs 与 optional ports；DPO/pretraining/offline SFT 不伪造 RL sampling，不把整套 request 搬 Core |
| Darwin RLIMIT_AS 不可作为可用硬内存限制；Diana native runtime 与 Apollo approved-Python 隔离模型不同 | 各自保留隔离强度和 cleanup；资源 profile 如实区分硬限制、监测、主动终止，禁止为了复用降低隔离 |
| Diana Pi/DeepSeek `runtime=process` 的 lease 直接读 `/proc/<pid>/stat`，cleanup 扫 `/proc`；相关测试整文件 Linux-only skip | 这是 Mac 原生对照运行的已确认平台阻断；先实现 Darwin 进程身份/后代清理并验收，或单独验证可用的容器路径 |

证据还包括 `AlphaHebe-dev/tests/integrations/diana/test_safety.py`、`test_measurement_contracts.py`、`AlphaDiana-dev/tests/engine/test_native_program.py`、Apollo `tests/workbench/`。实施时从这些现有测试扩展消费者验证，不另造第二套执行/评测框架。

## 4. 本机环境与资源安排

建立独立的 baseline、开发和 clean-wheel 环境。环境数量可以多，执行负载保持有界；不要把所有 extras 塞入一个环境。

| 环境 | 用途 | 初始配置 |
| --- | --- | --- |
| Apollo CPU | 合并后与迁移后全非 Learning 回归 | 保留仓库 Python 3.10/3.13 矩阵；`dev,bio`、`build>=1.2,<2` + 精确 pin 的 VLA harness；两版本顺序运行 |
| Diana local | API/结果/analysis/dashboard、AIME、native EvoX | Python 3.12；`analysis,evox-native,dashboard` + pytest/build；不默认安装 `all`/ROCK |
| Hebe core | 无 Diana/GPU 的独立基础测试 | Python 3.12 + `dev`；最终补原 3.10/3.13 矩阵 |
| Hebe integration | 精确 Diana、Pi、native 与方法适配 | 与 Hebe core 分离；记录 Node/Pi SDK/pnpm 精确版本 |
| Core base | 独立安装/机制/契约 | Python 3.12；不装 Apollo/Diana/Hebe/交互包/Torch；最终验证 3.10/3.13 |
| 四仓 integration | namespace 切换后的真实公共 API 组合 | Python 3.12 起步；必须先解决 Hebe 双发行与 provenance，依赖冲突则采用显式 worker 环境 |
| CPU training contracts | 可安装的纯 CPU 数值及进程/产物合约 | 独立 Python 3.12；不假设 Triton/FlashAttention/完整 verl 可在 Mac 安装 |
| GUI 与 clean wheels | UI fixture、真实浏览器、来源树外验证 | Node 24；Apollo 使用其 pnpm lock，Diana 使用 npm lock，不顺手统一前端工具链 |

辅助运行时可以用于创建新 venv，不能在桌面应用自带 Python 环境中直接安装项目依赖。先确认 3.10/3.13 是否已有可用原生解释器，否则为测试单独准备。记录实际版本；Node 24.22.1 与 Hebe CI 24.19.0 的差异要可追踪，不把不同环境结果当同一次测试。

前端预检明确使 Node 24 在本任务子进程 PATH 中可见，准备 Apollo 的 `pnpm@11.25.0`，Hebe 的 Pi 检查按其 CI 使用 `pnpm@11.19.0`；不要全局互相覆盖。Apollo Playwright 配置指定 `channel: "chrome"`，应验证本机 Chrome 可被该测试进程启动，安装普通 Chromium 不自动满足此配置。所有项目依赖装进独立环境，工具缓存与桌面应用运行时分离。

初始资源调度建议（均为待实测校准的预算）：

- 同时最多一个模型服务、一个重候选 worker；执行、评测、训练和 GUI 构建顺序安排。普通轻量测试最多两个进程，原生隔离/端口/生命周期测试串行。
- 为系统、Chrome 和其他应用预留约 4 GiB；每次重任务前按实际可用内存/pressure 检查。单个进程 RSS 不是全部统一内存消耗。
- 优先复用已有 0.5B 模型做链路测试、4B 模型做声明范围内的工具/交互验收；先按现有 manifest 核验 hash、后端 build、模板、context 和 decoding。0.5B 不能承担数学质量或可靠工具调用的证明。
- 初始并发 1、服务 CPU threads 4；context 使用已有测量 profile，不自动增大。不将模型、GUI、候选程序三份大内存负载同时拉满。
- 预留约 25–50 GiB 给 venv/wheel/cache/临时证据，保留约 30 GiB 磁盘余量；不足时暂停新重任务。只清理本任务明确可重建产物，不删除用户聊天、数据或其他任务缓存。
- 先用固定小规模 workload 测耗时/峰值。普通测试 15–30 分钟、native/组合检查 30–90 分钟仅是初始调度窗口，超时要诊断，不自动降低超时阈值或把未完成标成通过。
- 设置 task-owned PID/端口/目录记录。只终止本任务创建并确认拥有的进程；占用端口改用空闲端口，不能杀掉其他模型服务。
- 模型下载、可选联网工具和远端执行分别记录；基础本地链路不静默使用付费 provider。

## 5. 持续执行的批次与门禁

批次编号用于执行台账，B0–B6 映射沿用 RFC；它们不是要求按全局阶段等待。

### P0：冻结合并后组合并修复必要基线问题（B0）

1. 记录完整 SHAs、工作树状态、submodule gitlinks、资源/schema/配置 digest、解释器、依赖解析和 wheel 来源。保留已有未跟踪目录。
2. 为比较创建独立只读基线快照/checkout；工作在隔离开发目录中进行。Core 无首提交，先建立可安装的最小项目后才能按普通 worktree 管理，不能对无 HEAD 仓库直接套通用脚本。
3. 检查冲突标记、导入/注册、package-data、CLI 参数与最近合并交界。重点 Apollo #605/#640 共改 `workflows/_resources/runtime.py` 并被 #645 消费；Diana/Hebe 的 Pi `timeout=None`、预算/context 配置必须一起测。
4. 运行第 8 节的基线命令。每个失败归类为环境未就绪、已有缺陷、待归因；保存失败用例与可复现命令。原生测试的权限/OS 不支持是明确缺口，不能通过改 skip 伪造绿灯。
5. 对阻断被迁模块的缺陷先做独立修复与回归，再建立可用组合 C0。与当前切片无关的已知失败单独记录，不要求整个历史 backlog 清空。
6. 冻结旧记录样本：AIME public/private、valid/incorrect/invalid/failed/unknown usage；聊天/恢复、模型 manifest；Hebe artifacts/CAS/lineage/replay；训练 wire v1/v2 和 DPO cache v3。

对疑似合并回归，使用同一解释器/依赖/fixture，在独立 checkout 对当前 main 与相关 merge parent 复现；必要时限定到相关提交范围二分定位。失败台账记录“首次失败 SHA、当前复现、影响调用方、是否迁移前已存在、修复 commit、回归测试”，不能仅根据旧 PR 的绿灯判定归因。缺陷修复与物理迁移分别提交；受影响正确性问题未解决时，暂停该切片并继续无依赖的工作。

**退出：**测试收集成功；被迁路径没有未解释失败；已知缺口有范围和复现；baseline manifest 可重建。这里尚不能写“全系统正常”。

### P1：Core 最小包、依赖规则和第一个真实双消费者（B4）

- 创建 `src/alphacore`、`pyproject.toml`、独立 tests、基础 CI、license/provenance、兼容组合格式。基础保持 Python >=3.10，不预建整棵空架构目录。
- 第一切片建议采用流式 `file_sha256`：Apollo `common/generation/local.py:189` 与 Diana `harness/pi/harbor_results.py:232` 均按 1 MiB 分块哈希，有现成生产消费者。迁入 Core 的 neutral storage/identity API；先替换 Diana，再替换 Apollo 模型/产物校验。
- 保留调用方既有异常、权限和文件处理语义；不顺带修改 canonical JSON、tree digest、symlink 策略或历史 schema。必要的旧公共路径只薄转发。
- 从第一次运行开始把 Core revision、有效代码/资源 digest 和实际 import origin 纳入执行身份，不能等最后再补。

**退出：**Core 自己的 wheel/测试无业务依赖；Diana 评测 artifact 与 Apollo 模型/文件校验真实调用 Core，结果相同；三个 wheel 可在来源树外组合运行。这个小切片验证发布链，不代表整个基础设施抽取完成。

### P2：生命周期与公开输入/证据 API（B1/B4）

- 对比 Apollo `common/execution/process_group.py` 与 Diana `harness/_internal/native_process.py` 等真实消费者，抽取共同的 owned process/TERM/KILL/wait 原语；Linux `/proc` 身份、Darwin EPERM/reap 处理、业务 teardown 策略分别保留。
- 先补 Diana process 模式的 Darwin 能力：当前 `native_process.py:44,99,124,167` 无条件使用 Linux lease/`/proc`，`tests/harness/test_native_process.py:19` 在 Mac 跳过。明确实现并测试 PID 创建身份、所有权、leader 退出后的 detached child、TERM/KILL、取消/重启 cleanup 和 PID 复用拒绝；不能仅把 `/proc` 检查删掉。可选容器替代必须另验 Podman machine/arm64 镜像/实际 harness，不能从 Docker CLI 存在推断可用。
- Diana `engine/native_runtime` 可作为后续 Core sandbox 切片，随 worker/C guard/resources/tests 一起迁。它不能直接替换 Apollo approved-Python：后者当前有 Docker network/read-only/资源限制，不是同等接口。
- Apollo 暴露最小纯执行入口，基于现有 `run_workflow`、records、persistence，不另建 runner。提供 task/status/events/cancel/可支持的恢复/authorized export 与 target identity。
- Diana 新增 optional Apollo subject adapter：只传 task ID、problem 和允许的公开附件；Diana 持有 gold、正式 protocol 与 score。用 sentinel secret 测 JSON、prompt、日志、工具、工作目录/文件挂载；仅 DTO 去字段不算隔离验收。
- Diana 普通宿主 process 模式仅适用于可信公开任务。独立 cwd/HOME 和过滤 env 不限制同用户文件访问，Darwin cleanup 修好也不自动成为保护边界。涉及 gold/holdout/promotion 的 profile 必须另过 OS/容器实际拒绝读取 canary 的门禁，不能用一次正常运行没有泄漏代替访问隔离证据。
- 输出转换保留 solver/verifier roles、branch/iteration/tool-call ID、所有实际调用的 usage、partial evidence、finish reason；未知值保留未知。归档成功后才清理临时路径，禁止 role/text 相同导致两个不同工具调用被合并。

**退出：**API 和真实 adapter 在 fake model 下跑完整业务引擎；cancel、timeout、partial output、重复投递、restart、cleanup 都有观察结果；Diana base 不安装 Apollo 仍能运行原有 harness。

### P3：AIME 完整切片归 Diana（B2）

以 #124 历史方案为参考，在本轮执行台账创建对应工作单，不依赖其已关闭状态。

1. 将 Apollo AIME 的 source revision/local digest、public/private preparation、manifest、正式 scorer、protocol/repeats/report 与相关 config/test/caller 一起迁入 Diana；Apollo 保留 solver recipe、在线验证、运行数据。
2. 列明两个现有协议差异：Apollo ID 优先 `id → problem_idx`，Diana 优先相反；Apollo gold 限定 `[0,999]` 整数；Diana loader 未传固定 revision；Apollo `integer_answer` 与 Diana 现有 AIME 配方显式使用的 `numeric` 不同。
3. 迁移时保留 Apollo 原规则的版本身份，同时保留 Diana 已有 numeric 配方。一个 owner 可以提供不同明确协议；评分规则统一另做变更，不夹进搬迁。
4. golden corpus 包含 `204`、`0204`、`204.0`、`+204`、`204.00001`、分数/百分比/单位、多 boxed/think/answer block、JSON、空/不合法/超长数字，及正确、错误、不可评分、执行失败、缺失 usage/重复样本等记录。比对分数、状态、分母、coverage、ID、resume 完成性。
5. 固定 3 个 AIME task ID、数据 fingerprint、模型/预算/工具、每题每系统 1 次、evaluation retry 关闭。P2 的 Mac process/容器门禁通过后，先 Apollo + Pi 跑真实本地服务，记录全部失败/错误答案；之后接 DeepSeek harness 的兼容本地 endpoint 路径。若该平台门禁未通过，可先验证 Apollo 与 Diana DirectLLM，但不能据此标记 Pi/DeepSeek 对照完成，不自动换云。
6. 单独工具题要求实际执行 Python 计算 `sum(range(1,11))` 并留 trace；模型直接回答 55 不算工具链通过。scoring replay 不得重新调用 solver。

**退出：**选定 AIME 全生命周期由 Diana 负责，固定证据 parity 通过，真实运行可重开分析/重评分，恢复无重复最终样本；旧入口已切消费者或明确薄转发。三题结果不用于宣称系统排名。

### P4：唯一 Hebe namespace 与来源验证切换（B0/B5）

- 对 15 个不同内嵌文件逐项做 API/行为对照，采用 standalone 的修复和新能力；不以旧源码覆盖 standalone。
- Apollo prompt adapter 注入实际 optimizer resolver，collector 支持并真正执行 `timeout_s`；保留完整 workflow trial、role 限制、stale patch 拒绝、独立 promotion preflight、candidate-local 输出与错误传播。
- 对 prompt/workflow record 版本、ArtifactVersion 新字段、lineage/codec/mutation 明确 old reader/new writer。不要把 schema 合法升级错误地要求为全字节不变，也不要批量重写历史 artifact。
- 为 Hebe provenance 提供两类明确模式：开发模式记录 dirty/source/resource identity，不可据此声称正式 promotion；验证/发布模式使用冻结源码或 wheel manifest 并拒绝漂移。普通 wheel 无 `.git` 也必须能通过预先定义的不可变身份检查。
- 同批修改 Apollo package discovery、optimizer 可选依赖、doctor、check_package、check_wheel、启动器与文档；验证后删除内嵌发行及重复实现。未发布内部路径可协调原子切换；确有外部消费者的公共入口保留显式迁移期。

**退出：**Apollo→Hebe 和 Hebe→Apollo 两种安装顺序均无文件覆盖；`alphahebe` 只有一个 distribution owner；Apollo-only 不装 Hebe/Diana 可推理。集成测试使用真实 runner/registry/controller/collector，只替换模型，不 mock 跨仓接缝。

### P5：Hebe 评测与 measurement 迁 Diana（B3）

- 优先解决 `evox_native` 双注册，保留 Diana 的正式 benchmark/scorer，Hebe 改用公共 provider；验证 registry class/module/source digest 与导入顺序无关。
- 分批迁 `integrations/diana/measurement` 中 dataset/calibration/scorer/evaluation/runtime/保护规则；Hebe 留 candidate binding、authorized observation projection 和 search/promotion。
- 保留 HLE-Verified 与 HLE 的区别、reference-free 与现有 llm_judge 的区别；它们不是名字类似即可合并的同一规则。
- 固定输入对比旧新报告、score/invalid/coverage/cost/calibration、secret redaction、feedback access；不把 judge 失败当候选零分。

**退出：**Hebe 改进仍用同一受保护评测标准；所有已切 benchmark 只有一个权威实现；independent holdout 不进入优化输入；旧 replay/history 可读并校验身份。

### P6：按消费者继续抽取共享机制（B4）

按以下顺序实施，每项为独立切片：

1. 中立 identity/content refs/原子文件 IO/CAS primitives；Hebe campaign schema、lineage、promotion 权威仍归 Hebe。
2. Generation request/response/provider 与真实使用的 client；保留原 token、mask、logprob、batch 顺序、usage 未知、参数省略与 retry/timeout 语义，不把文本伪造成可训练 token 数据。
3. ToolSpec/registry/schema/dispatch/timeouts/cancel 与通用文件/HTTP/MCP 等实现；业务 grants、任务绑定、受保护 scorer、mutation policy 留各 owner。
4. Sandbox/session/pool/reset/close 与可复用 robotics adapter；保持资源创建者关闭资源、borrowed client 不被消费者销毁，测试线程/进程约束和任务间状态泄漏。
5. 有实际共用的 workflow step/concurrency/checkpoint 原语；Apollo WorkflowConfig 与求解策略、Diana evaluation scheduling、Hebe campaign scheduling 不合并成万能 DSL/Runner。
6. Scoped memory/storage/retrieval/lifecycle；Apollo 会话/项目记忆、Diana 评测上下文、Hebe 历史分别命名空间、ACL、retention。保留 #611 的 memory/context 目标，不移动实际私有数据到 Core。

**退出：**每项都有独立 Core fixture、至少一个实际消费者切换及适用的第二消费者证据；该项目最终共享边界有明确复用，旧实现已处置。禁止只把目录复制到 Core、原调用仍执行旧版本。

### P7：覆盖其余全部存量 benchmark/dataset（B3）

每行都是独立可验收批次，允许与 P6/P8 并行开发；数据源、协议、配置、入口、测试与资源必须一起处理。

| 批次 | 存量内容 | 迁移要求 |
| --- | --- | --- |
| prepared/custom | Apollo prepared core/io/csv/custom 与 Diana custom | 保留 public/private manifest、source revision、授权用途、loader API；Diana dataset 能独立使用而不启动 evaluator |
| Hebe bench | EvoX native/problems、circle-packing-container、HLE-Verified、ALE-Bench | 复用已有 Diana EvoX；candidate/source submission 与 promotion 适配留 Hebe |
| 数学/程序 | ALE-Bench、AlgoTune、HorizonMath、正式 circle-packing 度量 | Diana 现有 mesh/routing 不替代这些家族；公开 checker/求解搜索仍在 Apollo/共享工具层 |
| Deep Search | BrowseComp、BrowseComp-ZH、GAIA、xbench-ds | loader/benchmark config 迁 Diana；保持官方 scorer 尚未接入的真实状态 |
| Deep Research | DeepResearch-Bench、DeepResearchGym、DeepConsult | 同上；`grader_not_integrated` 不得在迁移后变成假成功 |
| Robotics | LIBERO/LIBERO-Pro、RoboCasa、RoboDojo、VLABench、CALVIN 的已有部分 | 对已有 Diana LIBERO-Pro/RoboCasa 合并 protocol 身份；任务/episode/seed/reset/horizon/retry/分母逐项比较；preparer 不代表 evaluator 已实现 |
| Bio | Gene Discovery/Replogle/PerturbHD、Drug Perturbation 的已有数据/正式评分生命周期 | source registry、split、protected labels、freeze、evaluator image/配置一起迁；STATE 执行与工具按业务/机制拆分 |

同时回归 Diana 原有 12 个注册键：`aime`、`gpqa_diamond`、`hle`、`imo_answerbench`、`mmmu_pro`、`swe_bench`、`terminal_bench2`、`math_optimization`、`evox_native`、`liberopro`、`robocasa`、`custom`。Apollo/Pi/DeepSeek 之外的原有 harness 不能因懒加载/包装变化失效。

**退出：**清单每项写明“迁移并验证 / 保留但未在本机验收 / 原本未实现”，不存在未解释的 owner/caller；未完成项不允许隐藏在“全部 benchmark 已迁移”的结论里。

### P8：现有 CLI/GUI 按操作迁 Core（B4）

建议先迁范围小的 `Run` CLI operation，随后迁现有 workbench 的同一 Run operation 验证复用；如 GUI 公共 API 先成熟，可交换顺序，不构成架构变化。

拆成 P8a（M1）：一个最小 Run 交互入口及其 public provider；P8b（M2）：其余现有 CLI/GUI、第二界面复用与完整资源/历史兼容。P8a 显式进入基础主链，不能在尚无 Core 交互入口时宣称 M1 完成。

- Core foundation 与 `apps/cli`、`apps/gui`、未来 `apps/tui` 分别打包。各 backend 安装不依赖这些应用；帮助/初始导航不加载所有 backend。
- Apollo `workbench` 混合代码先拆：chat/session/task/recovery/permission/目标加载 API 留 Apollo；forms/navigation/rendering/assets/provider composition 迁 Core。通用模型进程生命周期可在有清晰接口后迁 Core 机制。
- Diana `dashboard/frontend`/CLI 表达迁 Core；`job_manager` 的执行、取消、持久化权威提为 Diana 公共 provider，不能把整个 backend 当页面搬走。
- Hebe 用户 CLI/parser/rendering 迁 Core；private worker/container entrypoint 仍随业务或机制包部署。不要把全部 `__main__.py` 都当用户界面。
- 复用 Apollo 原生 JS 页面与 Diana React 页面；不顺便进行全前端框架重写。`packages/client/ui` 只抽出两个实际界面已经证明相同的部分。
- 迁移硬编码 worker module、资源路径、package-data、schema exporter、launcher 和前端测试路径。新 checkpoint 使用多组件 identity；旧聊天按已有显式“Use current setup”语义重新绑定，不自动重放写操作。
- 现有用户状态保留原目录或做明确、可校验的复制迁移；保留旧 request 路径作为历史证据。浏览器 origin 改变会影响 localStorage，必须明确处理 drafts/preferences。关闭窗口、断线、停止后台服务、取消任务分别定义。

**退出：**Run/Evaluate/Improve/已有固定 job 的存量界面映射无遗漏；缺 provider、错版本、SSE reconnect、Stop、授权批准/拒绝、恢复/旧数据、静态资源在 clean wheels 中通过。TUI 新能力增量建设，不伪称已有完整 TUI。

### P9：所有已有训练方法归 Hebe，通用运行时归 Core（B5）

先做固定 job，再接 campaign；两者复用同一 Hebe 算法 provider、语义和 receipt，可以有不同 scheduling/recovery runner。

| 方法 | Hebe 保留 | Core/可选 adapter 可接收 | 关键验收 |
| --- | --- | --- | --- |
| SFT | supervision/target-token masks、准入、默认配置、目标层策略 | device/update/checkpoint/通用参数 adapter | 固定输入 loss/grad/实际参数变化、mask、save/reload |
| DPO | chosen/rejected 配对、reference、beta/reduction/cache 兼容规则 | requested logprob 计算、tensor transport、执行/保存 | pair 同 microbatch、reference cache v3、真实 update 和下游 reload |
| PPO/GRPO | objective/advantage/group/clip/KL/调度规则 | 通用更新、rollout transport、publication | 完整组、mask/logprob、固定 tensor 数值比较；真实后端至少两轮新权重采样/更新 |
| Pretraining | causal/masked 等 objective、mask、方法编排 | Megatron 通用 adapter、IO/checkpoint/conversion | update/resume、dtype/buffer/架构身份、声明的 checkpoint handoff |

- 保留已有 Hebe `integrations/verl`、`integrations/megatron` 和 search ports；`algorithms/` 是责任/API 整理，不再复制一套 trainer。
- 逐项登记仍在 Apollo 的 learning caller、`main_on_policy_hf.py`、`hf_task_runner.py`、`hf_rollout_worker.py`、HF rollout/权重传输、自定义架构准入、reward shaping、配置和 tests 的目标位置。Hebe 当前 learning-migration 文档明确 HF-only 路径尚待迁移、CausalMLP export 不能直接进入已有 verified loader；未有等价路径前不得整删 `alphaapollo.learning`，也不能放宽 checkpoint/architecture 校验伪装兼容。
- Core 不解析 `sft/dpo/grpo` 决定损失；Core 可选 `alphacore_verl` 不另写 `alphacore/__init__.py`，不 bundle 上游训练框架。
- 离线输入来自授权 manifest；offline SFT/DPO/pretraining 不强制加载 Diana evaluator、RL sampling 或 adaptive controller。需要 Diana sampling 的路径保留原受控采样与 attestation。
- rollout wire 保留既有 v1/v2 reader、明确 v2 writer；DPO reference cache v3 是另一份版本契约。增加字段可能改变 asdict digest，必须审计。
- CPU 可跑的数值测试使用 tiny 真模型/真 backward/update，并预先固定 tolerance；无法加载原生 backend 时只能报告所测子层。

**退出分层：**结构/契约、CPU 数值、原生 backend 三份结果分开。Mac 无法证明 CUDA/FlashAttention/Triton/分布式 verl/Megatron 成功，所影响原后端保留 M3 门禁。Mac SFT/LoRA 作为可选下一批：真实参数更新、取消/恢复、保存、Apollo 实际加载相同权重/adapter/tokenizer/template、Diana held-out 对比全通过后才宣称支持。

### P10：本地非训练闭环与失败恢复（B5）

以冻结的小任务集和有限 candidate 数验证：Apollo baseline → Diana 开发反馈 → Hebe 生成 workflow/prompt/config 候选 → Diana 独立 holdout → Hebe 选择 → Apollo 显式 materialize/load → 下一次运行记录实际 loaded identity。

初始每次 campaign 最多 2–3 个候选、固定 wall/token/tool budget；预算在运行前冻结，改善不显著或失败可以保留 incumbent，这是合法结果。该小样本验证控制链，不声称统计显著提升。

验证两条路径：确定性 provider 下确实产生并加载已选候选；真实本地模型下如实保留改进/持平/回退结果和全部成本。注入超时、provider 断线、candidate invalid、judge failure、磁盘写失败、进程崩溃、重复 dispatch、取消后恢复，确认不会误 promotion、重复副作用或丢证据。

### P11：完整组合固化与收尾

- 所有发生变化的仓库跑相应全量回归与原 Python 矩阵；独立 fresh wheels、不同安装顺序、来源树外执行、资源读取、import owner、公共入口、旧产物 reader 全验证。
- 对所有 moved symbol/import/config/CLI/registry/resource 建迁移台账，查找遗留 import 与动态字符串；每个旧入口明确处置，没有两个权威 evaluator/trainer 或永久双 namespace。
- 复核四仓最终 SHA 与证据一致，若代码/资源改变只重跑受影响检查；禁止在测试时继续修改共享 editable Core。
- 兼容登记从 Apollo 有意迁往 Core 时保留转向链接和唯一权威；记录实际代码组合而非将来写登记本身的提交，避免自引用。
- 共用开发技能/引用从 Apollo 迁 Core 时保持七个入口名称、完整引用和各仓本地命令附录；不要修改 Diana 产品 runtime skills。
- 最终输出支持矩阵、命令/结果/skip、可复现 demo、升级/回退指南和未完成平台门禁。M1/M2 完成不自动关闭 #626 的其他产品目标。

## 6. 连续执行与并行协作方式

建议采用一个集成人负责的主队列，加最多三个独立工作单元：Core/契约、Diana/评测、Apollo-Hebe/消费者。共享 API 文件由单一 owner 写；并发代理使用各自工作目录，不能同时改同一个 checkout。

依赖主链：`P0 → P1 → P2/P4 → P3/P5/P8a → P10 → P11（阶段验收）`。P6 与 P7 按切片穿插，P8b 在公共 API 稳定后推进；P9 不阻塞非训练闭环，但仍是存量训练职责迁移的必做项。完整 M2 要收齐 P6/P7/P8b/P9，并再次执行 P11 的最终组合验收，不能只走主链就结束。

每一批固定采用：

1. 读取上一批 combination manifest、已知问题和当前候选状态。
2. 定义这一批唯一 owner、输入/输出、旧消费者、新消费者、兼容规则、实际测试。
3. 先做提供者兼容接口，完成测试，再切消费者；删除旧实现最后做。
4. 保存 focused tests、consumer contracts、适用 full suite、wheel/资源与真实行为证据；重任务串行。
5. 冻结候选，提交独立可回退的变更，更新组合 ID 与下一步。分支不是兼容矩阵，三个 main 也不能原子切换。
6. 一项失败只重试明确瞬态操作；同一确定性失败保留复现并修复，不能无限重试模型直到绿灯。

建议实现一个薄的本地执行台账/检查入口，复用现有测试命令，不再造工作流平台。该入口是**待实现项**，目前不存在通用 `make check-fast`。它应记录 `planned/running/passed/failed/blocked/not_run/unsupported`、命令、exit code、duration、candidate SHA/digest、环境、log 路径、resume 点，并在 SIGINT/崩溃后留下完整状态。

迁移清单每一行固定记录：原仓库/路径/符号、目标 owner/公共入口、静态与动态消费者、资源与配置、历史 reader、baseline case、候选测试、旧入口处置、回退组合、状态。只有调用方和独立安装证据都齐全才标记完成；这样在长会话或代理交接后仍能准确续做。

每个组合至少包含：四仓完整 SHA/dirty state、实际 import origin、submodule/source/wheel/resource hashes、Python/Node/lock、模型/数据/scorer/protocol、命令结果与 skipped 原因、已知问题、回退组合。不要把路径/模型名当成内容身份。

实施授权后可在范围内持续推进已确定批次，不需要每步重新问“是否继续”。需要停下处理的是具体未决定的破坏性 API/数据迁移、外部成本/主机访问、无法保证正确性的阻断，而不是普通实现选择。Apollo 实际 main 集成按 [DEVELOPMENT.md](../../DEVELOPMENT.md) 的 Class B 规则取得一次独立人工评审；其他仓库按各自实际采纳状态与服务器规则执行，不能假定政策已经同步。适用的人审要求来自仓库政策，不能以 AI 审查或超时取代。评审等待期间可继续独立的本地工作，不提前把它变成整个开发流程的暂停点。

## 7. 每一批必须满足的测试规则

| 验证层 | 观察结果 | 不能替代的验证 |
| --- | --- | --- |
| 静态/边界 | lint、schema、导入图、package metadata、无 Core→business/apps 反向依赖 | 不证明实际运行 |
| 单仓 contracts | 正常/失败/取消/cleanup、身份/序列化、不装可选依赖的 import | 不证明真实消费者接线 |
| 消费者集成 | 真 public API/runner/registry/provider/IO；仅外部模型可 fixture | 不能 mock 被迁接口后声称集成通过 |
| 固定证据差分 | 相同输入/保存输出、gold、protocol，比较 scores/status/counts/digests | 不用随机模型重跑证明 scorer 等价 |
| clean wheels | checkout 外 `python -I`、资源、entrypoint、来源和安装顺序 | editable 通过不代表发行正确 |
| 本机真实运行 | 本地模型、真实工具/权限、Seatbelt/声明的 Docker 路径、恢复/进程清理 | fixture 不证明模型能力或隔离实际生效 |
| 原生专用平台 | Linux namespace/seccomp、CUDA/分布式/模拟器真实 workload | Mac CPU/mock 不能替代 |

新旧实现并行只用于短期固定证据比较。并非所有 digest 都必须相等：历史数据指定的内容/协议身份要保持；实际代码迁移后的实现身份必须更新；新 schema 的新增字段按明确语义比较。

性能检查先在 C0 固定模型、输入、context、并发、工具预算、warmup/repeats。记录 cold/warm startup、任务成功/失败、latency、资源峰值、cleanup 后残留、完整成本。至少重复若干短任务；可预设 10%–15% 回退作为调查触发值，但是否通过须结合样本波动和明确预算，不宣称它是现有性能标准。不得减 horizon、丢失败任务或降低验证覆盖来制造加速。

## 8. 当前可用的命令附录

以下从相应仓库根目录执行，先完成该环境安装；列出命令不表示本次已运行。迁移后更新路径及其 owner，不能保留只覆盖旧实现的测试。

### Apollo：先合并交界，再完整 CPU

```bash
python -m pip check
python scripts/check_dev.py
python -m pytest -q -ra \
  tests/common/generation/test_openai_compatible.py \
  tests/common/generation/test_chat_stream.py \
  tests/common/generation/test_local_profile.py \
  tests/workflows/resources/test_composition_contract.py \
  tests/workflows/test_observation_budget.py \
  tests/workflows/test_web_tools.py \
  tests/workbench
ruff check alphaapollo requirements tests
ruff format --check alphaapollo requirements tests
python -m pytest -q -ra --ignore=tests/learning tests
python -m alphaapollo._schema_export
python -m compileall -q alphaapollo requirements tests
git diff --check
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend run check
pnpm --dir frontend test
python scripts/check_wheel.py --web
```

完整 CPU 环境按 [INSTALL.md](../../INSTALL.md) 安装 `.[dev,bio]`、精确 pin 的 `third_party/vla-evaluation-harness`，并额外安装 `build>=1.2,<2`（dev extra 不含它，check_wheel 会调用），在 3.10/3.13 分别跑。`check_dev` 虽含全部 workbench Python tests，但不含全部 web/robotics/data/example tests，也不执行前端；不能仅依赖它。现有 `installation.sh` 默认 dev + 不加范围的 pytest 不是可靠的完整安装验收，按 INSTALL 显式配置。

额外优先查看：`test_tool_response`、`test_web*`、`test_routed_tool_bridge`、`test_trajectory_capture`、`test_robot_projection`、`test_robocasa_openpi`、`test_robocasa_backend`、robotics recipe/snapshot、`tests/examples/test_deep_*`/`test_react_*`。上述完整 CPU suite 会收集它们，保留 skips 明细。

真实本地模型生命周期使用现有入口，变量必须事先指向本任务的 registry 与新证据目录：

```bash
python scripts/check_model_lifecycle.py --registry "$REGISTRY" --output "$EVIDENCE"
```

覆盖 load/infer/sleep/wake、busy unload 拒绝、配置改变的 manifest/PID、端口释放。GUI 再跑真实 stream/stop/approval/reconnect/继续聊天/旧状态迁移；日常状态只在复制出的 fixture 上演练迁移。

### Diana：本地、原生和界面分别验收

```bash
python -m pip check
python -m pytest -q -ra tests/api tests/analysis
python -m pytest -q -ra \
  tests/integration/test_layer_boundaries.py \
  tests/integration/test_shared_main_contracts.py \
  tests/integration/test_domain_ownership.py \
  tests/integration/test_cli_run.py \
  tests/integration/test_cli_analysis.py \
  tests/integration/test_packaged_runtime_resources.py
python -m pytest -q -ra \
  tests/engine/test_native_program.py \
  tests/engine/test_native_cleanup_runtime.py \
  tests/integration/test_evox_runner.py \
  tests/benchmarks/test_evox_native.py
python -m pytest -q -ra tests
python -m build
npm --prefix alphadiana/dashboard/frontend ci
npm --prefix alphadiana/dashboard/frontend run lint
npm --prefix alphadiana/dashboard/frontend run build
```

Diana 当前没有统一 dev extra。初始测试 profile 可使用 `python -m pip install -e '.[analysis,evox-native,dashboard]' pytest build` 并冻结解析结果；dashboard 提供 Pydantic 2/FastAPI 等计划内依赖。不得让 dashboard 用例因缺这些依赖而 skip；不声称已有 `ruff` 配置或 `npm test`。全 suite 分清需要外部 harness/模型/容器的检查。新增 Apollo adapter、AIME parity、dataset SDK 无 evaluator import、registry 重名拒绝、clean-wheel 组合用例属于待实现测试。

Seatbelt native preflight 要真实执行；science venv 的 site-packages、native library 授权按现有契约，不通过放宽宿主文件访问来让测试过。Linux integration 环境变量只在真实 Linux profile 启用。

### Hebe：核心、Pi、Diana、训练契约分开

```bash
python -m pip check
ruff check alphahebe tests examples scripts
ruff format --check alphahebe tests examples scripts
python -m pytest tests/alphahebe \
  tests/integrations/test_openai.py \
  tests/integrations/test_configuration_search.py -q -rs
pnpm --dir alphahebe/integrations/pi install --frozen-lockfile --ignore-scripts
ALPHAHEBE_TEST_NODE="$ALPHA_NODE" python -m pytest tests/integrations/pi tests/alphahebe/skills -q -rs
python -m pytest tests/integrations/diana -q -rs
python -m pytest tests -q -rs
python -m build
```

先按当前 pin 初始化 Diana，再安装所需 `dev,diana,evox-native` 等实际 extra；AFlow/GEPA 等依照原 CI 的精确源与依赖，不把缺依赖 importorskip 计为全部通过。当前 provenance 严格要求 clean pinned source，重构期间按 P4 的显式模式迁移。

`ALPHA_NODE` 须预先设置为已核验的 Node 绝对可执行路径，任务局部 PATH 也使用同一个 Node。运行前检查它可执行、版本合适、实际安装的 Pi SDK `package.json` 存在且版本为 `0.85.1`。真实 SDK transport 用例不得因缺 Node/SDK 被跳过；空变量或只写当前 PATH 无法找到的 `node` 不能构成有效验收。

训练检查选择现有 `test_sft_dataset`、`test_offline_dpo_core`、`test_offline_dpo_pair_batching`、`test_grpo_rows`、`test_rollout_tensors`、`test_mock_job_lifecycle`、`test_mock_pretrain_runtime` 等。先核对依赖是否可在 Mac 独立安装；mock lifecycle 只证明 lifecycle，不证明 optimizer/CUDA。

### Core 与跨仓检查：新增后才能执行

需要实现的最小测试包括：base import 禁依赖、hash/原子 IO、owned process cleanup、source/wheel identity、old wire round-trip、资源读取；CLI/GUI fake-provider 独立测试；Apollo/Diana 双消费者；唯一 Hebe namespace；公开输入泄漏；registry owner；旧聊天/结果/history 读取；selected→loaded；失败/取消/重启。

clean-wheel 检查必须在来源树外建立 fresh venv、安装构建产物、运行复制出的独立 smoke/contract harness。不要把 checkout 全部添加 `PYTHONPATH`，也不要用 `--no-deps` 隐藏元数据依赖错误。最终记录安装顺序、`pip check`、distribution RECORD、import origin、schema/config/JS/TS/C/Dockerfile/pin/skill 等资源实际可读。

## 9. 回退、检查点与最终交付

- 代码按 C0、C1…冻结完整组合，提供者先可用、消费者后切换。回退恢复完整依赖组合，不能只回退 Core 留新消费者。
- 每次 schema/state 变更先提供兼容 reader 与迁移 dry run/副本验证，再切 writer；保存校验和与恢复说明。旧数据可读与旧任务可继续执行分开声明。
- 聊天/结果/CAS/模型/checkpoint 不随 git revert 自动降级。默认保留原始数据；不能恢复的旧会话明确只读或要求重新绑定，不重放未知副作用。
- 评测对象冻结后不改 source/配置/模型。Core editable 被多个环境引用时，集成测试期间必须锁定候选，避免中途文件改变污染证据。
- 每个交付给出更改原因、实际命令/环境/结果、failed/skipped/not_run/unsupported、下一门禁和回退组合。合并后以实际 integrated SHA 做适用的消费者/安装/最小运行复查。

最终应留下六件可核验产物：迁移清单、兼容组合 manifest、测试结果索引、Mac 支持/资源 profile、可运行的本地 Run→Evaluate→Improve→Load 示例、升级与回退指南。原生后端未验证项列为独立待办，不自动关闭关联训练或机器人验收。

## 10. 工作量与开工顺序

下面是工程投入粗估，不是已测运行时间，也不是无人值守 wall-clock 承诺。合并基线失败数量、科学依赖安装、状态兼容和原生平台权限是主要变量。

| 阶段 | 粗估投入 | 影响 |
| --- | --- | --- |
| P0 环境/合并基线/必要修复 | 0.5–1.5 工程日，发现深层缺陷另估 | 第一次重新估算的检查点 |
| P1/P2 最小 Core、公开接缝 | 1.5–3 工程日 | 先有真实双消费者再扩大抽取 |
| P3/P4/P5 选定评测、namespace、provenance | 2–5 工程日，可部分并行 | M1 的主要语义风险 |
| P6/P7 全部机制/benchmark 数据迁移 | 4–10 工程日 | 范围大，按家族完成而非大批替换 |
| P8 存量交互与兼容 | 2–4 工程日，可与评测迁移交错 | 新 TUI 全功能不在此估计 |
| P9 训练分层与 CPU 合约 | 3–6 工程日 | 不含等待 GPU/分布式/新 Mac backend |
| P10/P11 本地闭环、最终组合回归 | 1–3 工程日 | 持续测试后仍要一次冻结组合验收 |

按 2–3 条独立开发/审查工作线、重测试串行，M1 可暂按约 5–10 个工程日规划；M2 应准备数周量级投入，不能保证一个夜晚完成。总投入不等于表格逐行日历相加；P0 后用实际安装耗时、失败数和测试时长重排，另预留约 25%–35% 修复余量。11 月 13 日按 RFC 验收 M1 的具体切片，不为赶日期删除 P7/P9 或降低门禁。

下一次进入实施时，直接执行 P0：准备隔离环境，冻结现状，先跑 Apollo 合并交界与前端、Diana 结果/native、Hebe 核心与 Pi/来源验证。得到可信 C0 后，依赖顺序连续推进；遇到不可在本机完成的 M3 门禁，只挂起对应验证，继续所有不依赖它的 M2 工作，直到本机可执行项全部完成。最终明确列出未完成项与所需平台，不以某个局部 smoke 成功或首次遇到 GPU 缺口作为项目结束。
