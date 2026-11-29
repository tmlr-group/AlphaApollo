<h1 align="center">
  <img src="docs/assets/alphaapollo-logo.png" alt="AlphaApollo logo" width="160"><br>
  AlphaApollo
</h1>

<p align="center"><strong>面向数学、软件、生物学与机器人的深度智能体推理系统。</strong></p>

<p align="center">
  <a href="https://alphaapollo.org/">官网</a> ·
  <a href="https://arxiv.org/abs/2510.06261">论文</a> ·
  <a href="#实验结果">实验结果</a> ·
  <a href="#安装">安装</a> ·
  <a href="docs/README.md">文档</a> ·
  <a href="SAFETY_zh.md">安全与免责声明</a> ·
  <a href="CONTRIBUTING.md">参与贡献</a>
</p>

<p align="center"><a href="README.md">English</a> · 中文</p>

**AlphaApollo** 是一个面向跨领域**深度智能体推理**的开源系统。它将基础模型、领域工具与技能、专用模型以及可验证的闭环工作流统一到单一执行架构中，同时支持原生运行时与外部智能体（如 Pi Coding Agent 和 Codex），覆盖科学计算、GPU 算子优化、虚拟细胞扰动建模与机器人操作等任务。每次运行都会记录结构化轨迹、工具产物与执行证据，便于人工检查、可复现评测（[AlphaDiana](https://github.com/tmlr-group/AlphaDiana)）以及自动化的框架或模型优化（[AlphaHebe](https://github.com/tmlr-group/AlphaHebe)）。

## 领域覆盖

| 领域 | 智能体交互对象与工具 | 快速入口 |
| --- | --- | --- |
| **数学（Math）** | 问题定义、科学计算工具（Python、CGAL、SageMath、Regina、MATLAB）以及构造与搜索类任务评测器（如 Circle Packing）。 | [示例](examples/math/README.md) · [实验结果](docs/domains/math/results.md) |
| **软件（Software）** | 任务工作区、文件与命令行工具以及可执行修复校验。 | [示例](examples/software/README.md) · [实验结果](docs/domains/software/results.md) |
| **生物学（Biology）** | 公开生物学证据、基因与通路分析工具，以及可选的 STATE 虚拟细胞扰动模型。 | [示例](examples/bio/README.md) · [实验结果](docs/domains/bio/results.md) |
| **机器人（Robotics）** | 有界回合内的多视角观测与双臂控制，结合单目 3D 感知、可复用操作技能与 VLA 策略；以 RoboDojo 为主要评测基准。 | [示例](examples/robotics/README.md) · [实验结果](docs/domains/robotics/results.md) |

## 实验结果

以下展示四个领域的核心基准测试结果。完整的逐任务数据、消融实验、误差条与评测协议请参阅各领域的详细结果文档。

![AlphaApollo cross-domain benchmark results across Math (ALE-Bench Lite), Software (FlashInfer-Bench), Biology (PerturbHD Recall@5%), and Robotics (RoboDojo Fast-50).](docs/assets/results-overview.png)

完整评测报告：[数学](docs/domains/math/results.md) · [软件](docs/domains/software/results.md) · [生物学](docs/domains/bio/results.md) · [机器人](docs/domains/robotics/results.md)（包含 5 类 GPU 及 Qwen3.8-27B-FP8 上 50 个保留测试布局 `l10–19` 的评测）。

## 系统架构与协同方式

![AlphaApollo architecture and execution workflow: compose task and config, run the multi-turn Agent Runtime, Domain Layer, and Verify & Control loop on AlphaCore, and record trajectories for AlphaDiana benchmarking and AlphaHebe optimization.](docs/assets/alphaapollo-architecture.svg)

AlphaApollo 是 Alpha 生态四个核心包之一，可按实际工作负载按需安装。

| 软件仓库 | 核心职责 | 适用场景 |
| --- | --- | --- |
| **AlphaApollo**（本仓库） | 工作流编排、原生与外部智能体循环、验证器、候选选择、领域工具与运行记录。 | 每次运行必需。 |
| [AlphaCore](https://github.com/tmlr-group/AlphaCore) | 模型适配层、沙箱工具执行与共享运行时契约；提供 `alpha-workflow` / `alpha` 命令行（`alphacore-cli`）与浏览器工作台（`alphacore-gui`）。 | 每次运行必需。 |
| [AlphaDiana](https://github.com/tmlr-group/AlphaDiana) | 评测数据集与权威评分器，私有参考答案保留在评分侧。 | 需要打分的基准评测。 |
| [AlphaHebe](https://github.com/tmlr-group/AlphaHebe) | 框架搜索（提示词与工作流优化）与模型训练。 | 优化智能体框架或模型。 |

一次完整运行包含四个阶段：

1. **编排（Compose）**：`WorkflowConfig` 定义角色、智能体与验证器节点及路由；`RunConfig` 绑定模型、工具、输入、预算与输出存储。入口包括 `alpha-workflow`、Python [`execute_problem()`](alphaapollo/execution.py) API 以及浏览器工作台使用的任务服务。[工作流参考](alphaapollo/workflows/README.md)
2. **执行（Execute）**：原生运行时按轮次调度各角色，并通过配置好的工具授权路由工具调用；也可切换由 Pi Coding Agent、Codex 等外部智能体驱动循环。[运行时与工作流](docs/guides/reasoning/runtime-and-workflows.md)
3. **验证与选择（Verify and select）**：验证反馈可将候选解路由回修订环节，确定性检查器可对结果进行认证，选择策略决定最终输出。[推理契约](alphaapollo/reasoning/README.md)
4. **记录（Record）**：结果、执行轨迹与步骤检查点写入运行目录，支持人工审查、断点续跑、回放与导出。[回放已记录的运行](examples/basic/replay/README.md)

更多细节请参阅[跨仓库接口说明](docs/architecture/interfaces.md)与[代码实现导览](docs/architecture/layout.md)。

## 安装

AlphaApollo 使用 Conda 与 **Python 3.10+**（下方示例使用 **3.12**）以及 AlphaCore 运行时。创建 Conda 环境后，从 GitHub 安装 AlphaCore 及其 CLI，再以可编辑模式安装 AlphaApollo：

```bash
conda create -n alphaapollo python=3.12 pip -y
conda activate alphaapollo

git clone https://github.com/tmlr-group/AlphaApollo.git
cd AlphaApollo
python -m pip install --upgrade pip
python -m pip install \
  "alphacore[memory] @ git+https://github.com/tmlr-group/AlphaCore.git" \
  "alphacore-cli @ git+https://github.com/tmlr-group/AlphaCore.git#subdirectory=alphacore/interfaces/cli"
python -m pip install -e ".[cli]"
```

如需连接在线模型接口、运行基准评测（AlphaDiana）、打开浏览器工作台、进行框架或模型优化（AlphaHebe）或配置开发环境，请按需安装对应的可选扩展。完整配置表见[安装指南](docs/INSTALL.md)，首次运行步骤见[快速上手指南](docs/guides/quickstart.md)。

## 仓库结构

```text
.
├── alphaapollo/     Python 核心包：工作流、推理、工具、领域适配、运行记录与配置
├── examples/        可运行示例：basic、math、software、bio、robotics 与集成示例
├── docs/            安装、使用指南、架构文档与各领域评测设置
├── tests/           单元测试、契约测试与集成测试
├── scripts/         开发校验脚本（package、wheel、workbench）与领域辅助工具
├── install/         可选虚拟环境配置脚本
├── third_party/     固定版本的上游子模块（OpenPI、VLA 评测框架）
├── .agents/         面向编程智能体的开发技能
└── pyproject.toml   包元数据、依赖项与可选扩展
```

## 文档导航

- [安装指南](docs/INSTALL.md)与[快速上手](docs/guides/quickstart.md)
- [文档索引](docs/README.md)与[示例目录](examples/README.md)
- [浏览器工作台](docs/guides/environments/alpha-workbench.md)与[本地模型配置](docs/guides/environments/mac-local-development.md)
- [贡献指南](CONTRIBUTING.md)、[开发指南](docs/DEVELOPMENT.md)与[测试导览](tests/README.md)
- [更新日志](CHANGELOG.md)、[安全与免责声明](SAFETY_zh.md)及[安全漏洞响应策略](SECURITY.md)

## 安全与免责声明

AlphaApollo 是实验性研究软件，能够执行模型生成的代码、Shell 命令、外部智能体与领域工具。在运行不可信工作负载前，请务必阅读 [SAFETY_zh.md](SAFETY_zh.md)（[English](SAFETY.md)）了解沙箱限制、生物学与机器人领域的安全注意事项、负责任使用规范及免责声明。如需私密报告安全漏洞，请遵循 [SECURITY.md](SECURITY.md)。

## 引用

如果在研究中使用了 AlphaApollo，请引用以下论文：

```bibtex
@article{zhou2025alphaapollo,
  title   = {{AlphaApollo}: A System for Deep Agentic Reasoning},
  author  = {Zhou, Zhanke and Cao, Chentao and Feng, Xiao and Li, Xuan and Li, Zongze and Lu, Xiangyu and Yao, Jiangchao and Huang, Weikai and Cheng, Tian and Zhang, Jianghangfan and Jiang, Tangyu and Xu, Linrui and Zheng, Yiming and Miranda, Brando and Liu, Tongliang and Koyejo, Sanmi and Sugiyama, Masashi and Han, Bo},
  journal = {arXiv preprint arXiv:2510.06261},
  year    = {2025}
}
```

## 许可证

AlphaApollo 采用 [Apache 2.0 许可证](LICENSE)开源发布。第三方组件声明见 [NOTICE.txt](NOTICE.txt)。
