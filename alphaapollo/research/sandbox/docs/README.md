# Agent 环境总览

本目录提供三个 CLI Agent 执行环境的配置说明与测试工具。

## 环境对比

| 特性 | CLISandboxEnv | TerminalBenchEnv | PinchBenchEnv |
|------|--------------|-----------------|--------------|
| 容器管理 | Docker Python SDK（直接管理） | TerminalBench 内部管理（docker-compose + tmux） | Docker Python SDK（直接管理） |
| 任务来源 | **通用**：SWE-bench、PinchBench、自定义镜像均可 | TerminalBench 数据集 | PinchBench（23 任务，8 类） |
| FsDiff 支持 | ✅ 基于 git status | ❌ 始终返回空 FsDiff | ❌ 始终返回空 FsDiff |
| check_solved() | ❌ 无内置实现（用 `check_cmd` 参数替代，任意 shell 命令，exit 0 = 成功） | ✅ 支持（调用 TerminalBench oracle） | ✅ 支持（需传入 pinchbench_dir） |
| 主要依赖 | `docker` Python SDK | `terminal-bench` | `docker` Python SDK |

## 快速入门

### CLISandboxEnv

1. 查看完整配置说明：[CLISandboxEnv.md](./CLISandboxEnv.md)
2. 运行测试脚本：
   ```bash
   python alphaapollo/research/sandbox/run_cli_sandbox_env.py
   ```

### TerminalBenchEnv

1. 查看完整配置说明：[TerminalBenchEnv.md](./TerminalBenchEnv.md)
2. 运行测试脚本：
   ```bash
   python alphaapollo/research/sandbox/run_terminalbench_env.py
   ```

### PinchBenchEnv

1. 查看完整配置说明：[PinchBenchEnv.md](./PinchBenchEnv.md)
2. 运行测试脚本：
   ```bash
   # 导入检查（无需外部依赖）
   python alphaapollo/research/sandbox/run_pinchbench_env.py --check-only

   # 运行指定任务（需提供 PinchBench 数据目录）
   python alphaapollo/research/sandbox/run_pinchbench_env.py --task-id task_01_calendar --pinchbench-dir /path/to/pinchbench
   ```

## 文件结构

```
alphaapollo/research/sandbox/
├── run_cli_sandbox_env.py      # CLISandboxEnv 独立测试运行器
├── run_terminalbench_env.py    # TerminalBenchEnv 独立测试运行器
├── run_pinchbench_env.py       # PinchBenchEnv 独立测试运行器
├── cli_sandbox_env.py          # CLISandboxEnv 实现
├── terminalbench_env.py        # TerminalBenchEnv 实现
├── pinchbench_env.py           # PinchBenchEnv 实现
├── base_env.py                 # BaseEnv ABC 及数据结构定义
├── smoke_test.py               # 端到端烟测（需要 vLLM）
└── docs/
    ├── README.md               # 本文件：总览
    ├── CLISandboxEnv.md        # CLISandboxEnv 配置说明
    ├── TerminalBenchEnv.md     # TerminalBenchEnv 配置说明
    └── PinchBenchEnv.md        # PinchBenchEnv 配置说明（23 任务，8 类）
```

## 统一接口

三个环境均实现 `BaseEnv` 抽象接口：

```python
class BaseEnv(ABC):
    def execute(self, cmd: str) -> EnvResult: ...
    def reset(self) -> None: ...
    def get_state(self) -> StateSnapshot: ...
    def close(self) -> None: ...
```

返回类型说明：
- `EnvResult.stdout` / `EnvResult.stderr` — 命令输出
- `EnvResult.exit_code` — 退出码（CLISandboxEnv 精确；TerminalBenchEnv / PinchBenchEnv 近似）
- `EnvResult.fs_diff` — 文件系统变化（CLISandboxEnv 支持；TerminalBenchEnv / PinchBenchEnv 始终为空）
- `StateSnapshot.cwd` — 当前工作目录
- `StateSnapshot.working_dir_contents` — 当前目录的 `ls -la` 输出

## RL 训练接入

三个沙盒环境已集成到 `alphaapollo/core/environments/` 的 RL 训练框架中，通过 `make_envs()` 工厂函数调度。

### 环境名称映射

| `env.env_name` | EnvironmentManager | 底层沙盒 |
|----------------|-------------------|----------|
| `cli_sandbox` | `CLISandboxEnvironmentManager` | Docker（CLISandboxEnv） |
| `terminalbench` | `TerminalBenchEnvironmentManager` | Docker-compose（TerminalBenchEnv） |
| `pinchbench` | `PinchBenchEnvironmentManager` | Docker（PinchBenchEnv） |

### Reward 信号

二值 reward：`solved=1.0` / `unsolved=0.0`。通过 `check_solved()` 方法映射到 `info['won']`。

### 动作格式

统一使用 `<bash_command>...</bash_command>` 标签包裹 bash 命令。任务完成时发送 `<answer>done</answer>`。

### 运行 RL 训练

```bash
# 1. 启动 vLLM 模型服务
python alphaapollo/utils/ray_serve_llm.py \
  --model_path Qwen/Qwen2.5-7B-Instruct --gpus "0" --port 8000

# 2. 运行 CLI Sandbox RL 训练
python -m alphaapollo.workflows.rl \
  --config examples/configs/rl_cli_sandbox.yaml

# 关键配置项：
#   env.env_name=cli_sandbox    # 或 terminalbench / pinchbench
#   env.max_steps=8             # 每个 episode 最大 bash 命令数
#   env.cli_sandbox.docker_image=python:3.11-slim
```

### 运行纯推理测试（不训练）

```bash
python -m alphaapollo.workflows.test \
  --config examples/configs/rl_cli_sandbox.yaml \
  env.env_name=cli_sandbox \
  env.max_steps=8
```

### RL 训练代码结构

```
alphaapollo/core/environments/
├── cli_sandbox/           # SWE-bench RL 训练环境
│   ├── env.py             # CLISandboxTrainingEnv（包装 research.sandbox.CLISandboxEnv）
│   ├── envs.py            # CLISandboxMultiProcessEnv（向量化，线程池）
│   └── projection.py      # <bash_command>/<answer> 动作解析
├── terminalbench/         # TerminalBench RL 训练环境（同结构）
├── pinchbench/            # PinchBench RL 训练环境（同结构）
├── env_manager.py         # EnvironmentManager + make_envs() 工厂
└── prompts/cli_benchmark.py  # CLI 基准测试 prompt 模板
```
