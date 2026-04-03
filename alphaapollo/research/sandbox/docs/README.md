# Agent 环境总览

本目录提供两个 CLI Agent 执行环境的配置说明与测试工具。

## 环境对比

| 特性 | CLISandboxEnv | TerminalBenchEnv |
|------|--------------|-----------------|
| 容器管理 | Docker Python SDK（直接管理） | TerminalBench 内部管理（docker-compose + tmux） |
| 任务来源 | SWE-bench（或自定义镜像） | TerminalBench 数据集 |
| FsDiff 支持 | ✅ 基于 git status | ❌ 始终返回空 FsDiff |
| check_solved() | ❌ 不支持 | ✅ 支持（调用 TerminalBench oracle） |
| 主要依赖 | `docker` Python SDK | `terminal-bench` |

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

## 文件结构

```
alphaapollo/research/sandbox/
├── run_cli_sandbox_env.py      # CLISandboxEnv 独立测试运行器
├── run_terminalbench_env.py    # TerminalBenchEnv 独立测试运行器
├── cli_sandbox_env.py          # CLISandboxEnv 实现
├── terminalbench_env.py        # TerminalBenchEnv 实现
├── base_env.py                 # BaseEnv ABC 及数据结构定义
├── smoke_test.py               # 端到端烟测（需要 vLLM）
└── docs/
    ├── README.md               # 本文件：总览
    ├── CLISandboxEnv.md        # CLISandboxEnv 配置说明
    └── TerminalBenchEnv.md     # TerminalBenchEnv 配置说明
```

## 统一接口

两个环境均实现 `BaseEnv` 抽象接口：

```python
class BaseEnv(ABC):
    def execute(self, cmd: str) -> EnvResult: ...
    def reset(self) -> None: ...
    def get_state(self) -> StateSnapshot: ...
    def close(self) -> None: ...
```

返回类型说明：
- `EnvResult.stdout` / `EnvResult.stderr` — 命令输出
- `EnvResult.exit_code` — 退出码（CLISandboxEnv 精确；TerminalBenchEnv 近似）
- `EnvResult.fs_diff` — 文件系统变化（CLISandboxEnv 支持；TerminalBenchEnv 始终为空）
- `StateSnapshot.cwd` — 当前工作目录
- `StateSnapshot.working_dir_contents` — 当前目录的 `ls -la` 输出
