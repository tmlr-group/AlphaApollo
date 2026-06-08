# TerminalBenchEnv 配置说明

TerminalBenchEnv 封装了 TerminalBench 的原生执行框架。与 CLISandboxEnv 不同，TerminalBench **自行管理 Docker 容器**（通过 docker-compose + tmux），本环境只负责通过 `Terminal` 类发送命令并接收输出。

## 依赖安装

### 1. 安装 Docker

TerminalBench 在内部使用 docker-compose 管理容器，必须确保 Docker daemon 正在运行：

```bash
# 验证 Docker 已安装并运行
docker info
```

如果报错，请先启动 Docker：
- **macOS**: 打开 Docker Desktop
- **Linux**: `sudo systemctl start docker`

### 2. 安装 TerminalBench

```bash
pip install terminal-bench
```

验证安装：

```bash
python -c "import terminal_bench; print('terminal-bench OK')"
```

### 3. 安装 alphaapollo research 子包

```bash
pip install -e ".[research]"
```

### 4. 安装 tmux（Linux/macOS）

TerminalBench 依赖 tmux 管理终端会话：

```bash
# macOS
brew install tmux

# Ubuntu/Debian
sudo apt-get install tmux

# 验证
tmux -V
```

## 运行测试脚本

确认所有依赖就绪后，运行独立测试脚本：

```bash
python tests/research/run_terminalbench_env.py
```

**预期输出示例：**

```
============================================================
TerminalBenchEnv Test Runner
  task_id  : smoke-test-tb-001
  task_dir : /tmp/terminalbench_smoke_xxxxx
  commands : 4
============================================================

[1/4] $ echo 'Hello from TerminalBenchEnv'
  exit_code : 0
  stdout    : Hello from TerminalBenchEnv

[2/4] $ ls /
  exit_code : 0
  stdout    : bin  boot  dev  etc  home  ...

[3/4] $ pwd
  exit_code : 0
  stdout    : /

[4/4] $ uname -a
  exit_code : 0
  stdout    : Linux ... GNU/Linux

--- get_state() ---
  cwd                  : /
  working_dir_contents :
total 64
drwxr-xr-x   1 root root  ...

--- check_solved() ---
  is_solved : False  (expected False for smoke test)

--- reset() ---
  reset complete

============================================================
✓ TerminalBenchEnv test runner PASSED
============================================================
```

> **注意**: 如果 TerminalBench 的 `Terminal` 类在 `_start_session()` 阶段无法正常初始化，测试脚本会打印详细的错误信息并退出码 1。这通常说明 Docker daemon 未运行或 terminal-bench 版本与当前代码不兼容。

## 在代码中使用 TerminalBenchEnv

### 使用真实 TerminalBench Task

```python
from terminal_bench.dataset import Dataset
from alphaapollo.core.environments.sandbox.terminalbench_env import TerminalBenchEnv

# 加载真实任务
dataset = Dataset()
tasks = dataset.load()
raw_task = tasks[0]

with TerminalBenchEnv(task=raw_task) as env:
    result = env.execute("ls /")
    print(result.stdout)

    state = env.get_state()
    print(state.cwd)

    solved = env.check_solved()
    print(f"已解决: {solved}")

    env.reset()
```

### 使用 Mock Task（快速测试）

```python
import tempfile
from types import SimpleNamespace
from alphaapollo.core.environments.sandbox.terminalbench_env import TerminalBenchEnv

with tempfile.TemporaryDirectory() as tmpdir:
    mock_task = SimpleNamespace(
        task_id="my-test-001",
        task_dir=tmpdir,
        description="测试任务",
    )
    with TerminalBenchEnv(task=mock_task) as env:
        result = env.execute("echo hello")
        print(result.stdout)
```

### 构造函数参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `task` | `Any` | 必填 | TerminalBench task 对象，需有 `task_dir` 或 `path` 属性 |
| `session_name` | `Optional[str]` | `None` | tmux 会话名（None 则自动生成） |

### FsDiff 说明

TerminalBenchEnv 的 `execute()` 始终返回空 `FsDiff`（`created=[]`, `deleted=[]`, `modified={}`）。TerminalBench 不提供基于 git 的文件系统差分接口。

### check_solved() 说明

`check_solved()` 调用 TerminalBench 的 `run_test()` 方法并检查 `TrialResults.is_resolved`。对于 smoke test 场景，预期返回 `False`（因为没有执行实际的任务解决操作）。

## 常见报错与解决方法

### `terminal-bench is not installed`

**原因**: `terminal-bench` 包未安装。

**解决**:
```bash
pip install terminal-bench
python -c "import terminal_bench; print('OK')"
```

### `TerminalBenchEnv failed to start or run: TerminalBench task has no task_dir or path attribute`

**原因**: 传入的 task 对象缺少 `task_dir` 或 `path` 属性。

**解决**: 确保 task 对象有 `task_dir` 属性：
```python
from types import SimpleNamespace
task = SimpleNamespace(task_id="test", task_dir="/path/to/task/dir")
```

### `Could not import Terminal from expected path`

**原因**: terminal-bench 版本升级导致内部模块路径变化。

**解决**:
```bash
pip show terminal-bench  # 查看版本
# 检查 terminal_bench.terminal.terminal.Terminal 是否存在
python -c "from terminal_bench.terminal.terminal import Terminal; print('OK')"
```

如果导入失败，说明 terminal-bench 的内部 API 已变更，需要更新 `terminalbench_env.py` 中的导入路径。

### `tmux: command not found`

**原因**: tmux 未安装（TerminalBench 依赖 tmux）。

**解决**:
```bash
# macOS
brew install tmux

# Ubuntu/Debian
sudo apt-get install -y tmux
```

### Docker 相关错误

TerminalBench 在内部使用 docker-compose，Docker daemon 必须运行：

```bash
# 检查 Docker daemon
docker info

# macOS: 打开 Docker Desktop
# Linux:
sudo systemctl start docker
```
