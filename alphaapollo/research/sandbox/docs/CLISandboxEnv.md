# CLISandboxEnv 配置说明

CLISandboxEnv 通过 Docker Python SDK 直接管理容器，为每个 `instance_id` 启动一个独立的 Docker 容器，执行命令并跟踪文件系统变化（基于 git status）。

## 依赖安装

### 1. 安装 Docker

确保系统已安装 Docker Desktop（macOS/Windows）或 Docker Engine（Linux）：

```bash
# 验证 Docker 已安装
docker --version

# 验证 Docker daemon 正在运行
docker info
```

如果 `docker info` 报错，说明 Docker daemon 未启动：
- **macOS**: 打开 Docker Desktop 应用
- **Linux**: `sudo systemctl start docker`
- **Windows**: 启动 Docker Desktop

### 2. 安装 Python 依赖

```bash
# 安装 docker Python SDK（CLISandboxEnv 的核心依赖）
pip install docker

# 安装 alphaapollo research 子包（包含 CLISandboxEnv）
pip install -e ".[research]"
```

验证安装：

```bash
python -c "import docker; docker.from_env().ping(); print('Docker SDK OK')"
```

### 3. 拉取测试镜像

测试脚本默认使用 `python:3.11-slim` 镜像：

```bash
docker pull python:3.11-slim
```

如需使用 SWE-bench 专属镜像，请参考 [SWE-bench 官方文档](https://github.com/princeton-nlp/SWE-bench)获取镜像拉取方式。

## 运行测试脚本

确认所有依赖就绪后，运行独立测试脚本：

```bash
python alphaapollo/research/sandbox/run_cli_sandbox_env.py
```

**预期输出示例：**

```
============================================================
CLISandboxEnv Test Runner
  image:       python:3.11-slim
  instance_id: smoke-test-001
  commands:    5
============================================================

[1/5] $ echo 'Hello from CLISandboxEnv'
  exit_code : 0
  stdout    : Hello from CLISandboxEnv
  fs_diff   : created=[], deleted=[], modified_files=[]

[2/5] $ ls /
  exit_code : 0
  stdout    : bin  boot  dev  etc  home  lib  ...
  fs_diff   : created=[], deleted=[], modified_files=[]

...

--- get_state() ---
  cwd                  : /
  working_dir_contents :
total 64
drwxr-xr-x   1 root root  ...

--- reset() ---
  reset complete (cwd reset to /)

============================================================
✓ CLISandboxEnv test runner PASSED
============================================================
```

## 在代码中使用 CLISandboxEnv

CLISandboxEnv 是**通用的 Docker bash 沙箱**，不限于 SWE-bench——任何能在 Docker 容器内用 bash 交互的任务都可接入。

推荐通过 `alphaapollo.core.environments.cli_sandbox` 使用，这是面向 RL 训练和推理评测的统一入口。

### 基础用法

```python
from alphaapollo.core.environments.cli_sandbox.env import CLISandboxTrainingEnv

env = CLISandboxTrainingEnv(env_config=None)

# reset() 时通过 extras 指定任务和镜像
env.reset(extras={
    "question": "List all files in the root directory",
    "docker_image": "python:3.11-slim",
    "task_id": "my-task-001",
    "max_steps": 4,
})

# 用 <bash_command> 标签发送 bash 命令
out = env.step("<bash_command>ls /</bash_command>")
print(out["observations"][0]["content"])  # 命令输出
print(out["reward"])                       # 0.0（中间步骤）
print(out["done"])                         # False

# 任务完成时提交 <answer>，触发 check_cmd / check_solved() 评测
out = env.step("<answer>done</answer>")
print(out["reward"])  # 1.0 = 通过，0.0 = 未通过

env.close()
```

### `reset()` extras 字段说明

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `question` | `str` | ✅ | — | 任务描述，作为初始 observation |
| `docker_image` | `str` | ❌ | `python:3.11-slim` | Docker 镜像，支持任意公开镜像 |
| `task_id` | `str` | ❌ | `"unknown"` | 任务唯一标识，用于容器命名 |
| `check_cmd` | `str` | ❌ | `None` | 评测 shell 命令，exit 0 = 成功（不传则调用 `check_solved()`）|
| `max_steps` | `int` | ❌ | `4` | 每个 episode 最大 bash 步数 |
| `data_source` | `str` | ❌ | `"cli_sandbox"` | 数据来源标识，写入 metadata |

### `step()` 动作格式

```
<bash_command>任意 bash 命令</bash_command>   # 执行命令，返回 stdout/stderr
<answer>done</answer>                          # 宣告任务完成，触发评测
```

---

## 通用沙箱：接入任意 CLI Benchmark

### 示例 1：使用自定义 Docker 镜像

传入任何公开镜像即可——不必是 SWE-bench 专属镜像：

```python
from alphaapollo.core.environments.cli_sandbox.env import CLISandboxTrainingEnv

# Ubuntu 环境
env = CLISandboxTrainingEnv(env_config=None)
env.reset(extras={"question": "Check Python version", "docker_image": "ubuntu:22.04", "task_id": "ubuntu-task"})
out = env.step("<bash_command>python3 --version</bash_command>")
print(out["observations"][0]["content"])
env.close()

# Node.js 环境
env = CLISandboxTrainingEnv(env_config=None)
env.reset(extras={"question": "Run a Node.js hello world", "docker_image": "node:20-slim", "task_id": "node-task"})
out = env.step("<bash_command>node -e \"console.log('hello from node')\"</bash_command>")
print(out["observations"][0]["content"])
env.close()

# Go 环境
env = CLISandboxTrainingEnv(env_config=None)
env.reset(extras={"question": "Print Go version", "docker_image": "golang:1.22-alpine", "task_id": "go-task"})
out = env.step("<bash_command>go version</bash_command>")
print(out["observations"][0]["content"])
env.close()
```

### 示例 2：用 `check_cmd` 评测任务结果

在 `extras` 里传 `check_cmd`，提交 `<answer>` 时自动运行，exit 0 = reward 1.0：

```python
from alphaapollo.core.environments.cli_sandbox.env import CLISandboxTrainingEnv

env = CLISandboxTrainingEnv(env_config=None)
env.reset(extras={
    "question": "Write a Python function add(a, b) that returns a+b. Save it to solution.py.",
    "docker_image": "python:3.11-slim",
    "task_id": "coding-task-42",
    "check_cmd": "python3 -c \"import solution; assert solution.add(1,2)==3\"",
    "max_steps": 4,
})

# agent 执行任务
env.step("<bash_command>echo 'def add(a, b): return a + b' > solution.py</bash_command>")

# 提交答案 → check_cmd 自动运行 → exit 0 → reward=1.0
out = env.step("<answer>done</answer>")
print(f"Solved: {out['reward'] == 1.0}")  # True

env.close()
```

### 示例 3：为新 Benchmark 写最小接入代码

以假设的 "MyBench" 为例，无需继承，~15 行即可接入：

```python
from alphaapollo.core.environments.cli_sandbox.env import CLISandboxTrainingEnv
from alphaapollo.research.sandbox.base_env import TaskInstance

def run_mybench_task(task: TaskInstance) -> bool:
    """在 CLISandboxTrainingEnv 中运行一个 MyBench 任务，返回是否通过。"""
    env = CLISandboxTrainingEnv(env_config=None)
    env.reset(extras={
        "question":      task.task_description,
        "docker_image":  task.metadata.get("docker_image", "python:3.11-slim"),
        "task_id":       task.task_id,
        "check_cmd":     task.metadata["check_cmd"],  # MyBench 提供的验证命令
        "max_steps":     8,
    })

    # -------- 在此处插入 agent 的多轮 step() 循环 --------

    # 提交答案 → check_cmd 自动评测
    out = env.step("<answer>done</answer>")
    env.close()
    return out["reward"] == 1.0


# 构造一个 MyBench 任务实例
task = TaskInstance(
    task_id="mybench-001",
    task_description="Create a file hello.txt containing the word 'hello'",
    benchmark="mybench",
    metadata={
        "docker_image": "ubuntu:22.04",
        "check_cmd":    "grep -q hello hello.txt",
    },
)

print(run_mybench_task(task))  # True / False
```

### 适用范围说明

CLISandboxEnv 支持所有**基于 Docker + bash** 的 CLI 任务，包括但不限于：

| Benchmark | 适用性 | 说明 |
|-----------|--------|------|
| SWE-bench | ✅ 原生支持 | 官方 per-instance 镜像 + git diff 评测 |
| PinchBench | ✅ 可用 | 传自定义镜像 + check_cmd |
| 自定义任务 | ✅ 可用 | 任意镜像 + check_cmd |
| TerminalBench | ⚠️ 部分 | 官方用 docker-compose + tmux，建议用 TerminalBenchEnv |
| OSWorld / GUI 环境 | ❌ 不支持 | 需要 VM/QEMU + 截图交互，超出 bash 沙箱范围 |

## 常见报错与解决方法

### `Docker daemon not running or not reachable`

**原因**: Docker daemon 未启动。

**解决**:
```bash
# macOS: 打开 Docker Desktop
# Linux:
sudo systemctl start docker
sudo systemctl enable docker  # 设为开机自启

# 验证
docker info
```

### `docker.errors.ImageNotFound: 404 Client Error`

**原因**: 指定的 Docker 镜像本地不存在。

**解决**:
```bash
docker pull python:3.11-slim
# 或替换为你需要的镜像名
```

### `docker.errors.APIError: Conflict. The container name "/openclaw_..." is already in use`

**原因**: 上次运行异常退出，容器未清理。

**解决**:
```bash
docker rm -f openclaw_smoke-test-001
# 或查看所有残留容器
docker ps -a | grep openclaw
docker rm -f $(docker ps -a -q --filter name=openclaw)
```

### `ModuleNotFoundError: No module named 'alphaapollo'`

**原因**: alphaapollo 包未安装。

**解决**:
```bash
pip install -e ".[research]"
```

### `ModuleNotFoundError: No module named 'docker'`

**原因**: docker Python SDK 未安装。

**解决**:
```bash
pip install docker
```
