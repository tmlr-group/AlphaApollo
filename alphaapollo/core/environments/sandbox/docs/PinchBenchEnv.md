# PinchBenchEnv 配置说明

PinchBenchEnv 封装了 PinchBench 的 `run.sh` CLI 执行接口。命令在 **Docker 容器**内执行（与 CLISandboxEnv 相同的隔离级别），确保不会影响宿主文件系统。任务评估（`check_solved()`）仍在宿主上运行，因为需要访问克隆的 PinchBench 仓库。

PinchBench 是一个评测 LLM 作为 OpenClaw coding agent 能力的 benchmark 系统，包含 23 个真实任务，涵盖 8 大类别：

| 类别 | 中文 | 任务数 | 示例 |
|------|------|--------|------|
| Productivity | 生产力 | 3 | 日历管理、每日摘要、任务管理 |
| Research | 研究 | 3 | 股价查询、市场调研、事实核查 |
| Writing | 写作 | 3 | 博客文章、邮件草稿、报告生成 |
| Coding | 编程 | 3 | 脚本编写、文件结构创建、代码调试 |
| Analysis | 分析 | 3 | 表格数据、PDF 分析、数据可视化 |
| Email | 邮件 | 3 | 收件分级、邮件搜索、邮件线程摘要 |
| Memory | 记忆 | 2 | 上下文召回、知识库管理 |
| Skills | 技能 | 3 | ClawHub 技能发现、技能组合、服务集成 |

## 依赖安装

### 1. 安装 alphaapollo research 子包

```bash
pip install -e ".[research]"
```

验证安装：

```bash
python -c "from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv; print('PinchBenchEnv OK')"
```

### 2. 克隆 PinchBench 仓库（仅完整执行模式需要）

```bash
git clone https://github.com/pinchbench/skill /tmp/pinchbench
```

验证克隆成功：

```bash
ls /tmp/pinchbench/scripts/run.sh
```

### 3. 安装 uv（仅完整执行模式需要）

PinchBench 使用 `uv` 包管理器，需要 Python 3.10+：

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# 验证
uv --version
```

## 运行测试脚本

### 仅导入验证（无需 PinchBench 安装）

```bash
python tests/research/run_pinchbench_env.py --check-only
```

**预期输出：**

```
============================================================
PinchBenchEnv — import check
============================================================
  PinchBenchEnv importable      : ✓
  PinchBenchLoader importable   : ✓
  Task catalog loaded           : ✓ (23 tasks)

============================================================
✓ PinchBenchEnv check-only PASSED
============================================================

To run the full end-to-end test you need a cloned PinchBench repo:

  git clone https://github.com/pinchbench/skill /tmp/pinchbench
  python tests/research/run_pinchbench_env.py \
      --task-id task_01_calendar \
      --pinchbench-dir /tmp/pinchbench \
      --model openrouter/anthropic/claude-sonnet-4
```

### 完整端到端测试（需要 PinchBench 安装）

```bash
python tests/research/run_pinchbench_env.py \
    --task-id task_01_calendar \
    --pinchbench-dir /tmp/pinchbench \
    --model openrouter/anthropic/claude-sonnet-4
```

> **注意**: 完整模式需要有效的模型访问权限（通过 `--model` 参数指定），以及 `uv` 安装。

## 在代码中使用 PinchBenchEnv

### 使用真实 PinchBench 任务

```python
from alphaapollo.core.environments.sandbox.benchmarks.pinchbench import PinchBenchLoader
from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv

# 加载任务实例
loader = PinchBenchLoader(pinchbench_dir="/tmp/pinchbench")
instances = loader.load()
task = instances[0]  # 第一个任务（task_01_calendar）

with PinchBenchEnv(
    task=task,
    pinchbench_dir="/tmp/pinchbench",
    model="openrouter/anthropic/claude-sonnet-4"
) as env:
    result = env.execute("echo 'Hello from PinchBenchEnv'")
    print(result.stdout)  # Hello from PinchBenchEnv

    state = env.get_state()
    print(state.cwd)  # /data/workspace/...

    solved = env.check_solved()
    print(f"已解决: {solved}")

    env.reset()
```

### 使用 Mock Task（快速测试，无需 PinchBench）

```python
from types import SimpleNamespace
from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv

mock_task = SimpleNamespace(
    task_id="task_01_calendar",
    description="日历管理任务",
)

with PinchBenchEnv(task=mock_task) as env:
    result = env.execute("echo hello")
    print(result.stdout)  # hello

    state = env.get_state()
    print(state.cwd)
```

### 使用 PinchBenchLoader 按类别筛选

```python
from alphaapollo.core.environments.sandbox.benchmarks.pinchbench import PinchBenchLoader

loader = PinchBenchLoader()

# 获取所有任务 ID
all_ids = loader.get_task_ids()
print(f"共 {len(all_ids)} 个任务")  # 共 23 个任务

# 按类别筛选
coding_tasks = loader.get_tasks_by_category("coding")
print(f"Coding 类任务数: {len(coding_tasks)}")  # 3

# 指定任务子集
subset_loader = PinchBenchLoader(task_ids=["task_01_calendar", "task_04_stock_prices"])
subset = subset_loader.load()
print(f"子集任务数: {len(subset)}")  # 2

# 排除特定任务
exclude_loader = PinchBenchLoader(exclude_task_ids=["task_01_calendar"])
remaining = exclude_loader.load()
print(f"排除后任务数: {len(remaining)}")  # 22
```

## 构造函数参数

### PinchBenchEnv

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `task` | `Any` | 必填 | TaskInstance 或有 `task_id` 属性的对象 |
| `pinchbench_dir` | `Optional[str]` | `None` | 克隆的 PinchBench 仓库路径（`pinchbench/skill`）。`None` 时允许导入和基本命令，但 `check_solved()` 不可用 |
| `model` | `Optional[str]` | `None` | `run.sh` 使用的模型标识符，如 `openrouter/anthropic/claude-sonnet-4` |

### PinchBenchLoader

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `pinchbench_dir` | `Optional[str]` | `None` | 克隆的 PinchBench 仓库路径（当前版本保留扩展性，使用硬编码任务目录） |
| `task_ids` | `Optional[list[str]]` | `None` | 仅加载指定的任务 ID 子集。`None` 表示加载全部 23 个任务 |
| `exclude_task_ids` | `Optional[list[str]]` | `None` | 排除指定任务 ID（用于 held-out 集合） |

## FsDiff 说明

`PinchBenchEnv.execute()` 始终返回空 `FsDiff`（`created=[]`, `deleted=[]`, `modified={}`）。PinchBench 通过 `run.sh` 执行任务，不提供基于 git 的文件系统差分接口。

## check_solved() 说明

`check_solved()` 调用 `scripts/run.sh --suite <task_id>` 并解析输出中的 pass/fail 信号（`passed`, `success`, `score: 1`, `✓` 等关键字）。

- 当 `pinchbench_dir=None` 时，**始终返回 `False`** 并记录 WARNING 日志。
- 完整评测需要有效的 `--model` 和网络访问权限。
- 对于 smoke test 场景（无 agent 执行实际任务），预期返回 `False`。
- 超时默认为 600 秒。

## 常见报错与解决方法

### `FileNotFoundError: PinchBench directory not found`

**原因**: 传入的 `pinchbench_dir` 路径不存在。

**解决**:
```bash
git clone https://github.com/pinchbench/skill /tmp/pinchbench
# 然后使用 pinchbench_dir="/tmp/pinchbench"
```

### `FileNotFoundError: scripts/run.sh not found`

**原因**: 克隆目录不完整，或路径指向父目录而非 `skill/` 子目录。

**解决**: 确认 `scripts/run.sh` 存在：
```bash
ls /tmp/pinchbench/scripts/run.sh
# 如果不存在，重新克隆:
git clone https://github.com/pinchbench/skill /tmp/pinchbench
```

### `Command timed out`

**原因**: 执行的命令超过 300 秒（`execute()` 默认超时）。

**解决**: PinchBench 任务执行可能较慢，检查模型 API 连通性，或对 smoke test 使用更快的模型。

### `ERROR: could not import PinchBenchEnv`

**原因**: `alphaapollo` research 子包未安装。

**解决**:
```bash
pip install -e ".[research]"
python -c "from alphaapollo.core.environments.sandbox.pinchbench_env import PinchBenchEnv; print('OK')"
```

### `uv: command not found`

**原因**: PinchBench 依赖 `uv` 包管理器，但未安装（完整执行模式需要）。

**解决**:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env  # 或重新加载 shell
uv --version
```

### `check_solved() always returns False`

**原因**: `pinchbench_dir` 未设置或 `model` 未提供。

**解决**: 确保传入 `pinchbench_dir` 和 `model` 参数：
```python
env = PinchBenchEnv(
    task=task,
    pinchbench_dir="/tmp/pinchbench",
    model="openrouter/anthropic/claude-sonnet-4"
)
```
