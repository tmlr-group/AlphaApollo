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

```python
from alphaapollo.research.sandbox.cli_sandbox_env import CLISandboxEnv

with CLISandboxEnv(image_name="python:3.11-slim", instance_id="my-task-001") as env:
    # 执行命令
    result = env.execute("ls /")
    print(result.stdout)       # 命令输出
    print(result.exit_code)    # 退出码
    print(result.fs_diff)      # 文件系统变化（FsDiff）

    # 获取当前状态
    state = env.get_state()
    print(state.cwd)                   # 当前工作目录
    print(state.working_dir_contents)  # 目录内容

    # 重置（git reset --hard HEAD && git clean -fd）
    env.reset()
# with 块结束时自动停止并删除容器
```

### 构造函数参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `image_name` | `str` | 必填 | Docker 镜像名称（如 `python:3.11-slim`） |
| `instance_id` | `str` | 必填 | 实例标识符，容器名为 `openclaw_{instance_id}` |
| `workdir` | `str` | `"/"` | 初始工作目录 |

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
