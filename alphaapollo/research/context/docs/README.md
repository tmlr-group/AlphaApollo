# alphaapollo.research.context — 上下文管理模块文档

> 此文档介绍跨 agent 上下文管理模块的设计、使用方式与扩展方法。

---

## 模块概述

`alphaapollo.research.context` 是 AlphaApollo 代码库的**跨 agent 上下文管理模块**。其核心思路是：

1. 开发者在 `.agent-context/CONTEXT.md` 中维护**唯一的上下文源文件**（含 YAML frontmatter）
2. 运行 `alphaapollo-context generate` 后，模块自动为每个目标 agent 生成对应的入口文件（`CLAUDE.md`、`AGENTS.md` 等）
3. 每个 agent 在会话开始时读取自己的入口文件，从而像客服一样了解整个代码库的背景

---

## 目录结构

```
alphaapollo/research/context/
├── __init__.py          # 包初始化，导出 ContextGenerator
├── __main__.py          # 支持 python -m alphaapollo.research.context
├── core.py              # ContextGenerator 核心类 + 工具函数
├── cli.py               # argparse CLI 入口（alphaapollo-context）
├── adapters/
│   ├── __init__.py
│   ├── claude.py        # ClaudeAdapter — 生成 CLAUDE.md（@import 方式）
│   └── codex.py         # CodexAdapter — 生成 AGENTS.md（内联方式）
└── docs/
    └── README.md        # 本文档
```

---

## 快速开始

### 安装

```bash
pip install -e ".[research]"
```

安装后可用命令行工具 `alphaapollo-context`，也可以通过 `python -m alphaapollo.research.context` 调用。

### 生成所有目标文件

```bash
alphaapollo-context generate
```

等价于：

```bash
python -m alphaapollo.research.context generate
```

### 只生成特定 agent 的文件

```bash
# 只生成 CLAUDE.md（供 Claude Code 使用）
alphaapollo-context generate --target claude

# 只生成 AGENTS.md（供 OpenAI Codex 使用）
alphaapollo-context generate --target codex
```

### 指定自定义路径

```bash
# 自定义 CONTEXT.md 路径（相对于 project-root）
alphaapollo-context generate --context-path my-docs/CONTEXT.md

# 指定项目根目录
alphaapollo-context generate --project-root /path/to/project
```

---

## CONTEXT.md 前置元数据（Frontmatter）参考

`.agent-context/CONTEXT.md` 文件必须以 YAML frontmatter 开头：

```yaml
---
sources:
  - README.md
  - .planning/*.md
  - .planning/codebase/*.md
  - alphaapollo/research/sandbox/docs/*.md
targets:
  - claude
  - codex
---
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `sources` | `list[str]` | glob 模式列表，指定要聚合的源文件（当前版本中 source_content 由适配器决定如何使用）|
| `targets` | `list[str]` | 要生成入口文件的 agent 列表；目前支持 `claude`、`codex` |

**注意：**
- `sources` 中的 glob 模式若无匹配文件，只产生警告（`warnings.warn`），不报错
- 同一文件匹配多个模式时自动去重

---

## 核心类：ContextGenerator

```python
from alphaapollo.research.context import ContextGenerator

gen = ContextGenerator(
    context_path=".agent-context/CONTEXT.md",  # 可选，默认值
    project_root="/path/to/project",           # 可选，默认为当前目录
)
gen.generate()           # 生成所有 targets 的入口文件
gen.generate(target="claude")  # 只生成 claude 的入口文件
```

**异常：**
- `FileNotFoundError`：当 `CONTEXT.md` 不存在时抛出，错误消息包含 `"CONTEXT.md"`

---

## 适配器说明

### ClaudeAdapter

**文件：** `alphaapollo/research/context/adapters/claude.py`

**输出：** `CLAUDE.md`（位于 `project_root/`）

**实现策略：** 利用 Claude Code 原生的 `@import` 语法，在会话开始时自动加载 CONTEXT.md。CLAUDE.md 本身只包含固定模板和一行 `@.agent-context/CONTEXT.md` 导入指令，**不内联上下文内容**。

```markdown
<!-- 此文件由 alphaapollo-context generate 自动生成，请勿手动编辑 -->
@.agent-context/CONTEXT.md
```

**优点：**
- CONTEXT.md 更新后无需重新生成 CLAUDE.md
- 文件体积小；Claude Code 在运行时动态读取最新内容

### CodexAdapter

**文件：** `alphaapollo/research/context/adapters/codex.py`

**输出：** `AGENTS.md`（位于 `project_root/`）

**实现策略：** AGENTS.md 不支持原生 @import 语法，因此 CodexAdapter 将 `context_body`（CONTEXT.md 去掉 frontmatter 后的正文）**直接内联**写入 AGENTS.md。

```markdown
<!-- 此文件由 alphaapollo-context generate 自动生成，请勿手动编辑 -->
## 项目总览
...（完整上下文内容）...
```

**注意：** 每次运行 `generate` 都会完整重写 AGENTS.md（全量重建，无增量）。

---

## 工具函数

### `_parse_frontmatter(text: str) -> tuple[dict, str]`

解析 Markdown 文件的 YAML frontmatter：

- 若文件以 `---` 开头，则提取两个 `---` 之间的 YAML 块，返回 `(meta_dict, body_str)`
- 若无 frontmatter，返回 `({}, 原始文本)`
- YAML 解析失败时记录警告并返回空 dict

### `_expand_globs(patterns: list[str], root: Path) -> list[Path]`

将 glob 模式列表展开为文件路径列表：

- 相对于 `root` 进行 glob 匹配
- 自动去重（同一文件匹配多个模式时只保留一次）
- 无匹配时发出 `warnings.warn`，不抛出异常

---

## 添加新的 Agent 适配器

以添加 Cursor 适配器为例：

1. 创建 `alphaapollo/research/context/adapters/cursor.py`，参考 `claude.py` 或 `codex.py` 实现 `CursorAdapter` 类（需实现 `generate(context_body, source_content)` 方法）
2. 在 `core.py` 的 `ContextGenerator._dispatch()` 方法中添加对应分支：
   ```python
   elif target == "cursor":
       from alphaapollo.research.context.adapters.cursor import CursorAdapter
       CursorAdapter(root=self._root).generate(context_body, source_content)
   ```
3. 在 `.agent-context/CONTEXT.md` 的 `targets:` 列表中添加 `- cursor`
4. 运行 `alphaapollo-context generate` 即可生成对应文件

---

## 运行测试

```bash
pytest alphaapollo/research/tests/test_context_core.py \
       alphaapollo/research/tests/test_adapters_claude.py \
       alphaapollo/research/tests/test_adapters_codex.py \
       alphaapollo/research/tests/test_cli_context.py -q
```

测试覆盖：
- `test_context_core.py` — `ContextGenerator`、`_parse_frontmatter`、`_expand_globs` 单元测试
- `test_adapters_claude.py` — `ClaudeAdapter` 适配器测试
- `test_adapters_codex.py` — `CodexAdapter` 适配器测试
- `test_cli_context.py` — CLI `main()` 集成测试（含 `--target` 过滤、缺失 CONTEXT.md 退出码验证）

---

## 重要约定

- **CONTEXT.md 由开发者手动维护**，`alphaapollo-context generate` 只读取它，不修改它
- **CLAUDE.md 和 AGENTS.md 是自动生成文件**，不应手动编辑（每次 generate 会覆盖）
- **编码规范**：Apache 2.0 许可证，Ruff line-length=300，Google-style docstring，`from __future__ import annotations`
