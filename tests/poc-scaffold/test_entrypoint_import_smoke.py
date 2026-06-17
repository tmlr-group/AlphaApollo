"""entrypoint import smoke gate:用全新子进程真正解析 evolving_main 的 import 链,堵住 D-06 验证深度逃逸。

覆盖 evolving_main 一个入口(D-04):import 解析 + fire arg-parse 深度(D-05),无需 GPU、无需 live vLLM。
必须用 verl conda env 运行(D-06);verl 子模块升级后若断言变红,说明入口 import 契约被破坏,需复核迁移假设。

运行:  python tests/poc-scaffold/test_entrypoint_import_smoke.py
或:    pytest tests/poc-scaffold/test_entrypoint_import_smoke.py -q
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_evolving_main_import_resolves():
    """evolving_main 的 import 链在全新子进程中解析,无 ModuleNotFoundError(D-03)。"""
    result = subprocess.run(
        [sys.executable, "-c", "import alphaapollo.core.generation.evolving.evolving_main"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "alphaapollo.core.generation.evolving.evolving_main import failed:\n" + result.stderr
    )


def test_evolving_main_argparse_reaches():
    """evolving_main 抵达 fire arg-parse 深度,无 ModuleNotFoundError(D-05 / SC2)。"""
    result = subprocess.run(
        [sys.executable, "-m", "alphaapollo.core.generation.evolving.evolving_main", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "evolving_main --help failed (import or arg-parse error):\n" + result.stderr
    )


if __name__ == "__main__":
    import pytest as _pt
    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))
