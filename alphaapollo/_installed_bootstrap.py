"""Resolve installed stdlib dependency packages when Python explicitly disables site.

Only the current interpreter's installation is considered. This does not process
site configuration, add dependency search directories or search sibling sources.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

_PACKAGES = frozenset({"alphacore", "alphacore_cli"})


def _site_packages() -> tuple[Path, ...]:
    executable_root = Path(sys.executable).absolute().parent.parent
    root = executable_root if (executable_root / "pyvenv.cfg").is_file() else Path(sys.prefix)
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return root / "lib" / version / "site-packages", root / "Lib" / "site-packages"


def installed_package(name: str) -> ModuleType:
    """Import a known package, with a narrow installed-file fallback only under -S."""
    if name not in _PACKAGES:
        raise ValueError(f"unsupported bootstrap package: {name!r}")
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name or not sys.flags.no_site:
            raise
    candidates = [root / name / "__init__.py" for root in _site_packages()]
    present = [path for path in candidates if path.is_file()]
    if len(present) != 1:
        raise ModuleNotFoundError(
            f"Install the {name.replace('_', '-')} wheel in this interpreter's environment "
            "before using the standard-library-only launcher.",
            name=name,
        )
    entry = present[0]
    spec = importlib.util.spec_from_file_location(
        name, entry, submodule_search_locations=[str(entry.parent)]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load installed package {name!r}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module
