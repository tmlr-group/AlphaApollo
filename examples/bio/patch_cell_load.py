"""Build-time repair for cell_load's hard-coded obs/_index barcode reader."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

_REPLACEMENT = '''    def _load_cell_barcodes(self) -> np.ndarray:
        """Read AnnData's declared index; never invent a biological cell barcode."""
        from anndata.io import read_elem
        from pandas import isna

        obs = self.h5_file["obs"]
        index = obs.attrs.get("_index")
        if isinstance(index, bytes):
            index = index.decode("utf-8")
        if not isinstance(index, str) or index not in obs:
            raise ValueError("AnnData obs index declaration is missing or invalid")
        values = np.asarray(read_elem(obs[index]))
        if values.ndim != 1 or isna(values).any():
            raise ValueError("AnnData cell index must be a non-missing vector")
        barcodes = values.astype(str)
        if np.any(barcodes == ""):
            raise ValueError("AnnData cell index contains empty identifiers")
        return barcodes
'''


def patch(path: Path) -> None:
    source = path.read_text()
    methods = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == "_load_cell_barcodes"
    ]
    if len(methods) != 1:
        raise ValueError("expected exactly one reviewed cell_load barcode reader")
    method = methods[0]
    lines = source.splitlines(keepends=True)
    original = "".join(lines[method.lineno - 1 : method.end_lineno])
    if original == _REPLACEMENT:
        return
    if 'self.h5_file["obs/_index"]' not in original:
        raise ValueError("cell_load barcode reader changed; review before patching")
    updated = (
        "".join(lines[: method.lineno - 1]) + _REPLACEMENT + "".join(lines[method.end_lineno :])
    )
    compile(updated, str(path), "exec")
    path.write_text(updated)


if __name__ == "__main__":
    patch(Path(sys.argv[1]))
