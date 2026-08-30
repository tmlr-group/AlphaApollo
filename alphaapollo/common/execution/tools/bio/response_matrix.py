"""Sandboxed matrix-inspection operation and its strict result model.

This module is self-contained: it does not import the host AlphaApollo package,
so it can run inside a scientific-tool image next to ``container_entrypoint.py``.
The operation reads one staged h5ad and returns only structural metadata — never
expression values, gene/cell identifiers, ``.obs``/``.var`` contents, or paths.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

_STRICT_FROZEN = ConfigDict(extra="forbid", frozen=True)

_STORAGE_KINDS = Literal["dense", "csr", "csc"]


class AxisInfo(BaseModel):
    model_config = _STRICT_FROZEN

    name: str
    size: int


class ResponseMatrixInspectResult(BaseModel):
    """The only data a matrix-inspection operation may publish."""

    model_config = _STRICT_FROZEN

    ndim: Literal[2] = 2
    shape: list[int]
    axes: list[AxisInfo]
    dtype: str
    storage: _STORAGE_KINDS
    candidate_count: int

    @classmethod
    def validate_result(cls, value: Mapping[str, Any]) -> ResponseMatrixInspectResult:
        return cls.model_validate(value)


def _matrix_path(request: Mapping[str, Any]) -> str:
    inputs = request.get("inputs", [])
    if not isinstance(inputs, list):
        raise ValueError("request.inputs must be a list")
    for item in inputs:
        if not isinstance(item, Mapping):
            raise ValueError("request.inputs entries must be objects")
        if item.get("logical_name") == "matrix":
            path = item.get("relative_path")
            if not isinstance(path, str) or not path:
                raise ValueError("matrix input has no relative_path")
            return path
    raise ValueError("request has no matrix input")


def inspect_matrix(request: Mapping[str, Any]) -> Mapping[str, Any]:
    """Read the staged h5ad and return only its structural metadata."""

    import anndata as ad
    import scipy.sparse as sp

    matrix_path = _matrix_path(request)
    adata = ad.read_h5ad(matrix_path)
    if len(adata.shape) != 2:
        raise ValueError("matrix must be 2-dimensional")
    rows, cols = int(adata.shape[0]), int(adata.shape[1])
    if rows <= 0 or cols <= 0:
        raise ValueError("matrix has a non-positive dimension")

    if sp.isspmatrix_csr(adata.X):
        storage = "csr"
    elif sp.isspmatrix_csc(adata.X):
        storage = "csc"
    else:
        storage = "dense"

    arguments = request.get("arguments", {})
    candidate_count = arguments.get("candidate_count") if isinstance(arguments, Mapping) else None
    if (
        isinstance(candidate_count, bool)
        or not isinstance(candidate_count, int)
        or candidate_count <= 0
    ):
        raise ValueError("candidate_count must be a positive integer")

    result = {
        "ndim": 2,
        "shape": [rows, cols],
        "axes": [
            {"name": "cell", "size": rows},
            {"name": "gene", "size": cols},
        ],
        "dtype": str(adata.X.dtype),
        "storage": storage,
        "candidate_count": int(candidate_count),
    }
    # Validate against the strict model before publishing, so an unexpected shape
    # fails closed rather than leaking a half-shaped result.
    ResponseMatrixInspectResult.model_validate(result)
    return result


def create_response_matrix_sandbox(
    *, image: str, artifact_store: Any, manager: Any = None, captured: bool = False
):
    """Compose the canonical matrix-inspection sandbox from a pinned image.

    Imports stay local so this operation module remains directly importable inside
    the minimal container image, where the host AlphaApollo package is absent.
    """

    from alphaapollo.common.execution.sandbox.base import BIO_TOOL_SANDBOX_PROFILE
    from alphaapollo.common.execution.tools.bio.sandbox import (
        BioSandboxToolBinding,
        BioToolSandbox,
        StagedInput,
    )

    binding = BioSandboxToolBinding(
        tool_id="response_matrix_inspect",
        image=image,
        entrypoint=(
            "/opt/arc-state/bin/python",
            "/opt/alphaapollo-bio/container_entrypoint.py",
            "{request}",
            "{result}",
        ),
        inputs={
            "matrix": StagedInput(
                "matrix",
                "inputs/response.h5ad",
                "application/x-anndata+h5ad",
                16 * 1024 * 1024 * 1024,
            )
        },
        outputs={},
        profile=BIO_TOOL_SANDBOX_PROFILE,
        result_model=ResponseMatrixInspectResult,
        captured=captured,
    )
    return BioToolSandbox(binding, artifact_store=artifact_store, manager=manager)
