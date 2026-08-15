"""Consumer-shaped views derived from prepared records.

The output half of the pipeline. ``benchmarks`` decides what an upstream format means;
``export`` decides what a consumer needs to read. Both are registries, so a new
benchmark and a new trainer are each one entry.

Exporters here may only emit plain data. Anything that needs a consumer's own types
belongs on that consumer's side, or this package would depend on what depends on it.
"""

from __future__ import annotations

from alphaapollo.data_preprocess.benchmarks.aime.adapter import (
    AIME_ALPHAAPOLLO_COLUMNS,
    AimeAlphaApolloTarget,
    to_aime_alphaapollo_rows,
)
from alphaapollo.data_preprocess.export.base import (
    ExportTarget,
    prompt_digest,
    render_prompt_messages,
    render_user_prompt,
    write_jsonl,
    write_parquet,
)
from alphaapollo.data_preprocess.export.learning.rl import (
    VERL_COLUMNS,
    VerlTarget,
    to_verl_row,
    to_verl_rows,
    write_verl_parquet,
)
from alphaapollo.data_preprocess.export.learning.sft import SftTarget, to_sft_rows
from alphaapollo.data_preprocess.export.registry import (
    TARGETS,
    TargetOption,
    build_target,
    list_targets,
    target_options,
)

__all__ = [
    "TARGETS",
    "VERL_COLUMNS",
    "ExportTarget",
    "AIME_ALPHAAPOLLO_COLUMNS",
    "AimeAlphaApolloTarget",
    "SftTarget",
    "TargetOption",
    "VerlTarget",
    "build_target",
    "list_targets",
    "prompt_digest",
    "render_prompt_messages",
    "render_user_prompt",
    "target_options",
    "to_aime_alphaapollo_rows",
    "to_sft_rows",
    "to_verl_row",
    "to_verl_rows",
    "write_jsonl",
    "write_parquet",
    "write_verl_parquet",
]
