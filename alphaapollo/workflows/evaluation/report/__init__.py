"""Turn completed run records into the reported result.

``aggregate`` reduces records to the report structure and renders it; ``merge``
rebuilds one authoritative report from every ``result.json`` on disk, which is
how sharded runs are combined -- each runner only ever sees its own shard.
"""

from alphaapollo.workflows.evaluation.report.aggregate import (
    build_report,
    format_report_markdown,
    mcnemar_exact_p,
)

__all__ = ["build_report", "format_report_markdown", "mcnemar_exact_p"]
