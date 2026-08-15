"""Turn completed run records into the reported result.

``aggregate`` reduces records to the report structure, ``markdown`` renders that
structure for a reader, ``context`` reads the experiment identity the report has
to carry, and ``merge`` rebuilds one authoritative report from every
``result.json`` on disk -- which is how sharded runs are combined, since each
runner only ever sees its own shard.

Aggregation and rendering are separate so a change to how results are displayed
can never quietly change what was measured.
"""

from alphaapollo.workflows.evaluation.report.aggregate import build_report, mcnemar_exact_p
from alphaapollo.workflows.evaluation.report.markdown import format_report_markdown

__all__ = ["build_report", "format_report_markdown", "mcnemar_exact_p"]
