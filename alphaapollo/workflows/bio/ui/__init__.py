"""The Apollo-Bio Workbench: a read-only view of finished runs.

The UI reads a run directory and nothing else (design.md 7.3). That constraint
is what keeps it honest: anything it can show, the run already recorded, so a
screenshot cannot claim more than the artifacts do. Nothing here starts a run,
and there is no state to lose -- close it and the runs are unchanged.

    from alphaapollo.workflows.bio.ui.app import render, serve

``render`` returns the page for one directory; ``serve`` puts it on a port.
``run_view.build_view`` is where the run format is read, and it is the only
module a different front end would need.
"""
