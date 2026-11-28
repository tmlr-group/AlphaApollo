# Biology result assets

These files support [Biology results](../results.md).

- `perturbhd-results.png` and `perturbhd-results.pdf`: four-cell grouped bar figure.
- `matched-summary.csv`: the 32 cell/method rows used by the plot and table.
- `plot_perturbhd.py`: plot regeneration using the adjacent CSV, NumPy, and Matplotlib.
- `alphaapollo-single-task-workflow.png`: static diagram of the archived dynamic DB-on workflow.
- `alphaapollo-single-task-workflow.html`: offline diagram with SVG/PNG export.

Run `python docs/domains/bio/assets/plot_perturbhd.py` from the repository root to regenerate the results figure. It writes beside the script.

See [reproduction](../reproduction.md) for the corresponding runtime entry points and archive identities. The plotting source preserves the original explanatory footer; the supplied figure uses a compact layout.
