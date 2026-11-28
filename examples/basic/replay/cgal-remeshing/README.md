# Focused CGAL presentation

![Real CGAL solution evolution](assets/solution-evolution.gif)

This standalone page answers two questions with a native AlphaApollo Workflow replay:

1. how the retained 50,000-face mesh improves over eight measured rounds;
2. what the CGAL tool contributes that a strategy-only Agent cannot provide.

Run it from the repository root:

```bash
python -m http.server 4173 --bind 127.0.0.1 --directory examples/basic/replay
```

Open <http://127.0.0.1:4173/cgal-remeshing/>.

## What the replay shows

The page reads the same canonical replay as the shared math demo,
`examples/basic/replay/bundles/math/cgal-remeshing/run-data.js` (run
`20260904T081542947810Z`):

- Eight `gpt-5.6-sol` high-reasoning Solver invocations each chose a bounded
  strategy and called the required `cgal_surface_remesh` tool, producing eight
  measured candidates.
- Every round carries a matching CGAL tool receipt; runs fail closed without one.
- The independently verified poor-triangle count improves monotonically from 2,310
  to 2,203 while surface error, topology, the 50,000-face budget and intersection
  checks remain valid.
- The baseline/current comparison is projected from all nine saved CGAL PLY
  snapshots: surface points, poor-triangle locations and changed vertices advance
  together with the chart, strategy, Verifier gates and selection decision.
