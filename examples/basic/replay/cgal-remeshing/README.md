# Focused CGAL presentation

![Real CGAL solution evolution](assets/solution-evolution.gif)

This standalone page answers two questions with a native AlphaApollo Workflow replay:

1. how the retained 50,000-face mesh improves over eight measured rounds;
2. what the CGAL tool contributes that a strategy-only Agent cannot provide.

Run it from the repository root:

```bash
python -m http.server 4173 --bind 127.0.0.1 --directory demo
```

Open <http://127.0.0.1:4173/cgal-remeshing/>. The current replay is run
`20260902T104327334396Z`: eight `gpt-5.6-sol` high-reasoning invocations selected
bounded strategies; Workflow-owned CGAL execution produced eight measured candidates.
The independently verified poor-triangle count improves monotonically from 2,310 to
2,203 while surface error, topology, the 50,000-face budget, and intersection checks
remain valid.

This checked-in replay predates direct Solver tool wiring and remains visualization
data only; it is not claimed as evidence of model-initiated CGAL calls. New runs now
fail closed unless every round contains a matching Solver tool receipt.

The page reads the same canonical replay as the shared math demo from
`examples/basic/replay/bundles/math/cgal-remeshing/run-data.js`. Its baseline/current comparison is
projected from all nine saved CGAL PLY snapshots: surface points, poor-triangle
locations, and changed vertices advance together with the chart, strategy, Verifier
gates, and selection decision.
