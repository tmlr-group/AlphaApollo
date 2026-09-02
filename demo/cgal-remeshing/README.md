# Focused CGAL presentation

This standalone page answers two questions with a native AlphaApollo Workflow replay:

1. how the 50,000-face candidate changes from round to round, including rejected and
   missing candidates;
2. what the CGAL tool contributes that a strategy-only Agent cannot provide.

Run it from the repository root:

```bash
python -m http.server 4173 --bind 127.0.0.1 --directory demo
```

Open <http://127.0.0.1:4173/cgal-remeshing/>. The current replay is run
`20260902T091149903363Z`: eight Codex invocations produced three measured CGAL
candidates and five rounds without a valid tool product. All measured candidates
regressed, so the Workflow correctly retained the 2,310-bad-triangle baseline.

The page reads the same canonical replay as the shared math demo from
`demo/bundles/math/cgal-remeshing/run-data.js`. The local wireframe is an explanatory
schematic; round counts, parameters, verifier metrics, decisions, and provenance are
recorded by the real Workflow run.
