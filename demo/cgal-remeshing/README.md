# Focused CGAL presentation

This standalone page answers two questions with one measured strategy sweep:

1. how the 50,000-face candidate changes from round to round, including rollback;
2. what the CGAL tool contributes that a strategy-only Agent cannot provide.

Run it from the repository root:

```bash
python -m http.server 4173 --bind 127.0.0.1 --directory demo/cgal-remeshing
```

Open <http://127.0.0.1:4173/>. The five candidates were produced by the real
`cgal_surface_remesh` adapter and independently measured against the protected
Stanford Armadillo reference. The page uses a diagnostic wireframe; the plotted
counts, decisions, parameters, and candidate digests are recorded measurements.
