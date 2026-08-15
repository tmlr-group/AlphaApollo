# Unowned examples

Nothing in this directory has been run against the current code. It is kept only
because documentation still references it.

One file is read by a test, which is not the same as being exercised by one:
`tests/research/test_alfworld_webshop_registration.py` asserts that
`configs/environments/alfworld_textworld.yaml` uses `$ALFWORLD_DATA` instead of
a machine-specific absolute path. That pins one property of its text; it never
loads the config or starts the environment, so the file still leaves here only
under the four steps below.

The underscore prefix is deliberate: this is a holding area, not a category of
example. A reader scanning `examples/` should not mistake it for something that
works today.

## What to do with a file here

1. Run it against `main`. Expect it to need changes; the surrounding APIs have
   moved since these were written.
2. Move it out into a directory named for what it does, next to the other
   working examples.
3. Add a test that exercises it, so the next reorganization has evidence instead
   of a reference count.
4. Update the documentation page that points at it.

If a file turns out to be genuinely obsolete, delete it and the documentation
section that references it in the same change. Leaving a broken example in place
is worse than having none: it costs a reader their time before it fails.

## Why these, specifically

Every file here was reachable only from a `docs/` page — no code path and no
script in this repository invokes it. The one example that had *no* reference
at all (`environment_trajectory_smoke.py`) was deleted rather than moved here,
since nothing recorded what it was for.

See `../README.md` for the file-by-file mapping to likely owners.
