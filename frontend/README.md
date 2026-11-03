# Workbench development moved to Core

The canonical frontend source, dependency lock, browser tests and live driver are
in `AlphaCore/apps/gui/frontend`. The installed `alphacore-gui` package owns
static assets, HTTP framing/authentication and the `alpha-workbench` launcher.
Apollo retains its public business service in `alphaapollo.workbench.api`.

Run frontend development commands from the Core directory. End users install
`alphaapollo[web]`; no Node build is required. The legacy
`python -m alphaapollo.workbench` command forwards to the installed launcher with
the same arguments. Historical registry/state paths do not change.

`node frontend/live.mjs ...` remains a thin compatibility command for existing
Mac acceptance scripts. It uses a sibling `AlphaCore` checkout by default. For a
different checkout layout, set `ALPHA_CORE_GUI_SOURCE` to the canonical
`AlphaCore/apps/gui` directory before invoking the command. Install the locked
frontend dependencies there; the compatibility directory owns no package lock
or browser implementation.
