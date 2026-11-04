# Memory mechanism migration

The existing memory entry/schema, working semantic index, lexical retrieval,
tier fusion, registry, and Mem0 transport now have one implementation in Core.
Apollo's previous module paths are explicit compatibility imports with exact
class/function identity. Workflow scopes, contamination gates, journals,
scratchpad/tool bindings, and content selection remain in Apollo. The optional
memory extra selects Core provider extras and retains the existing Chroma pin.

The first consumer run passed 301 tests and exposed 175 missing-SkyDiscover
skips, plus three opt-in real MCP/container checks. Installing Apollo's exact
`dc10ece02c55f49fd2f20cc1b5355fab4d8ba9e9` source resolved all 175 dependency
skips: 476 passed, with only those three opt-in checks remaining. This is the
Apollo memory pin; Diana's independent EvoX optional pin is different and was
not substituted. Evidence: `memory-core-consumers-skydiscover`.

The consumer uses the frozen Core `52b69aa0` wheel, SHA-256
`bdaa30d98cea20570582642810bac6f0009d0a490f813b495d4fdacdadda2eea`.
All 40 packaged files match its exact Git archive. Independently installed Core
passed 24 memory tests on Python 3.12.14; the provider source passed the same 24
on Python 3.13.18. Wheel RECORD verification and absence of Apollo/Diana/Hebe,
Torch, Mem0 and sentence-transformers were checked in the independent environment.

The migration preserves saved JSON bytes, entry hashes, enum semantics, stable
ranking, scope filtering and historical Mem0 metadata. These results do not
establish real Mem0/Chroma persistence, new expiration/deletion APIs, or model
quality. P6 retains those applicable lifecycle and optional-provider gates.

The exact Apollo `018b0540` archive wheel then passed 482 tests with three
explicit opt-in container skips under `python -I`, outside its source checkout,
against installed Core `52b69aa0`. Wheel SHA-256:
`a6cef8e59ba7ffd5e090277340244c44e926bf41d82932d057d0b760bb84ca33`.
All 703 packaged files match the Git archive and all Python files are included.
The existing package configuration excludes 14 source documentation files and
two converter example JSON files; these exclusions are listed in the source
audit, rather than claiming every repository file belongs in the wheel.
