# StaticX source and modification notice

The reviewed AlphaApollo relay and supervisor release artifacts may embed a
modified StaticX bootloader. No StaticX binary or full source tree is stored in
this repository.

The corresponding upstream source is StaticX `0.14.2` from
`https://github.com/JonathonReinhart/staticx`, revision
`3da03dd6e2166ed862b82e44c3bd0dc98b5ceee5`. The official `v0.14.2` tag archive
at `https://github.com/JonathonReinhart/staticx/archive/refs/tags/v0.14.2.tar.gz`
has SHA-256
`d2cd98ac4df176b00a2d8add0e4685b7b1b37941e7f69eaa9c4ee18ee5efac04`.

AlphaApollo's complete source modification is
[`alphaapollo-staticx-0.14.2-sealed-fd-v1.patch`](alphaapollo-staticx-0.14.2-sealed-fd-v1.patch),
SHA-256
`9b2f7bd271168f898f8ba91aed140b8f31740f2a304c1ad51afb03bab6efe124`.
It changes only `bootloader/main.c`: the project-specific launch path accepts a
canonical numeric descriptor for a sealed, read-only executable and preserves
the original StaticX behavior when that private variable is absent.

To reconstruct the modified source, verify the official archive digest, unpack
it, and apply the patch with `git apply`. Build the wheel from that tree with
the release's pinned offline Python wheelhouse and
`BOOTLOADER_CC=musl-gcc python -m build --wheel --no-isolation`. Manifest schema
v2 records the resulting patched-wheel SHA-256 and final artifact SHA-256
values; the operator evidence records the exact compiler, Python, SCons,
PyInstaller, and wheelhouse inputs used for a particular build.

StaticX is licensed under GPL-2.0-or-later with its Bootloader Exception. The
complete upstream terms, including the exception and GPL text, are preserved
in [`STATICX-LICENSE.txt`](STATICX-LICENSE.txt). The patch is distributed under
those same terms. The AlphaApollo outer launcher and Python entrypoint sources
retain their own Apache-2.0 notices.
