# Pinned, offline Lean4 verifier image for FormalVerifier trust-3 (D-03 / OQ-1).
#
# Toolchain pin : leanprover/lean4:v4.24.0
# mathlib pin   : v4.24.0  (rev f897ebcf72cd16f89ab4577d0c826cd14afaafc7)
#
# Reproducibility (XCUT-04): the toolchain + the prebuilt mathlib olean cache are
# baked into image layers via `lake exe cache get`, so the *runtime* container is
# fully offline ( run with `--network=none` ). Network is used only at BUILD time
# to pull the pinned toolchain + the matching prebuilt oleans — NOT a multi-hour
# mathlib source build (T-02-02 mitigation).
#
# Build context: the pinned miniF2F-Lean4 project must be available at
# `./minif2f-lean4/` relative to the build context. The host project lives at
# /data1/zongze/text_bo_setup/miniF2F-lean4 (lean-toolchain = v4.24.0,
# lake-manifest mathlib rev = f897ebcf...). Stage it into the build context, e.g.:
#
#   rm -rf minif2f-lean4 && cp -r /data1/zongze/text_bo_setup/miniF2F-lean4 minif2f-lean4
#   docker build -f alphaapollo/verifiers/docker/Dockerfile.lean \
#       -t alphaapollo-lean:v4.24.0 .
#
# Runtime compile-check (FormalVerifier):
#   docker run --rm --network=none \
#       -v <proof>.lean:/work/proof.lean alphaapollo-lean:v4.24.0 \
#       lake env lean /work/proof.lean
#   exit 0 AND no "sorry" AND no "error:"  -> pass (trust 3)
#   exit != 0 OR "error:"                  -> fail (no crash)
#   "declaration uses 'sorry'"             -> fail (incomplete proof)

FROM debian:bookworm-slim

# elan + lake need curl/git/ca-certificates; build needs a C toolchain for native deps.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl git ca-certificates build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install elan pinned to the exact toolchain the miniF2F project targets (v4.24.0).
RUN curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
        | sh -s -- -y --default-toolchain leanprover/lean4:v4.24.0
ENV PATH="/root/.elan/bin:${PATH}"

WORKDIR /work

# Copy the pinned miniF2F project (lean-toolchain + lakefile + lake-manifest +
# MiniF2F/). The lean-toolchain file re-pins elan to v4.24.0 deterministically.
COPY minif2f-lean4/ /work/

# Strip the LeanCopilot link args from the lakefile: the verifier only needs a
# compile-check ("compiles, no sorry"), not Copilot tactics, and LeanCopilot
# pulls a heavy ctranslate2 native dependency that breaks the offline image (A2).
# Remove the `moreLinkArgs := #[ ... ]` block so `package` has no link args.
RUN sed -i '/moreLinkArgs := #\[/,/\]/d' lakefile.lean

# Pull the prebuilt mathlib oleans for the pinned rev (NOT a source build), then
# build the miniF2F library against the cached mathlib. Both are baked as layers
# so the runtime container needs no network.
RUN lake exe cache get
RUN lake build

# Default to an interactive shell; the FormalVerifier overrides CMD with
# `lake env lean <proof>` at run time (see header).
CMD ["bash"]
