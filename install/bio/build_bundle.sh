#!/usr/bin/env bash
# Build the Linux x86-64 Bio source candidate for offline installation.
set -euo pipefail

if [[ $# != 5 ]]; then
  echo "Usage: $0 CORE_CHECKOUT DIANA_CHECKOUT APOLLO_REVISION DIANA_REVISION OUTPUT_DIRECTORY" >&2
  exit 2
fi

kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
apollo_checkout=$(git -C "$kit" rev-parse --show-toplevel)
core_checkout=$1
diana_checkout=$2
apollo_revision=$3
diana_revision=$4
output=$5
build_python=${BIO_BUILD_PYTHON:-python3.11}
source "$kit/source_setup.sh"

unset PYTHONPATH PYTHONHOME
check_build_python "$build_python"
if [[ -v PIP_CONSTRAINT || -v PIP_BUILD_CONSTRAINT || -v PIP_TARGET || -v PIP_PREFIX ]]; then
  echo "Build the Bio source candidate in a clean shell without external pip constraints or target overrides." >&2
  exit 2
fi
if [[ ! $apollo_revision =~ ^[0-9a-f]{40}$ || ! $diana_revision =~ ^[0-9a-f]{40}$ ]]; then
  echo "Use full Git commit IDs for APOLLO_REVISION and DIANA_REVISION." >&2
  exit 2
fi
if [[ -e $output || -L $output ]]; then
  echo "Output already exists: $output" >&2
  exit 2
fi

mkdir -p -- "$(dirname -- "$output")"
staging=$(mktemp -d -- "$(dirname -- "$output")"/.bio-bundle.XXXXXXXX)
trap 'rm -rf -- "$staging"' EXIT
bundle="$staging/bundle"
wheels="$bundle/wheelhouse"
build_source_wheels "$staging" "$wheels"
python="$staging/build-env/bin/python"
providers=("$wheels"/*.whl)
"$python" -m pip --disable-pip-version-check wheel --no-build-isolation \
  --wheel-dir "$wheels" --find-links "$wheels" "${providers[@]}" \
  --requirement "$kit/requirements.txt" --constraint "$kit/constraints.txt"

cp -- "$kit/requirements.txt" "$kit/constraints.txt" "$bundle/"
install_node_tools "$bundle"
write_source_revisions "$bundle/source-revisions.txt"
(
  cd -- "$bundle"
  find . -type f ! -name SHA256SUMS -print0 |
    LC_ALL=C sort -z |
    xargs -0 sha256sum > SHA256SUMS
)
mv -T -- "$bundle" "$output"
