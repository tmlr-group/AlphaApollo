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
core_revision=76758a70c372e18b9f68a6a8f1efd8ea3da04973

unset PYTHONPATH PYTHONHOME
"$build_python" -c '
import platform
import sys
if sys.version_info[:2] != (3, 11) or platform.system() != "Linux" or platform.machine() != "x86_64":
    raise SystemExit("The Bio bundle requires Python 3.11 on Linux x86-64.")
'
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
mkdir -p -- "$bundle/wheelhouse"

archive_source() {
  local checkout=$1 revision=$2 destination=$3
  shift 3
  mkdir -- "$destination"
  git -C "$checkout" archive --format=tar "$revision" -- "$@" | tar -xf - -C "$destination"
}

archive_source "$core_checkout" "$core_revision" "$staging/core" \
  LICENSE NOTICE README.md pyproject.toml src \
  apps/cli/{LICENSE,NOTICE,README.md,pyproject.toml,src} \
  apps/gui/{LICENSE,NOTICE,THIRD_PARTY_MARKDOWN.txt,pyproject.toml,src}
archive_source "$diana_checkout" "$diana_revision" "$staging/diana" \
  LICENSE README.md pyproject.toml alphadiana extensions/bio
archive_source "$apollo_checkout" "$apollo_revision" "$staging/apollo" \
  LICENSE README.md pyproject.toml alphaapollo

"$build_python" -m venv "$staging/build-env"
python="$staging/build-env/bin/python"
"$python" -m pip --disable-pip-version-check install \
  'pip==26.1.2' 'setuptools==82.0.1' 'wheel==0.47.0'

wheels="$bundle/wheelhouse"
SOURCE_DATE_EPOCH=1700000000 PYTHONHASHSEED=0 \
  "$python" -m pip --disable-pip-version-check wheel --no-deps --no-build-isolation \
  --wheel-dir "$wheels" "$staging/core" "$staging/core/apps/cli" "$staging/core/apps/gui" \
  "$staging/diana" "$staging/diana/extensions/bio" "$staging/apollo"
providers=("$wheels"/*.whl)
"$python" -m pip --disable-pip-version-check wheel --no-build-isolation \
  --wheel-dir "$wheels" --find-links "$wheels" "${providers[@]}" \
  --requirement "$kit/requirements.txt" --constraint "$kit/constraints.txt"

cp -- "$kit/requirements.txt" "$kit/constraints.txt" "$bundle/"
for package in node pi; do
  mkdir -- "$bundle/$package"
  cp -- "$kit/$package/package.json" "$kit/$package/package-lock.json" "$bundle/$package/"
  npm --prefix "$bundle/$package" ci --omit=dev --ignore-scripts --no-audit --no-fund
done

cat > "$bundle/source-revisions.txt" <<SOURCES
alphaapollo $apollo_revision
alphacore $core_revision
alphadiana $diana_revision
SOURCES
(
  cd -- "$bundle"
  find . -type f ! -name SHA256SUMS -print0 |
    LC_ALL=C sort -z |
    xargs -0 sha256sum > SHA256SUMS
)
mv -T -- "$bundle" "$output"
