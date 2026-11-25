#!/usr/bin/env bash
# Install the Bio validation environment from checked-out sources and public indexes.
set -euo pipefail

if [[ $# != 3 ]]; then
  echo "Usage: $0 CORE_CHECKOUT DIANA_CHECKOUT NEW_ENVIRONMENT" >&2
  exit 2
fi

kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
apollo_checkout=$(git -C "$kit" rev-parse --show-toplevel)
apollo_revision=$(git -C "$apollo_checkout" rev-parse HEAD)
core_checkout=$1
diana_checkout=$2
environment=$3
build_python=${BIO_BUILD_PYTHON:-python3.11}
source "$kit/source_setup.sh"
diana_revision=$source_diana_revision

unset PYTHONPATH PYTHONHOME
check_build_python "$build_python"
if [[ -v PIP_CONSTRAINT || -v PIP_BUILD_CONSTRAINT || -v PIP_TARGET || -v PIP_PREFIX ]]; then
  echo "Install the Bio source candidate in a clean shell without external pip constraints or target overrides." >&2
  exit 2
fi
for tool in git npm tar; do
  command -v "$tool" >/dev/null || { echo "Missing required command: $tool" >&2; exit 2; }
done
if [[ -e $environment || -L $environment ]]; then
  echo "Environment already exists: $environment" >&2
  exit 2
fi

staging=$(mktemp -d)
created_environment=false
complete=false
cleanup() {
  rm -rf -- "$staging"
  if "$created_environment" && ! "$complete"; then
    rm -rf -- "$environment"
  fi
}
trap cleanup EXIT
build_source_wheels "$staging" "$staging/wheels"

mkdir -- "$environment"
created_environment=true
environment=$(cd -- "$environment" && pwd)
"$build_python" -m venv "$environment"
python="$environment/bin/python"
providers=("$staging/wheels/"*.whl)
"$python" -m pip --disable-pip-version-check install "${providers[@]}" \
  --requirement "$kit/requirements.txt" --constraint "$kit/constraints.txt"
"$python" -m pip check

tools="$environment/share/alphaapollo-bio"
install_node_tools "$tools"
ln -s -- ../share/alphaapollo-bio/node/node_modules/node-linux-x64/bin/node "$environment/bin/node"
ln -s -- ../share/alphaapollo-bio/pi/node_modules/.bin/pi "$environment/bin/pi"
"$environment/bin/node" --version
PATH="$environment/bin:$PATH" "$environment/bin/pi" --version
write_source_revisions "$tools/source-revisions.txt"
complete=true
