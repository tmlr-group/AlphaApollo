#!/usr/bin/env bash
# Install the offline Linux x86-64 Bio source candidate into a fresh environment.
set -euo pipefail

if [[ $# != 2 ]]; then
  echo "Usage: $0 BUNDLE_DIRECTORY NEW_ENVIRONMENT" >&2
  exit 2
fi

bundle=$(cd -- "$1" && pwd)
environment=$2
base_python=${BIO_BUILD_PYTHON:-python3.11}
if [[ -e $environment || -L $environment ]]; then
  echo "Environment already exists: $environment" >&2
  exit 2
fi
if [[ -v PIP_CONSTRAINT || -v PIP_TARGET || -v PIP_PREFIX ]]; then
  echo "Install the Bio source candidate in a clean shell without external pip constraints or target overrides." >&2
  exit 2
fi
unset PYTHONPATH PYTHONHOME
"$base_python" -c '
import platform
import sys
if sys.version_info[:2] != (3, 11) or platform.system() != "Linux" or platform.machine() != "x86_64":
    raise SystemExit("The Bio bundle requires Python 3.11 on Linux x86-64.")
'
(
  cd -- "$bundle"
  sha256sum --quiet --check SHA256SUMS
)
"$base_python" -m venv "$environment"
"$environment/bin/python" -m pip --disable-pip-version-check install \
  --no-index --find-links "$bundle/wheelhouse" \
  --requirement "$bundle/requirements.txt" --constraint "$bundle/constraints.txt"
"$environment/bin/python" -m pip check
ln -s -- "$bundle/node/node_modules/node-linux-x64/bin/node" "$environment/bin/node"
ln -s -- "$bundle/pi/node_modules/.bin/pi" "$environment/bin/pi"
"$environment/bin/node" --version
PATH="$environment/bin:$PATH" "$environment/bin/pi" --version
