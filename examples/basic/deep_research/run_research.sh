#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"
"${AA_PYTHON:-python}" -m examples.basic.deep_research.run \
  --config examples/basic/deep_research/config.yaml "$@"
