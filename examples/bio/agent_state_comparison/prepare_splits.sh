#!/usr/bin/env bash
# Run in a compute environment that provides alphacore_cli.evaluation.bio_perturbhd. Imports the official split; never randomly splits single cells.
# The official manifest keeps all cells, sgRNAs, and replicates of one perturbation in the same partition.
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo 'Usage: bash prepare_splits.sh OFFICIAL_ARCHIVE OUTPUT_ROOT' >&2
  exit 2
fi
# PYTHON may point to the interpreter of a real STATE environment; the path may contain spaces.
exec "${PYTHON:-python}" -m alphacore_cli.evaluation.bio_perturbhd build splits \
  --archive "$1" --output-root "$2"
