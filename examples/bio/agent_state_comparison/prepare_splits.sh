#!/usr/bin/env bash
# 在安装了该 PR 的 compute 环境中运行。导入官方 split；不随机拆单细胞。
# 同一扰动的所有细胞、sgRNA 和实验重复由官方 manifest 保持在同一分区。
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo 'Usage: bash prepare_splits.sh OFFICIAL_ARCHIVE OUTPUT_ROOT' >&2
  exit 2
fi
# PYTHON 可以设为真实 STATE 环境中的解释器；路径可含空格。
exec "${PYTHON:-python}" -m alphaapollo.data_preprocess.bio.perturbhd build splits \
  --archive "$1" --output-root "$2"
