#!/usr/bin/env bash
# 用法：bash run.sh {summary|preflight|infer|grade} CONFIG [RUNTIME RUN_ROOT [GRADE_ROOT]]
# infer 只推理并封存预测；grade 单独运行，读取持久化的 test-once ledger。
# 如果在 DAAI 运行，必须先确认登录节点，只在 Slurm compute node 执行本脚本。
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $# -lt 2 ]]; then
  echo 'Usage: run.sh {summary|preflight|infer|grade} CONFIG [RUNTIME RUN_ROOT [GRADE_ROOT]]' >&2
  exit 2
fi
stage=$1
config=$2
case "$stage" in
  summary)
    exec "${PYTHON:-python}" "$script_dir/run_experiment.py" --config "$config" --summary ;;
  preflight|infer)
    [[ $# -eq 4 ]] || { echo 'Need CONFIG RUNTIME OUTPUT_ROOT' >&2; exit 2; }
    flags=()
    [[ "$stage" == preflight ]] && flags+=(--preflight)
    exec "${PYTHON:-python}" "$script_dir/run_experiment.py" --config "$config" --runtime "$3" --out "$4" "${flags[@]}" ;;
  grade)
    [[ $# -eq 5 ]] || { echo 'Need CONFIG RUNTIME RUN_ROOT GRADE_ROOT' >&2; exit 2; }
    exec "${PYTHON:-python}" "$script_dir/grade_experiment.py" --config "$config" --runtime "$3" --run "$4" --out "$5" ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
