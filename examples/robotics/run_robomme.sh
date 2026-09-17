#!/usr/bin/env bash
set -euo pipefail

die() { echo "run_robomme.sh: $*" >&2; exit 2; }
value() { [[ -n "${2-}" && "$2" != -* ]] || die "$1 requires a value"; }
require() { [[ -n "${!1:-}" ]] || die "$1 is required"; }
usage() {
  cat <<'EOF'
Usage: run_robomme.sh [--driver direct|alphaapollo|pi] [options]

Run diagnostic RoboMME through the existing evaluator, external MME service
and remote v2 simulator worker. Default coverage is all 800 public-test episodes.

  --driver NAME             direct (default), alphaapollo or pi
  --suite NAME              counting, permanence, reference or imitation; repeatable
  --task SUITE:INDEX:NAME    restrict tasks; repeatable; derives suites if omitted
  --rollout INDEX           restrict fixed episode indices 0..49; repeatable
  --dataset-format FORMAT  parquet (default) or jsonl; must match prepared files
  --mme-host HOST           external MME host (default 127.0.0.1)
  --mme-port PORT           external MME port (default 8011)
  --dry-run                 print the exact command; no service or model requests
  -h, --help                show this help

Required environment:
  ALPHAAPOLLO_ROBOMME_DATASET         prepared robomme_public_test/v1 build directory
  ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT  evaluator artifact store
  ALPHAAPOLLO_ROBOTICS_RUN_DIR        fresh output directory
Optional environment:
  ALPHAAPOLLO_ROBOMME_ENDPOINT        worker URL (default http://127.0.0.1:8080)
  ALPHAAPOLLO_PYTHON                  evaluator Python executable (default python)
AlphaApollo Agent also requires ALPHAAPOLLO_AGENT_BASE_URL and ALPHAAPOLLO_AGENT_MODEL.
Its optional ALPHAAPOLLO_AGENT_API_KEY is read from the environment, never argv.
Pi requires ALPHAAPOLLO_AGENT_MODEL, ALPHAAPOLLO_PI_PROVIDER and an authenticated pi CLI.

Prepare dependencies and services separately in their own runtimes:
  python -m alphaapollo.data_preprocess.robotics.prepare_robomme --source CHECKOUT --output-root DATA
  python -m alphaapollo.common.execution.robotics.worker --backend robomme --artifacts WORKER_STORE
  OPENPI_DATA_HOME=CACHE python -m alphaapollo.common.generation.vla.mme \
    --checkout POLICY_CHECKOUT --checkpoint CHECKPOINT/79999 --archive 79999.zip
The MME cache must already contain big_vision/paligemma_tokenizer.model.
The model service validates the fixed official archive and all loaded params/assets.

Example subset:
  ./examples/robotics/run_robomme.sh --task counting:0:PickXtimes --rollout 0
EOF
}

driver=direct
format=parquet
host=127.0.0.1
port=8011
dry=0
tasks=()
suites=()
rollouts=()
while (( $# )); do
  case "$1" in
    --driver) value "$1" "${2-}"; driver="$2"; shift 2 ;;
    --suite) value "$1" "${2-}"; suites+=("$2"); shift 2 ;;
    --task) value "$1" "${2-}"; tasks+=("$2"); shift 2 ;;
    --rollout) value "$1" "${2-}"; rollouts+=("$2"); shift 2 ;;
    --dataset-format) value "$1" "${2-}"; format="$2"; shift 2 ;;
    --mme-host) value "$1" "${2-}"; host="$2"; shift 2 ;;
    --mme-port) value "$1" "${2-}"; port="$2"; shift 2 ;;
    --dry-run) dry=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option $1; use --help" ;;
  esac
done
case "$driver" in
  direct) leaf=robomme_mme_direct ;;
  alphaapollo) leaf=robomme_mme_agentic ;;
  pi) leaf=robomme_mme_pi_agentic ;;
  *) die "--driver must be direct, alphaapollo or pi" ;;
esac
[[ "$format" == parquet || "$format" == jsonl ]] || die "--dataset-format must be parquet or jsonl"
[[ "$host" =~ ^[A-Za-z0-9._:-]+$ ]] || die "--mme-host must be a host name or IP address"
[[ "$port" =~ ^[0-9]{1,5}$ ]] && (( 10#$port >= 1 && 10#$port <= 65535 )) || die "--mme-port must be 1..65535"
for task in "${tasks[@]}"; do
  [[ "$task" =~ ^(counting|permanence|reference|imitation):[0-3]:[A-Za-z0-9_]+$ ]] || die "invalid --task $task"
done
if (( ${#tasks[@]} && ! ${#suites[@]} )); then
  for task in "${tasks[@]}"; do
    suite="${task%%:*}"
    if [[ " ${suites[*]} " != *" $suite "* ]]; then suites+=("$suite"); fi
  done
fi
for suite in "${suites[@]}"; do
  case "$suite" in counting|permanence|reference|imitation) ;; *) die "invalid --suite $suite" ;; esac
done
for index in "${rollouts[@]}"; do
  [[ "$index" =~ ^(0|[1-9][0-9]?)$ ]] && (( index < 50 )) || die "--rollout must be 0..49"
done
for name in ALPHAAPOLLO_ROBOMME_DATASET ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT ALPHAAPOLLO_ROBOTICS_RUN_DIR; do require "$name"; done
if [[ "$driver" != direct ]]; then require ALPHAAPOLLO_AGENT_MODEL; fi
if [[ "$driver" == alphaapollo ]]; then require ALPHAAPOLLO_AGENT_BASE_URL; fi
if [[ "$driver" == pi ]]; then
  require ALPHAAPOLLO_PI_PROVIDER
  if (( ! dry )); then command -v pi >/dev/null || die "pi CLI is required"; fi
fi
build="$ALPHAAPOLLO_ROBOMME_DATASET"
[[ -f "$build/manifest.json" && -f "$build/public/test.$format" && -f "$build/private/test.$format" ]] || die "prepared build must contain manifest.json and public/private test.$format"
[[ ! -e "$ALPHAAPOLLO_ROBOTICS_RUN_DIR" ]] || die "output directory already exists; choose a fresh run directory"
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
command=("${ALPHAAPOLLO_PYTHON:-python}" -m alphaapollo.workflows.main --config "$root/examples/robotics/configs/runs/$leaf.yaml")
command+=(--set "deployment.options.host=$host" --set "deployment.options.port=$((10#$port))")
command+=(--set "dataset.format=$format" --set "dataset.path=$build/public/test.$format" --set "dataset.task_payload_path=$build/private/test.$format")
if (( ${#tasks[@]} )); then
  printf -v encoded '"%s",' "${tasks[@]}"
  command+=(--set "execution.coverage.tasks=[${encoded%,}]")
fi
if (( ${#suites[@]} )); then
  printf -v encoded '"%s",' "${suites[@]}"
  command+=(--set "execution.coverage.suites=[${encoded%,}]")
fi
if (( ${#rollouts[@]} )); then
  printf -v encoded '%s,' "${rollouts[@]}"
  command+=(--set "execution.coverage.rollouts=[${encoded%,}]")
fi
if (( dry )); then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
cd "$root"
exec "${command[@]}"
