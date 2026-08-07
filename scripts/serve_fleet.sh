#!/usr/bin/env bash
# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

# A small, real two-model fleet for A100-2.  Each GPU hosts one replica of
# each model, so losing either GPU still leaves both model classes available.
# Every setting can be overridden without editing this file.
PYTHON_BIN="${PYTHON_BIN:-/data/xuan/envs/alphaapollo/bin/python}"
ROUTER_BIN="${ROUTER_BIN:-/data/tian/envs/alphaapollo-router/bin/vllm-router}"
MODEL_4B_PATH="${MODEL_4B_PATH:-/data/ruiqiu/models/Qwen3-4B-Instruct-2507}"
MODEL_8B_PATH="${MODEL_8B_PATH:-/data/zongze/models/Qwen3-8B}"
MODEL_4B_NAME="${MODEL_4B_NAME:-qwen3_4b_inst}"
MODEL_8B_NAME="${MODEL_8B_NAME:-qwen3_8b_reasoning}"
GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-3}"
MODEL_4B_GPU_UTIL="${MODEL_4B_GPU_UTIL:-0.30}"
MODEL_8B_GPU_UTIL="${MODEL_8B_GPU_UTIL:-0.48}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
MIN_FREE_MIB="${MIN_FREE_MIB:-36000}"
START_TIMEOUT_S="${START_TIMEOUT_S:-720}"

PORT_4B_A="${PORT_4B_A:-18100}"
PORT_4B_B="${PORT_4B_B:-18101}"
PORT_8B_A="${PORT_8B_A:-18110}"
PORT_8B_B="${PORT_8B_B:-18111}"
PORT_4B_L2="${PORT_4B_L2:-18200}"
PORT_8B_L2="${PORT_8B_L2:-18201}"
PORT_4B_METRICS="${PORT_4B_METRICS:-19200}"
PORT_8B_METRICS="${PORT_8B_METRICS:-19201}"

STATE_DIR="${FLEET_STATE_DIR:-/data/tian/alphaapollo-fleet}"
LOG_DIR="$STATE_DIR/logs"
PID_DIR="$STATE_DIR/pids"

say() { printf '[fleet] %s\n' "$*"; }
die() { printf '[fleet] ERROR: %s\n' "$*" >&2; exit 1; }

pid_file() { printf '%s/%s.pid' "$PID_DIR" "$1"; }

is_running() {
  local file pid recorded_start current_start
  file="$(pid_file "$1")"
  [[ -s "$file" ]] || return 1
  read -r pid recorded_start <"$file"
  [[ "$pid" =~ ^[0-9]+$ && "$recorded_start" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  current_start="$(awk '{print $22}' "/proc/$pid/stat" 2>/dev/null || true)"
  [[ "$current_start" == "$recorded_start" ]]
}

record_pid() {
  local service="$1" pid="$2" started
  started="$(awk '{print $22}' "/proc/$pid/stat")"
  printf '%s %s\n' "$pid" "$started" >"$(pid_file "$service")"
}

assert_port_free() {
  local port="$1"
  if ss -H -ltn "sport = :$port" | grep -q .; then
    die "TCP port $port is already in use"
  fi
}

model_is_ready() {
  local port="$1" expected="$2"
  "$PYTHON_BIN" - "$port" "$expected" <<'PY'
import json
import sys
import urllib.request

port, expected = sys.argv[1:]
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as response:
        payload = json.load(response)
except Exception:
    raise SystemExit(1)
ids = {row.get("id") for row in payload.get("data", [])}
raise SystemExit(0 if expected in ids else 1)
PY
}

wait_model() {
  local name="$1" port="$2" expected="$3" waited=0
  say "waiting for $name on :$port (expecting model id $expected)"
  while (( waited < START_TIMEOUT_S )); do
    if model_is_ready "$port" "$expected"; then
      say "$name is ready"
      return 0
    fi
    if ! is_running "$name"; then
      tail -n 40 "$LOG_DIR/$name.log" >&2 || true
      die "$name exited before becoming ready"
    fi
    sleep 5
    waited=$((waited + 5))
  done
  tail -n 40 "$LOG_DIR/$name.log" >&2 || true
  die "$name did not become ready in ${START_TIMEOUT_S}s"
}

launch_vllm() {
  local service="$1" gpu="$2" path="$3" model="$4" port="$5" util="$6"
  say "starting $service: gpu=$gpu port=$port model=$model util=$util"
  CUDA_VISIBLE_DEVICES="$gpu" setsid "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
    --host 127.0.0.1 \
    --port "$port" \
    --model "$path" \
    --served-model-name "$model" \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --gpu-memory-utilization "$util" \
    --max-model-len "$MAX_MODEL_LEN" \
    --enforce-eager \
    --disable-log-requests \
    >"$LOG_DIR/$service.log" 2>&1 </dev/null &
  record_pid "$service" "$!"
}

launch_router() {
  local service="$1" port="$2" metrics="$3" worker_a="$4" worker_b="$5"
  say "starting $service: port=$port workers=:$worker_a,:$worker_b"
  setsid "$ROUTER_BIN" \
    --host 127.0.0.1 \
    --port "$port" \
    --worker-urls "http://127.0.0.1:$worker_a" "http://127.0.0.1:$worker_b" \
    --policy round_robin \
    --prometheus-host 127.0.0.1 \
    --prometheus-port "$metrics" \
    >"$LOG_DIR/$service.log" 2>&1 </dev/null &
  record_pid "$service" "$!"
}

stop_one() {
  local service="$1" file pid _recorded_start pgid
  file="$(pid_file "$service")"
  [[ -s "$file" ]] || return 0
  read -r pid _recorded_start <"$file"
  if is_running "$service"; then
    say "stopping $service (pid $pid)"
    pgid="$(ps -o pgid= -p "$pid" | tr -d ' ')"
    if [[ "$pgid" == "$pid" ]]; then
      kill -- "-$pgid" 2>/dev/null || true
    else
      kill "$pid" 2>/dev/null || true
    fi
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
      say "$service did not stop after 30s; sending SIGKILL to its process group"
      if [[ "$pgid" == "$pid" ]]; then
        kill -KILL -- "-$pgid" 2>/dev/null || true
      else
        kill -KILL "$pid" 2>/dev/null || true
      fi
    fi
  fi
  rm -f "$file"
}

stop_fleet() {
  mkdir -p "$PID_DIR"
  stop_one router-8b
  stop_one router-4b
  stop_one vllm-4b-b
  stop_one vllm-4b-a
  stop_one vllm-8b-b
  stop_one vllm-8b-a
}

preflight() {
  [[ -x "$PYTHON_BIN" ]] || die "PYTHON_BIN is not executable: $PYTHON_BIN"
  [[ -x "$ROUTER_BIN" ]] || die "ROUTER_BIN is not executable: $ROUTER_BIN"
  [[ -r "$MODEL_4B_PATH/config.json" ]] || die "4B model is unreadable: $MODEL_4B_PATH"
  [[ -r "$MODEL_8B_PATH/config.json" ]] || die "8B model is unreadable: $MODEL_8B_PATH"
  [[ "$GPU_A" != "$GPU_B" ]] || die "GPU_A and GPU_B must be different"

  local port
  for port in "$PORT_4B_A" "$PORT_4B_B" "$PORT_8B_A" "$PORT_8B_B" \
              "$PORT_4B_L2" "$PORT_8B_L2" "$PORT_4B_METRICS" "$PORT_8B_METRICS"; do
    assert_port_free "$port"
  done

  if [[ "${SKIP_GPU_PREFLIGHT:-0}" != 1 ]]; then
    local gpu free
    for gpu in "$GPU_A" "$GPU_B"; do
      free="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, -v gpu="$gpu" '$1 + 0 == gpu {gsub(/ /, "", $2); print $2}')"
      [[ "$free" =~ ^[0-9]+$ ]] || die "could not read free memory for GPU $gpu"
      (( free >= MIN_FREE_MIB )) || die "GPU $gpu has ${free} MiB free; need at least ${MIN_FREE_MIB} MiB"
    done
  fi
}

start_fleet() {
  mkdir -p "$LOG_DIR" "$PID_DIR"
  preflight
  trap 'say "start failed; stopping services created by this script"; stop_fleet' ERR INT TERM

  # Load the larger replicas first, then fill the remaining memory with 4B.
  launch_vllm vllm-8b-a "$GPU_A" "$MODEL_8B_PATH" "$MODEL_8B_NAME" "$PORT_8B_A" "$MODEL_8B_GPU_UTIL"
  wait_model vllm-8b-a "$PORT_8B_A" "$MODEL_8B_NAME"
  launch_vllm vllm-8b-b "$GPU_B" "$MODEL_8B_PATH" "$MODEL_8B_NAME" "$PORT_8B_B" "$MODEL_8B_GPU_UTIL"
  wait_model vllm-8b-b "$PORT_8B_B" "$MODEL_8B_NAME"
  launch_vllm vllm-4b-a "$GPU_A" "$MODEL_4B_PATH" "$MODEL_4B_NAME" "$PORT_4B_A" "$MODEL_4B_GPU_UTIL"
  wait_model vllm-4b-a "$PORT_4B_A" "$MODEL_4B_NAME"
  launch_vllm vllm-4b-b "$GPU_B" "$MODEL_4B_PATH" "$MODEL_4B_NAME" "$PORT_4B_B" "$MODEL_4B_GPU_UTIL"
  wait_model vllm-4b-b "$PORT_4B_B" "$MODEL_4B_NAME"

  launch_router router-4b "$PORT_4B_L2" "$PORT_4B_METRICS" "$PORT_4B_A" "$PORT_4B_B"
  wait_model router-4b "$PORT_4B_L2" "$MODEL_4B_NAME"
  launch_router router-8b "$PORT_8B_L2" "$PORT_8B_METRICS" "$PORT_8B_A" "$PORT_8B_B"
  wait_model router-8b "$PORT_8B_L2" "$MODEL_8B_NAME"

  trap - ERR INT TERM
  say "fleet is ready; run: $PYTHON_BIN scripts/fleet_health.py --fleet config/examples/generation_fleet_a100_2.json"
}

status_fleet() {
  local service
  for service in vllm-8b-a vllm-8b-b vllm-4b-a vllm-4b-b router-4b router-8b; do
    if is_running "$service"; then
      read -r pid _ <"$(pid_file "$service")"
      printf '%-14s RUNNING pid=%s\n' "$service" "$pid"
    else
      printf '%-14s STOPPED\n' "$service"
    fi
  done
}

case "${1:-start}" in
  start) start_fleet ;;
  stop) stop_fleet ;;
  restart) stop_fleet; start_fleet ;;
  status) status_fleet ;;
  *) echo "usage: $0 {start|stop|restart|status}" >&2; exit 2 ;;
esac
