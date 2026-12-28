#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:?usage: serve_2xspark.sh <up|down|status> [port]}"
PORT="${2:-8888}"

# Two-node NVIDIA DGX Spark (GB10 SM12.1, 128 GB unified each) launcher over
# dual-rail 200 GbE ConnectX-7 RoCE RDMA. Run from Rank 0 (head node).
TF_BIN="${TF_BIN:-$HOME/bin/tensorfold-native}"
MODEL="${MODEL:-$HOME/models/Ling-3.3-flash-FITQ2-2.5bpw}"
DRAFTER="${DRAFTER:-$HOME/models/Ling-3.3-flash-dspark}"
NAME="${NAME:-Ling-3.3-flash-FITQ2-2.5bpw-fp8bb}"

MASTER_IP="${MASTER_IP:-10.0.0.20}"
WORKER_SSH="${WORKER_SSH:-10.0.0.30}"
MASTER_PORT="${MASTER_PORT:-29500}"
BIND_HOST="${BIND_HOST:-0.0.0.0}"

# Dual-rail QSFP ConnectX-7 RoCE defaults on DGX Spark (adjust if your HCAs differ).
NCCL_IFACE="${NCCL_IFACE:-enp1s0f1np1}"
ROCE_HCAS="${ROCE_HCAS:-rocep1s0f1,roceP2p1s0f1}"

CONTEXT="${CONTEXT:-262144}"
PARALLEL="${PARALLEL:-1}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-0}"
VISION="${VISION:-1}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-600}"

RANK_SECRET_FILE="${TF_RANK_SECRET_FILE:-$HOME/.config/tensorfold-ling33-rank.secret}"
API_KEY_FILE="${API_KEY_FILE:-}"
LOG_R0="${LOG_R0:-$HOME/ling33-fitq2-2p5-r0.log}"
LOG_R1="${LOG_R1:-$HOME/ling33-fitq2-2p5-r1.log}"

ensure_secret() {
  if [ ! -f "$RANK_SECRET_FILE" ]; then
    mkdir -p "$(dirname "$RANK_SECRET_FILE")"
    umask 077
    openssl rand -hex 32 > "$RANK_SECRET_FILE"
  fi
  ssh "$WORKER_SSH" "mkdir -p \"$(dirname "$RANK_SECRET_FILE")\""
  scp -q "$RANK_SECRET_FILE" "${WORKER_SSH}:${RANK_SECRET_FILE}"
  ssh "$WORKER_SSH" "chmod 600 \"$RANK_SECRET_FILE\""
}

build_env() {
  local rank="$1"
  local env_str="NCCL_SOCKET_IFNAME=${NCCL_IFACE} NCCL_IB_HCA=${ROCE_HCAS} TF_ROCE=1 TF_ROCE_HCA=${ROCE_HCAS} NCCL_COMM_ID=${MASTER_IP}:${MASTER_PORT} TF_LING_WORLD=2 TF_LING_RANK=${rank} TF_RANK_SECRET_FILE=${RANK_SECRET_FILE} CUDA_MODULE_LOADING=LAZY"
  if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
    env_str="TENSORFOLD_API_KEY=${TENSORFOLD_API_KEY} ${env_str}"
  fi
  if [ -n "${EXTRA_ENV:-}" ]; then
    env_str="${env_str} ${EXTRA_ENV}"
  fi
  echo "$env_str"
}

build_args() {
  local host_bind="$1"
  local args="serve ${MODEL} --name ${NAME} --drafter ${DRAFTER} --rank-secret ${RANK_SECRET_FILE} --context ${CONTEXT} --parallel ${PARALLEL} --prompt-cache-gib ${PROMPT_CACHE_GIB} --host ${host_bind} --port ${PORT} --no-update-check"
  if [ "$VISION" = "1" ]; then
    args="${args} --vision"
  fi
  if [ -n "$API_KEY_FILE" ]; then
    args="${args} --api-key-file ${API_KEY_FILE}"
  fi
  echo "$args"
}

case "$ACTION" in
  up)
    pkill -9 tensorfold-native 2>/dev/null || true
    ssh "$WORKER_SSH" "pkill -9 tensorfold-native 2>/dev/null || true"
    sleep 1
    ensure_secret

    R0_ENV="$(build_env 0)"
    R1_ENV="$(build_env 1)"
    R0_ARGS="$(build_args "$BIND_HOST")"
    R1_ARGS="$(build_args 127.0.0.1)"

    ssh "$WORKER_SSH" "nohup env ${R1_ENV} ${TF_BIN} ${R1_ARGS} > ${LOG_R1} 2>&1 < /dev/null &"
    sleep 1
    nohup env ${R0_ENV} ${TF_BIN} ${R0_ARGS} > "${LOG_R0}" 2>&1 < /dev/null &

    for i in $(seq 1 "$HEALTH_TIMEOUT"); do
      if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "${NAME} ready on ${BIND_HOST}:${PORT} in ${i}s"
        exit 0
      fi
      sleep 1
    done
    echo "${NAME} timed out waiting for health on :${PORT}" >&2
    tail -n 30 "${LOG_R0}" >&2 || true
    exit 1
    ;;
  down)
    pkill -9 tensorfold-native 2>/dev/null || true
    ssh "$WORKER_SSH" "pkill -9 tensorfold-native 2>/dev/null || true"
    echo "${NAME} stopped on both ranks"
    ;;
  status)
    curl -sf -m 2 "http://127.0.0.1:${PORT}/health" && echo ""
    if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
      curl -sf -m 2 -H "Authorization: Bearer ${TENSORFOLD_API_KEY}" "http://127.0.0.1:${PORT}/v1/models" && echo ""
    elif [ -n "$API_KEY_FILE" ] && [ -f "$API_KEY_FILE" ]; then
      curl -sf -m 2 -H "Authorization: Bearer $(cat "$API_KEY_FILE")" "http://127.0.0.1:${PORT}/v1/models" && echo ""
    else
      curl -sf -m 2 "http://127.0.0.1:${PORT}/v1/models" && echo ""
    fi
    ;;
  *)
    echo "usage: serve_2xspark.sh <up|down|status> [port]" >&2
    exit 2
    ;;
esac
