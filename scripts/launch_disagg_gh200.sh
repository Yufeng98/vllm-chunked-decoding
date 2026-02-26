#!/bin/bash
# Launch disaggregated prefill/decode instances across two GH200 nodes.
#
# Topology:
#   Node 1 (10.164.60.10): Prefill instance (port 8100)
#   Node 2 (10.164.60.11): Decode instance (port 8200)
#   Node 1: Proxy server (port 8192)
#
# For 3-instance migration testing (Prefill + Decode1 + Decode2):
#   Node 1 (10.164.60.10): Prefill (port 8100) + Decode1 (port 8200, time-shared)
#   Node 2 (10.164.60.11): Decode2 (port 8200)
#   Node 1: Proxy (port 8192)
#
# Usage:
#   ./scripts/launch_disagg_gh200.sh                    # 2-instance (P + D)
#   ./scripts/launch_disagg_gh200.sh --three-instance   # 3-instance (P + D1 + D2)
#   ./scripts/launch_disagg_gh200.sh --kill              # Kill all instances
set -e

# Configuration
MODEL=${MODEL:-"Qwen/Qwen3-0.6B"}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.4}
BLOCK_SIZE=${BLOCK_SIZE:-128}

NODE1_IP=${NODE1_IP:-"10.164.60.10"}
NODE2_IP=${NODE2_IP:-"10.164.60.11"}

PREFILL_PORT=${PREFILL_PORT:-8100}
DECODE1_PORT=${DECODE1_PORT:-8200}
DECODE2_PORT=${DECODE2_PORT:-8300}
PROXY_PORT=${PROXY_PORT:-8192}

THREE_INSTANCE=false
KILL_MODE=false

VLLM_DIR="$(cd "$(dirname "$0")/../vllm" && pwd)"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

while [[ $# -gt 0 ]]; do
  case $1 in
    --three-instance) THREE_INSTANCE=true; shift ;;
    --kill) KILL_MODE=true; shift ;;
    --model) MODEL="$2"; shift 2 ;;
    --node1) NODE1_IP="$2"; shift 2 ;;
    --node2) NODE2_IP="$2"; shift 2 ;;
    *) echo "Unknown option $1"; exit 1 ;;
  esac
done

# NixlConnector config (kv_both allows instances to act as both producer/consumer)
KV_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_both"}'

# Common vLLM args
COMMON_ARGS="--model $MODEL --enforce-eager --block-size $BLOCK_SIZE --gpu-memory-utilization $GPU_MEMORY_UTILIZATION --kv-transfer-config '$KV_CONFIG'"

wait_for_server() {
  local host=$1
  local port=$2
  local max_wait=${3:-600}
  echo "Waiting for server at $host:$port (timeout ${max_wait}s)..."
  local start_time=$(date +%s)
  while true; do
    if curl -s "http://$host:$port/health" > /dev/null 2>&1; then
      echo "Server at $host:$port is ready."
      return 0
    fi
    local elapsed=$(( $(date +%s) - start_time ))
    if [ $elapsed -ge $max_wait ]; then
      echo "ERROR: Server at $host:$port did not start within ${max_wait}s"
      return 1
    fi
    sleep 2
  done
}

kill_all() {
  echo "Killing all vLLM and proxy processes..."
  pkill -f "vllm.entrypoints.openai.api_server" || true
  ssh "$NODE2_IP" "pkill -f 'vllm.entrypoints.openai.api_server'" 2>/dev/null || true
  pkill -f "toy_proxy_server.py" || true
  pkill -f "migration_proxy.py" || true
  echo "Done."
}

if [ "$KILL_MODE" = true ]; then
  kill_all
  exit 0
fi

# Ensure clean state
kill_all
sleep 2

echo "=== Launching disaggregated serving on GH200 nodes ==="
echo "Model: $MODEL"
echo "Node 1: $NODE1_IP"
echo "Node 2: $NODE2_IP"
echo "Three-instance mode: $THREE_INSTANCE"

# Launch Prefill instance on Node 1
echo ""
echo "--- Starting Prefill instance on Node 1 ($NODE1_IP:$PREFILL_PORT) ---"
VLLM_KV_CACHE_LAYOUT='HND' \
UCX_NET_DEVICES=all \
VLLM_NIXL_SIDE_CHANNEL_PORT=5559 \
CUDA_VISIBLE_DEVICES=0 \
  nohup python -m vllm.entrypoints.openai.api_server \
  $COMMON_ARGS \
  --port "$PREFILL_PORT" \
  > /tmp/vllm_prefill.log 2>&1 &
echo "Prefill PID: $!"

if [ "$THREE_INSTANCE" = true ]; then
  # 3-instance: Decode1 on Node 1 (time-shared with Prefill), Decode2 on Node 2
  echo ""
  echo "--- Starting Decode1 on Node 1 ($NODE1_IP:$DECODE1_PORT) ---"
  VLLM_KV_CACHE_LAYOUT='HND' \
  UCX_NET_DEVICES=all \
  VLLM_NIXL_SIDE_CHANNEL_PORT=5659 \
  CUDA_VISIBLE_DEVICES=0 \
    nohup python -m vllm.entrypoints.openai.api_server \
    $COMMON_ARGS \
    --port "$DECODE1_PORT" \
    > /tmp/vllm_decode1.log 2>&1 &
  echo "Decode1 PID: $!"

  echo ""
  echo "--- Starting Decode2 on Node 2 ($NODE2_IP:$DECODE2_PORT) ---"
  ssh "$NODE2_IP" "cd $VLLM_DIR && \
    VLLM_KV_CACHE_LAYOUT='HND' \
    UCX_NET_DEVICES=all \
    VLLM_NIXL_SIDE_CHANNEL_PORT=5559 \
    CUDA_VISIBLE_DEVICES=0 \
    nohup python -m vllm.entrypoints.openai.api_server \
    $COMMON_ARGS \
    --port $DECODE2_PORT \
    > /tmp/vllm_decode2.log 2>&1 &"
  echo "Decode2 launched on Node 2"

  # Wait for all servers
  wait_for_server "$NODE1_IP" "$PREFILL_PORT"
  wait_for_server "$NODE1_IP" "$DECODE1_PORT"
  wait_for_server "$NODE2_IP" "$DECODE2_PORT"

  # Launch migration-aware proxy
  echo ""
  echo "--- Starting migration proxy on port $PROXY_PORT ---"
  python "$PROJECT_DIR/chunked_decoding/migration_proxy.py" \
    --port "$PROXY_PORT" \
    --host "0.0.0.0" \
    --prefiller-hosts "$NODE1_IP" \
    --prefiller-ports "$PREFILL_PORT" \
    --decoder-hosts "$NODE1_IP" "$NODE2_IP" \
    --decoder-ports "$DECODE1_PORT" "$DECODE2_PORT" &
  echo "Migration proxy PID: $!"

else
  # 2-instance: Prefill on Node 1, Decode on Node 2
  echo ""
  echo "--- Starting Decode instance on Node 2 ($NODE2_IP:$DECODE1_PORT) ---"
  ssh "$NODE2_IP" "cd $VLLM_DIR && \
    VLLM_KV_CACHE_LAYOUT='HND' \
    UCX_NET_DEVICES=all \
    VLLM_NIXL_SIDE_CHANNEL_PORT=5559 \
    CUDA_VISIBLE_DEVICES=0 \
    nohup python -m vllm.entrypoints.openai.api_server \
    $COMMON_ARGS \
    --port $DECODE1_PORT \
    > /tmp/vllm_decode.log 2>&1 &"
  echo "Decode launched on Node 2"

  # Wait for servers
  wait_for_server "$NODE1_IP" "$PREFILL_PORT"
  wait_for_server "$NODE2_IP" "$DECODE1_PORT"

  # Launch standard proxy
  echo ""
  echo "--- Starting proxy on port $PROXY_PORT ---"
  python "$VLLM_DIR/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py" \
    --port "$PROXY_PORT" \
    --host "0.0.0.0" \
    --prefiller-hosts "$NODE1_IP" \
    --prefiller-ports "$PREFILL_PORT" \
    --decoder-hosts "$NODE2_IP" \
    --decoder-ports "$DECODE1_PORT" &
  echo "Proxy PID: $!"
fi

sleep 3
echo ""
echo "=== All instances launched ==="
echo "Proxy URL: http://$NODE1_IP:$PROXY_PORT"
echo ""
echo "To test: curl http://$NODE1_IP:$PROXY_PORT/healthcheck"
echo "To kill: $0 --kill"
