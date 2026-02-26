#!/bin/bash
# Launch disaggregated prefill/decode instances across two GH200 nodes.
#
# Topology (2-instance, default):
#   Node 1 (10.164.60.10): Prefill instance (port 8100) + Proxy (port 8192)
#   Node 2 (10.164.60.11): Decode instance (port 8200)
#
# Topology (3-instance, --three-instance):
#   Node 1 (10.164.60.10): Prefill (port 8100) + Decode1 (port 8200) + Proxy (port 8192)
#   Node 2 (10.164.60.11): Decode2 (port 8300)
#
# Single-node mode (--single-node): all instances on Node 1 (for testing)
#
# Usage:
#   ./scripts/launch_disagg_gh200.sh                    # 2-instance (P + D)
#   ./scripts/launch_disagg_gh200.sh --three-instance   # 3-instance (P + D1 + D2)
#   ./scripts/launch_disagg_gh200.sh --single-node      # All on node 1
#   ./scripts/launch_disagg_gh200.sh --kill              # Kill all instances
#   ./scripts/launch_disagg_gh200.sh --node2-decode      # Print command for node 2
set -e

# Configuration
MODEL=${MODEL:-"Qwen/Qwen3-0.6B"}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.4}
BLOCK_SIZE=${BLOCK_SIZE:-128}
CONDA_ENV=${CONDA_ENV:-"vllm-chunked"}

NODE1_IP=${NODE1_IP:-"10.164.60.10"}
NODE2_IP=${NODE2_IP:-"10.164.60.11"}

PREFILL_PORT=${PREFILL_PORT:-8100}
DECODE1_PORT=${DECODE1_PORT:-8200}
DECODE2_PORT=${DECODE2_PORT:-8300}
PROXY_PORT=${PROXY_PORT:-8192}

THREE_INSTANCE=false
SINGLE_NODE=false
KILL_MODE=false
NODE2_CMD=false

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VLLM_DIR="$PROJECT_DIR/vllm"

while [[ $# -gt 0 ]]; do
  case $1 in
    --three-instance) THREE_INSTANCE=true; shift ;;
    --single-node) SINGLE_NODE=true; shift ;;
    --kill) KILL_MODE=true; shift ;;
    --node2-decode) NODE2_CMD=true; shift ;;
    --model) MODEL="$2"; shift 2 ;;
    --node1) NODE1_IP="$2"; shift 2 ;;
    --node2) NODE2_IP="$2"; shift 2 ;;
    *) echo "Unknown option $1"; exit 1 ;;
  esac
done

# NixlConnector config (kv_both allows instances to act as both producer/consumer)
KV_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_both"}'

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
  echo "Killing all vLLM and proxy processes on this node..."
  pkill -f "vllm.entrypoints.openai.api_server" || true
  pkill -f "migration_proxy.py" || true
  pkill -f "toy_proxy_server.py" || true
  echo "Done. (Remember to also kill processes on Node 2 if applicable)"
}

launch_vllm_instance() {
  local name=$1
  local port=$2
  local side_channel_port=$3
  local logfile=$4

  echo "--- Starting $name on port $port ---"
  VLLM_KV_CACHE_LAYOUT='HND' \
  UCX_NET_DEVICES=all \
  VLLM_NIXL_SIDE_CHANNEL_PORT=$side_channel_port \
  CUDA_VISIBLE_DEVICES=0 \
    nohup python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --enforce-eager \
    --block-size "$BLOCK_SIZE" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --kv-transfer-config "$KV_CONFIG" \
    --port "$port" \
    > "$logfile" 2>&1 &
  echo "$name PID: $!"
}

if [ "$KILL_MODE" = true ]; then
  kill_all
  exit 0
fi

# Print command to run on Node 2
if [ "$NODE2_CMD" = true ]; then
  echo "Run this on Node 2 ($NODE2_IP):"
  echo ""
  if [ "$THREE_INSTANCE" = true ]; then
    PORT=$DECODE2_PORT
  else
    PORT=$DECODE1_PORT
  fi
  echo "conda activate $CONDA_ENV && \\"
  echo "VLLM_KV_CACHE_LAYOUT='HND' \\"
  echo "UCX_NET_DEVICES=all \\"
  echo "VLLM_NIXL_SIDE_CHANNEL_PORT=5559 \\"
  echo "CUDA_VISIBLE_DEVICES=0 \\"
  echo "  python -m vllm.entrypoints.openai.api_server \\"
  echo "  --model $MODEL \\"
  echo "  --enforce-eager \\"
  echo "  --block-size $BLOCK_SIZE \\"
  echo "  --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \\"
  echo "  --kv-transfer-config '$KV_CONFIG' \\"
  echo "  --port $PORT"
  exit 0
fi

# Ensure clean state
kill_all
sleep 2

echo "=== Launching disaggregated serving on GH200 ==="
echo "Model: $MODEL"
echo "Single-node mode: $SINGLE_NODE"
echo "Three-instance mode: $THREE_INSTANCE"

if [ "$SINGLE_NODE" = true ]; then
  # All instances on this node (for testing without cross-node SSH)
  launch_vllm_instance "Prefill" "$PREFILL_PORT" 5559 /tmp/vllm_prefill.log

  if [ "$THREE_INSTANCE" = true ]; then
    launch_vllm_instance "Decode1" "$DECODE1_PORT" 5659 /tmp/vllm_decode1.log
    launch_vllm_instance "Decode2" "$DECODE2_PORT" 5759 /tmp/vllm_decode2.log

    wait_for_server "localhost" "$PREFILL_PORT"
    wait_for_server "localhost" "$DECODE1_PORT"
    wait_for_server "localhost" "$DECODE2_PORT"

    echo "--- Starting migration proxy on port $PROXY_PORT ---"
    python "$PROJECT_DIR/chunked_decoding/migration_proxy.py" \
      --port "$PROXY_PORT" \
      --host "0.0.0.0" \
      --prefiller-hosts localhost \
      --prefiller-ports "$PREFILL_PORT" \
      --decoder-hosts localhost localhost \
      --decoder-ports "$DECODE1_PORT" "$DECODE2_PORT" &
  else
    launch_vllm_instance "Decode" "$DECODE1_PORT" 5659 /tmp/vllm_decode.log

    wait_for_server "localhost" "$PREFILL_PORT"
    wait_for_server "localhost" "$DECODE1_PORT"

    echo "--- Starting proxy on port $PROXY_PORT ---"
    python "$PROJECT_DIR/chunked_decoding/migration_proxy.py" \
      --port "$PROXY_PORT" \
      --host "0.0.0.0" \
      --prefiller-hosts localhost \
      --prefiller-ports "$PREFILL_PORT" \
      --decoder-hosts localhost \
      --decoder-ports "$DECODE1_PORT" &
  fi

else
  # Cross-node deployment
  launch_vllm_instance "Prefill" "$PREFILL_PORT" 5559 /tmp/vllm_prefill.log

  if [ "$THREE_INSTANCE" = true ]; then
    launch_vllm_instance "Decode1" "$DECODE1_PORT" 5659 /tmp/vllm_decode1.log

    echo ""
    echo "*** MANUAL STEP: Start Decode2 on Node 2 ($NODE2_IP) ***"
    echo "Run: $0 --node2-decode --three-instance"
    echo "Or directly:"
    echo "  conda activate $CONDA_ENV && \\"
    echo "  VLLM_KV_CACHE_LAYOUT='HND' UCX_NET_DEVICES=all \\"
    echo "  VLLM_NIXL_SIDE_CHANNEL_PORT=5559 CUDA_VISIBLE_DEVICES=0 \\"
    echo "  python -m vllm.entrypoints.openai.api_server \\"
    echo "  --model $MODEL --enforce-eager --block-size $BLOCK_SIZE \\"
    echo "  --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \\"
    echo "  --kv-transfer-config '$KV_CONFIG' --port $DECODE2_PORT"
    echo ""

    wait_for_server "$NODE1_IP" "$PREFILL_PORT"
    wait_for_server "$NODE1_IP" "$DECODE1_PORT"
    wait_for_server "$NODE2_IP" "$DECODE2_PORT"

    echo "--- Starting migration proxy on port $PROXY_PORT ---"
    python "$PROJECT_DIR/chunked_decoding/migration_proxy.py" \
      --port "$PROXY_PORT" \
      --host "0.0.0.0" \
      --prefiller-hosts "$NODE1_IP" \
      --prefiller-ports "$PREFILL_PORT" \
      --decoder-hosts "$NODE1_IP" "$NODE2_IP" \
      --decoder-ports "$DECODE1_PORT" "$DECODE2_PORT" &

  else
    echo ""
    echo "*** MANUAL STEP: Start Decode on Node 2 ($NODE2_IP) ***"
    echo "Run: $0 --node2-decode"
    echo "Or directly:"
    echo "  conda activate $CONDA_ENV && \\"
    echo "  VLLM_KV_CACHE_LAYOUT='HND' UCX_NET_DEVICES=all \\"
    echo "  VLLM_NIXL_SIDE_CHANNEL_PORT=5559 CUDA_VISIBLE_DEVICES=0 \\"
    echo "  python -m vllm.entrypoints.openai.api_server \\"
    echo "  --model $MODEL --enforce-eager --block-size $BLOCK_SIZE \\"
    echo "  --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \\"
    echo "  --kv-transfer-config '$KV_CONFIG' --port $DECODE1_PORT"
    echo ""

    wait_for_server "$NODE1_IP" "$PREFILL_PORT"
    wait_for_server "$NODE2_IP" "$DECODE1_PORT"

    echo "--- Starting proxy on port $PROXY_PORT ---"
    python "$PROJECT_DIR/chunked_decoding/migration_proxy.py" \
      --port "$PROXY_PORT" \
      --host "0.0.0.0" \
      --prefiller-hosts "$NODE1_IP" \
      --prefiller-ports "$PREFILL_PORT" \
      --decoder-hosts "$NODE2_IP" \
      --decoder-ports "$DECODE1_PORT" &
  fi
fi

sleep 3
echo ""
echo "=== Instances launched ==="
echo "Proxy URL: http://localhost:$PROXY_PORT"
echo ""
echo "To test: curl http://localhost:$PROXY_PORT/healthcheck"
echo "To kill: $0 --kill"
