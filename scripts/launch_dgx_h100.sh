#!/bin/bash
# Launch heterogeneous TP decode pool on a single DGX H100 (8x H100 GPUs).
#
# Default GPU partition:
#   Prefill:    GPUs 0-1 (TP=2) - port 8100
#   Decode TP=4: GPUs 4-7        - port 8200
#   Decode TP=1: GPU 2           - port 8300
#   Decode TP=2: GPUs 2-3        - port 8400 (optional)
#   Proxy:       port 8192
#
# KV transfer via P2pNcclConnector (NVSwitch) or NixlConnector with local path.
#
# Usage:
#   ./scripts/launch_dgx_h100.sh                          # Full pool
#   ./scripts/launch_dgx_h100.sh --connector NixlConnector # Use NIXL instead
#   ./scripts/launch_dgx_h100.sh --kill                    # Kill all
#   ./scripts/launch_dgx_h100.sh --eval                    # Run evaluation suite
set -e

MODEL=${MODEL:-"Qwen/Qwen3-0.6B"}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.8}
BLOCK_SIZE=${BLOCK_SIZE:-128}
CONNECTOR=${CONNECTOR:-"NixlConnector"}

PREFILL_GPUS=${PREFILL_GPUS:-"0,1"}
PREFILL_TP=${PREFILL_TP:-2}
PREFILL_PORT=${PREFILL_PORT:-8100}

DECODE_TP4_GPUS=${DECODE_TP4_GPUS:-"4,5,6,7"}
DECODE_TP4_PORT=${DECODE_TP4_PORT:-8200}

DECODE_TP1_GPUS=${DECODE_TP1_GPUS:-"2"}
DECODE_TP1_PORT=${DECODE_TP1_PORT:-8300}

# Optional TP=2 decode lane
DECODE_TP2_GPUS=${DECODE_TP2_GPUS:-"2,3"}
DECODE_TP2_PORT=${DECODE_TP2_PORT:-8400}
ENABLE_TP2=${ENABLE_TP2:-false}

PROXY_PORT=${PROXY_PORT:-8192}

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VLLM_DIR="$PROJECT_DIR/vllm"

KILL_MODE=false
EVAL_MODE=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --kill) KILL_MODE=true; shift ;;
    --eval) EVAL_MODE=true; shift ;;
    --model) MODEL="$2"; shift 2 ;;
    --connector) CONNECTOR="$2"; shift 2 ;;
    --enable-tp2) ENABLE_TP2=true; shift ;;
    *) echo "Unknown option $1"; exit 1 ;;
  esac
done

kill_all() {
  echo "Killing all vLLM and proxy processes..."
  pkill -f "vllm.entrypoints.openai.api_server" || true
  pkill -f "migration_proxy.py" || true
  sleep 2
  echo "Done."
}

wait_for_server() {
  local port=$1
  local max_wait=${2:-600}
  echo "Waiting for server on port $port (timeout ${max_wait}s)..."
  local start_time=$(date +%s)
  while true; do
    if curl -s "http://localhost:$port/health" > /dev/null 2>&1; then
      echo "Server on port $port is ready."
      return 0
    fi
    local elapsed=$(( $(date +%s) - start_time ))
    if [ $elapsed -ge $max_wait ]; then
      echo "ERROR: Server on port $port did not start within ${max_wait}s"
      return 1
    fi
    sleep 2
  done
}

if [ "$KILL_MODE" = true ]; then
  kill_all
  exit 0
fi

# Build connector config
if [ "$CONNECTOR" = "P2pNcclConnector" ]; then
  # P2pNcclConnector for NVSwitch intra-node transfer
  make_kv_config() {
    local role=$1
    local kv_port=$2
    echo "{\"kv_connector\":\"P2pNcclConnector\",\"kv_role\":\"$role\",\"kv_buffer_size\":\"8e9\",\"kv_port\":\"$kv_port\",\"kv_connector_extra_config\":{\"proxy_ip\":\"127.0.0.1\",\"proxy_port\":\"$PROXY_PORT\",\"send_type\":\"PUT_ASYNC\",\"nccl_num_channels\":\"16\"}}"
  }
  PREFILL_KV_CONFIG=$(make_kv_config "kv_producer" 14579)
  DECODE_TP4_KV_CONFIG=$(make_kv_config "kv_consumer" 14580)
  DECODE_TP1_KV_CONFIG=$(make_kv_config "kv_consumer" 14581)
  DECODE_TP2_KV_CONFIG=$(make_kv_config "kv_consumer" 14582)
else
  # NixlConnector for kv_both (works for both producer and consumer)
  KV_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_both"}'
  PREFILL_KV_CONFIG=$KV_CONFIG
  DECODE_TP4_KV_CONFIG=$KV_CONFIG
  DECODE_TP1_KV_CONFIG=$KV_CONFIG
  DECODE_TP2_KV_CONFIG=$KV_CONFIG
fi

kill_all

echo "=== Launching heterogeneous TP decode pool on DGX H100 ==="
echo "Model: $MODEL"
echo "Connector: $CONNECTOR"
echo "Prefill: GPUs $PREFILL_GPUS (TP=$PREFILL_TP)"
echo "Decode TP=4: GPUs $DECODE_TP4_GPUS"
echo "Decode TP=1: GPUs $DECODE_TP1_GPUS"
if [ "$ENABLE_TP2" = true ]; then
  echo "Decode TP=2: GPUs $DECODE_TP2_GPUS"
fi

# Launch Prefill instance
echo ""
echo "--- Starting Prefill (TP=$PREFILL_TP) on GPUs $PREFILL_GPUS ---"
VLLM_KV_CACHE_LAYOUT='HND' \
UCX_NET_DEVICES=all \
VLLM_NIXL_SIDE_CHANNEL_PORT=5559 \
CUDA_VISIBLE_DEVICES=$PREFILL_GPUS \
  nohup python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --port "$PREFILL_PORT" \
  --enforce-eager \
  --block-size "$BLOCK_SIZE" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --tensor-parallel-size "$PREFILL_TP" \
  --kv-transfer-config "$PREFILL_KV_CONFIG" \
  > /tmp/vllm_prefill.log 2>&1 &
echo "Prefill PID: $!"

# Launch Decode TP=4
echo ""
echo "--- Starting Decode TP=4 on GPUs $DECODE_TP4_GPUS ---"
VLLM_KV_CACHE_LAYOUT='HND' \
UCX_NET_DEVICES=all \
VLLM_NIXL_SIDE_CHANNEL_PORT=5659 \
CUDA_VISIBLE_DEVICES=$DECODE_TP4_GPUS \
  nohup python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --port "$DECODE_TP4_PORT" \
  --enforce-eager \
  --block-size "$BLOCK_SIZE" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --tensor-parallel-size 4 \
  --kv-transfer-config "$DECODE_TP4_KV_CONFIG" \
  > /tmp/vllm_decode_tp4.log 2>&1 &
echo "Decode TP=4 PID: $!"

# Launch Decode TP=1
echo ""
echo "--- Starting Decode TP=1 on GPUs $DECODE_TP1_GPUS ---"
VLLM_KV_CACHE_LAYOUT='HND' \
UCX_NET_DEVICES=all \
VLLM_NIXL_SIDE_CHANNEL_PORT=5759 \
CUDA_VISIBLE_DEVICES=$DECODE_TP1_GPUS \
  nohup python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --port "$DECODE_TP1_PORT" \
  --enforce-eager \
  --block-size "$BLOCK_SIZE" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --tensor-parallel-size 1 \
  --kv-transfer-config "$DECODE_TP1_KV_CONFIG" \
  > /tmp/vllm_decode_tp1.log 2>&1 &
echo "Decode TP=1 PID: $!"

# Optional: Launch Decode TP=2
if [ "$ENABLE_TP2" = true ]; then
  echo ""
  echo "--- Starting Decode TP=2 on GPUs $DECODE_TP2_GPUS ---"
  VLLM_KV_CACHE_LAYOUT='HND' \
  UCX_NET_DEVICES=all \
  VLLM_NIXL_SIDE_CHANNEL_PORT=5859 \
  CUDA_VISIBLE_DEVICES=$DECODE_TP2_GPUS \
    nohup python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --port "$DECODE_TP2_PORT" \
    --enforce-eager \
    --block-size "$BLOCK_SIZE" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --tensor-parallel-size 2 \
    --kv-transfer-config "$DECODE_TP2_KV_CONFIG" \
    > /tmp/vllm_decode_tp2.log 2>&1 &
  echo "Decode TP=2 PID: $!"
fi

# Wait for all servers
wait_for_server "$PREFILL_PORT"
wait_for_server "$DECODE_TP4_PORT"
wait_for_server "$DECODE_TP1_PORT"
if [ "$ENABLE_TP2" = true ]; then
  wait_for_server "$DECODE_TP2_PORT"
fi

# Launch migration proxy
echo ""
echo "--- Starting migration proxy ---"
DECODER_HOSTS="localhost localhost"
DECODER_PORTS="$DECODE_TP1_PORT $DECODE_TP4_PORT"
if [ "$ENABLE_TP2" = true ]; then
  DECODER_HOSTS="localhost localhost localhost"
  DECODER_PORTS="$DECODE_TP1_PORT $DECODE_TP2_PORT $DECODE_TP4_PORT"
fi

python "$PROJECT_DIR/chunked_decoding/migration_proxy.py" \
  --port "$PROXY_PORT" \
  --host "0.0.0.0" \
  --prefiller-hosts localhost \
  --prefiller-ports "$PREFILL_PORT" \
  --decoder-hosts $DECODER_HOSTS \
  --decoder-ports $DECODER_PORTS &
echo "Proxy PID: $!"

sleep 3
echo ""
echo "=== DGX H100 pool launched ==="
echo "Proxy: http://localhost:$PROXY_PORT"
echo "Prefill (TP=$PREFILL_TP): http://localhost:$PREFILL_PORT"
echo "Decode TP=4: http://localhost:$DECODE_TP4_PORT"
echo "Decode TP=1: http://localhost:$DECODE_TP1_PORT"
if [ "$ENABLE_TP2" = true ]; then
  echo "Decode TP=2: http://localhost:$DECODE_TP2_PORT"
fi

if [ "$EVAL_MODE" = true ]; then
  echo ""
  echo "=== Running evaluation suite ==="
  python "$PROJECT_DIR/tests/eval_dgx.py" \
    --proxy-url "http://localhost:$PROXY_PORT" \
    --prefill-url "http://localhost:$PREFILL_PORT" \
    --decode-tp1-url "http://localhost:$DECODE_TP1_PORT" \
    --decode-tp4-url "http://localhost:$DECODE_TP4_PORT" \
    --model "$MODEL"
fi
