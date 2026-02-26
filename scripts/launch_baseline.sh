#!/bin/bash
# Launch a single-instance vLLM baseline for correctness comparison.
# Usage: ./scripts/launch_baseline.sh [--model MODEL] [--port PORT] [--gpu GPU_ID]
set -e

MODEL=${MODEL:-"Qwen/Qwen3-0.6B"}
PORT=${PORT:-8000}
GPU_ID=${GPU_ID:-0}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.4}
BLOCK_SIZE=${BLOCK_SIZE:-128}

while [[ $# -gt 0 ]]; do
  case $1 in
    --model) MODEL="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --gpu) GPU_ID="$2"; shift 2 ;;
    --gpu-memory-utilization) GPU_MEMORY_UTILIZATION="$2"; shift 2 ;;
    *) echo "Unknown option $1"; exit 1 ;;
  esac
done

VLLM_DIR="$(cd "$(dirname "$0")/../vllm" && pwd)"

echo "=== Launching baseline vLLM instance ==="
echo "Model: $MODEL"
echo "Port: $PORT"
echo "GPU: $GPU_ID"

CUDA_VISIBLE_DEVICES=$GPU_ID \
  python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --port "$PORT" \
  --enforce-eager \
  --block-size "$BLOCK_SIZE" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
