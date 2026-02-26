# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This project implements **decode-stage request migration** for vLLM, enabling requests to move between serving instances with different tensor parallelism (TP) configurations during the decode phase. The vLLM fork lives in the `vllm/` subdirectory.

**Target architecture**: A single DGX H100 running prefill + heterogeneous decode instances (TP=1, TP=2, TP=4) with dynamic migration based on context length growth.

**Dev environment**: Two GH200 nodes (1 GPU each) at 10.164.60.10 and 10.164.60.11, connected via InfiniBand, shared home directory. Test model: Qwen3-0.6B.

## Repository Structure

- `vllm/` — vLLM fork (git@github.com:Yufeng98/vllm.git, latest main)
- `chunked_decoding/` — Migration-specific code (proxy, controller, state schema)
- `scripts/` — Launch scripts for GH200 deployment
- `tests/` — Correctness tests
- `plan.md` — Structured implementation plan
- `task.md` — Original design draft

## Key Commands

```bash
# Launch single-instance baseline
./scripts/launch_baseline.sh --model Qwen/Qwen3-0.6B --port 8000

# Launch 2-instance disagg (Prefill + Decode) across GH200 nodes
./scripts/launch_disagg_gh200.sh

# Launch 3-instance (Prefill + Decode1 + Decode2) for migration testing
./scripts/launch_disagg_gh200.sh --three-instance

# Kill all instances
./scripts/launch_disagg_gh200.sh --kill

# Run golden correctness test (baseline)
python tests/test_golden_correctness.py --mode baseline --url http://localhost:8000

# Run golden correctness test (disagg comparison)
python tests/test_golden_correctness.py --mode disagg --url http://localhost:8192

# Run migration controller (offline harness)
python chunked_decoding/migration_controller.py \
  --prefill-url http://10.164.60.10:8100 \
  --decode1-url http://10.164.60.10:8200 \
  --decode2-url http://10.164.60.11:8300 \
  --mode compare-all

# Run migration-aware proxy
python chunked_decoding/migration_proxy.py \
  --prefiller-hosts 10.164.60.10 --prefiller-ports 8100 \
  --decoder-hosts 10.164.60.10 10.164.60.11 --decoder-ports 8200 8300
```

## vLLM KV Transfer Architecture

The key code for disaggregated prefill lives in `vllm/vllm/distributed/kv_transfer/`:

- **Base class**: `kv_connector/v1/base.py` — `KVConnectorBase_V1` with scheduler-side (`get_num_new_matched_tokens`, `update_state_after_alloc`, `build_connector_meta`) and worker-side (`start_load_kv`, `wait_for_layer_load`, `save_kv_layer`) methods.
- **NixlConnector**: `kv_connector/v1/nixl_connector.py` — UCX/IB-based KV transfer. Uses `kv_role: kv_both` to act as both producer and consumer.
- **P2pNcclConnector**: `kv_connector/v1/p2p/p2p_nccl_connector.py` — NCCL-based GPU-to-GPU transfer (for intra-node/NVSwitch).
- **Factory**: `kv_connector/factory.py` — `KVConnectorFactory.create_connector()` instantiates connectors by name.
- **Config**: `vllm/config/kv_transfer.py` — `KVTransferConfig` with `kv_connector`, `kv_role`, `kv_buffer_device`, etc.

**Scheduler integration** (`vllm/v1/core/sched/scheduler.py`):
- Queries connector for externally-cached tokens
- Handles `WAITING_FOR_REMOTE_KVS` request state
- Builds connector metadata per scheduling step

**Proxy pattern**: Prefill sends with `max_tokens=1` and `do_remote_decode=True`. Response includes `kv_transfer_params`. Decode instance uses these params to load KV from prefill.

## Implementation Approach

Decode-stage migration reuses vLLM's KV connector infrastructure:
1. Same-TP migration (TP=1→TP=1): Export KV from Decode1, transfer via connector, import on Decode2
2. TP-mismatch migration: New `TpReshardNixlConnector` that slices KV by head dimension during transfer
3. The migration controller decides when to migrate (configurable checkpoint interval, default 128 tokens)

## NixlConnector Configuration for GH200

```json
{"kv_connector": "NixlConnector", "kv_role": "kv_both"}
```

Environment variables: `VLLM_KV_CACHE_LAYOUT=HND`, `UCX_NET_DEVICES=all`, `VLLM_NIXL_SIDE_CHANNEL_PORT=<port>`
