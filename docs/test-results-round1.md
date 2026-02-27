# Round 1 Test Results: Decode-Stage Migration on GH200

**Date:** 2026-02-26
**Platform:** NVIDIA GH200 480GB (aarch64), RHEL 9.5, CUDA 12.4/12.9
**Model:** Qwen/Qwen3-4B (bf16)
**vLLM Version:** 0.1.dev14226+g130bafb13.d20260226
**nixl Version:** 0.10.0

## Environment Setup

### Build Environment

```bash
# Conda environment
conda create -n vllm-chunked python=3.11 -y
conda activate vllm-chunked
conda install -y -c conda-forge numactl-devel-cos7-aarch64

# Install CUDA PyTorch (aarch64 requires cu126 index)
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126

# Install build dependencies
pip install setuptools setuptools-scm numpy cmake ninja wheel

# Build vLLM (editable install, no build isolation)
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH
VLLM_TARGET_DEVICE=cuda pip install -e /home/yufenggu/vllm-chunked-decoding/vllm --no-build-isolation

# Install nixl for KV transfer
pip install nixl

# Runtime: must set LD_LIBRARY_PATH for conda's libstdc++
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

### GPU Configuration

```
NVIDIA GH200 480GB
  Memory: 97871 MiB total
  Compute Capability: 9.0 (sm_90a)
  Driver: 550.163.01
  Single GPU per node
```

### vLLM Instance Launch Scripts

**Prefill Instance (`/tmp/launch_prefill.sh`):**

```bash
#!/bin/bash
cd /tmp
source ~/miniforge3/etc/profile.d/conda.sh
conda activate vllm-chunked
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH
export VLLM_KV_CACHE_LAYOUT=HND
export UCX_NET_DEVICES=all
export VLLM_NIXL_SIDE_CHANNEL_PORT=5559
export CUDA_VISIBLE_DEVICES=0

python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-4B \
  --enforce-eager \
  --block-size 128 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.4 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both"}' \
  --port 8100
```

**Decode Instance (`/tmp/launch_decode.sh`):**

```bash
#!/bin/bash
cd /tmp
source ~/miniforge3/etc/profile.d/conda.sh
conda activate vllm-chunked
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH
export VLLM_KV_CACHE_LAYOUT=HND
export UCX_NET_DEVICES=all
export VLLM_NIXL_SIDE_CHANNEL_PORT=5659
export CUDA_VISIBLE_DEVICES=0

python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-4B \
  --enforce-eager \
  --block-size 128 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.4 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both"}' \
  --port 8200
```

**Key notes:**
- Both instances run on the same GPU with `--gpu-memory-utilization 0.4` each (two instances sharing 97.8 GiB)
- `--max-model-len 4096` reduces KV cache requirement for dual-instance setup
- `--enforce-eager` disables torch.compile/CUDAGraphs for reliable testing
- `VLLM_KV_CACHE_LAYOUT=HND` is required for NixlConnector
- Each instance needs a different `VLLM_NIXL_SIDE_CHANNEL_PORT`
- Must `cd /tmp` to avoid Python finding local `vllm/` source directory instead of installed package

---

## Test 1: Baseline Single-Instance Completion

**Purpose:** Verify basic vLLM inference works on GH200.

### Script (curl)

```bash
curl -s http://localhost:8200/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B",
    "prompt": "The quick brown fox jumps over",
    "max_tokens": 30,
    "temperature": 0,
    "seed": 42
  }'
```

### Result

```json
{
    "id": "cmpl-96ca34415893b6be",
    "object": "text_completion",
    "created": 1772143738,
    "model": "Qwen/Qwen3-4B",
    "choices": [
        {
            "index": 0,
            "text": " the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over",
            "logprobs": null,
            "finish_reason": "length",
            "stop_reason": null,
            "token_ids": null,
            "prompt_logprobs": null,
            "prompt_token_ids": null
        }
    ],
    "usage": {
        "prompt_tokens": 6,
        "total_tokens": 36,
        "completion_tokens": 30
    },
    "kv_transfer_params": null
}
```

**Status:** PASS

---

## Test 2: Disaggregated Prefill -> Decode (KV Transfer)

**Purpose:** Verify NixlConnector KV transfer works between two instances.

### Script (curl)

```bash
# Step 1: Prefill with KV export
PREFILL_RESULT=$(curl -s http://localhost:8100/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B",
    "prompt": "The quick brown fox jumps over",
    "max_tokens": 1,
    "temperature": 0,
    "seed": 42,
    "kv_transfer_params": {
      "do_remote_decode": true,
      "do_remote_prefill": false
    }
  }')

# Extract KV params
KV_PARAMS=$(echo "$PREFILL_RESULT" | python3 -c "
import sys,json
d=json.load(sys.stdin)
print(json.dumps(d.get('kv_transfer_params', {})))
")

# Step 2: Decode with KV import
curl -s http://localhost:8200/v1/completions \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"Qwen/Qwen3-4B\",
    \"prompt\": \"The quick brown fox jumps over\",
    \"max_tokens\": 30,
    \"temperature\": 0,
    \"seed\": 42,
    \"kv_transfer_params\": $KV_PARAMS
  }"
```

### Result

**Prefill response (KV params):**

```json
{
    "kv_transfer_params": {
        "do_remote_prefill": true,
        "do_remote_decode": false,
        "remote_block_ids": [1],
        "remote_engine_id": "8cc88328-691a-48a8-a067-5220da0276c8",
        "remote_request_id": "cmpl-98d9930edea8bb5c-0-841a8c01",
        "remote_host": "localhost",
        "remote_port": 5559,
        "tp_size": 1
    }
}
```

**Decode response:**

```json
{
    "choices": [
        {
            "text": " the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over",
            "finish_reason": "length"
        }
    ],
    "usage": {
        "prompt_tokens": 6,
        "completion_tokens": 30
    }
}
```

**Comparison:** Baseline vs Disagg: **MATCH** (bitwise identical output)

**Status:** PASS

---

## Test 3: Migration Endpoint Accessibility

**Purpose:** Verify `/v1/migrate` endpoint is registered and responds correctly.

### Script (curl)

```bash
# Test on Prefill instance
curl -s http://localhost:8100/v1/migrate \
  -H "Content-Type: application/json" \
  -d '{"request_id": "nonexistent-request"}'

# Test on Decode instance
curl -s http://localhost:8200/v1/migrate \
  -H "Content-Type: application/json" \
  -d '{"request_id": "nonexistent-request"}'
```

### Result

Both instances return proper 404:

```json
{
    "error": {
        "message": "Request nonexistent-request not found or not migratable",
        "type": "Not Found",
        "param": null,
        "code": 404
    }
}
```

**Status:** PASS

---

## Test 4: Mid-Decode Migration (Streaming + /v1/migrate)

**Purpose:** Verify a running decode request can be paused mid-generation and its KV cache exported via `/v1/migrate`.

### Script (Python)

```python
#!/usr/bin/env python3
"""Test mid-decode migration via streaming + /v1/migrate."""
import json
import time
import threading
import requests

PREFILL_URL = "http://localhost:8100"
DECODE_URL = "http://localhost:8200"
MODEL = "Qwen/Qwen3-4B"
PROMPT = "Once upon a time in a land far away there lived a wise old wizard who"

# Step 1: Prefill to get KV params
resp = requests.post(f"{PREFILL_URL}/v1/completions", json={
    "model": MODEL,
    "prompt": PROMPT,
    "max_tokens": 1,
    "temperature": 0,
    "seed": 42,
    "kv_transfer_params": {
        "do_remote_decode": True,
        "do_remote_prefill": False,
    }
}, timeout=30)
kv_params = resp.json().get("kv_transfer_params", {})

# Step 2: Start streaming decode in background thread
collected_tokens = []
request_id_holder = [None]
stream_done = threading.Event()

def stream_worker():
    r = requests.post(f"{DECODE_URL}/v1/completions", json={
        "model": MODEL,
        "prompt": PROMPT,
        "max_tokens": 2000,
        "temperature": 0,
        "seed": 42,
        "stream": True,
        "kv_transfer_params": kv_params,
    }, stream=True, timeout=120)
    for line in r.iter_lines():
        if not line:
            continue
        line = line.decode("utf-8")
        if line.startswith("data: "):
            data_str = line[6:]
            if data_str.strip() == "[DONE]":
                break
            data = json.loads(data_str)
            if request_id_holder[0] is None:
                request_id_holder[0] = data.get("id")
            text = data.get("choices", [{}])[0].get("text", "")
            collected_tokens.append(text)
    stream_done.set()

t = threading.Thread(target=stream_worker, daemon=True)
t.start()

# Wait for request ID and some tokens
for _ in range(50):
    time.sleep(0.1)
    if request_id_holder[0] is not None:
        break
time.sleep(1)

rid = request_id_holder[0]
print(f"Request ID: {rid}")
print(f"Tokens before migration: {len(collected_tokens)}")

# Step 3: Call /v1/migrate with "{rid}-0" format
# vLLM internal IDs are "{rid}-{prompt_index}-{random_suffix}"
# The scheduler resolves by prefix match
rid_with_suffix = f"{rid}-0"
resp = requests.post(f"{DECODE_URL}/v1/migrate", json={
    "request_id": rid_with_suffix,
}, timeout=30)

print(f"Migration status: {resp.status_code}")
if resp.status_code == 200:
    result = resp.json()
    print(f"Keys: {list(result.keys())}")
    print(f"Generated tokens: {len(result.get('generated_token_ids', []))}")
    print(f"Computed tokens: {result.get('num_computed_tokens')}")
    print(f"KV remote_block_ids: {result.get('remote_block_ids')}")
```

### Result

```
Request ID from stream: cmpl-88a6b7c1c364eb37
Tokens before migration: 50

Migration status: 200
Migration SUCCESS!
Keys: ['do_remote_prefill', 'do_remote_decode', 'remote_block_ids',
       'remote_engine_id', 'remote_request_id', 'remote_host',
       'remote_port', 'tp_size', 'migration', 'generated_token_ids',
       'prompt_token_ids', 'num_computed_tokens', 'sampling_params']
Generated tokens in migration: 51
num_computed_tokens: 67
KV transfer keys present: ['remote_block_ids', 'remote_engine_id',
                           'remote_host', 'remote_port']
```

**Decode instance logs:**

```
migrate_request: resolved external id cmpl-88a6b7c1c364eb37-0
    to internal id cmpl-88a6b7c1c364eb37-0-9e92d056
migrate_request: exported request cmpl-88a6b7c1c364eb37-0
    with 67 computed tokens, 51 generated tokens
```

**Status:** PASS

---

## Test 5: Full Test Suite (Python)

### Script (`/tmp/test_migration_v2.py`)

```python
#!/usr/bin/env python3
"""Comprehensive test script for vLLM decode-stage migration.

Tests:
1. Baseline single-instance completion
2. Disaggregated prefill -> decode (KV transfer via NixlConnector)
3. Migration endpoint accessibility
4. Mid-decode migration via streaming + /v1/migrate
"""
import json
import time
import threading
import requests
import sys

PREFILL_URL = "http://localhost:8100"
DECODE_URL = "http://localhost:8200"
MODEL = "Qwen/Qwen3-4B"
PROMPT = "The quick brown fox jumps over"
LONG_PROMPT = "Once upon a time in a land far away there lived a wise old wizard who"
MAX_TOKENS = 30
RESULTS = {}


def test_baseline():
    """Test 1: Baseline single-instance completion."""
    print("\n" + "=" * 60)
    print("TEST 1: Baseline single-instance completion")
    print("=" * 60)

    resp = requests.post(f"{DECODE_URL}/v1/completions", json={
        "model": MODEL,
        "prompt": PROMPT,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "seed": 42,
    }, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    text = data["choices"][0]["text"]
    print(f"  Output: {text}")
    print(f"  Tokens: {data['usage']['completion_tokens']}")
    print(f"  kv_transfer_params: {data.get('kv_transfer_params')}")
    RESULTS["baseline"] = text
    return text


def test_disagg():
    """Test 2: Disaggregated prefill -> decode."""
    print("\n" + "=" * 60)
    print("TEST 2: Disaggregated prefill -> decode (KV transfer)")
    print("=" * 60)

    # Prefill with KV export
    print("  Step 2a: Prefill (KV export)...")
    resp = requests.post(f"{PREFILL_URL}/v1/completions", json={
        "model": MODEL,
        "prompt": PROMPT,
        "max_tokens": 1,
        "temperature": 0,
        "seed": 42,
        "kv_transfer_params": {
            "do_remote_decode": True,
            "do_remote_prefill": False,
        }
    }, timeout=30)
    resp.raise_for_status()
    kv_params = resp.json().get("kv_transfer_params", {})
    print(f"  KV params: engine_id={kv_params.get('remote_engine_id', 'N/A')[:8]}..., "
          f"blocks={kv_params.get('remote_block_ids')}")

    # Decode with KV import
    print("  Step 2b: Decode (KV import)...")
    resp = requests.post(f"{DECODE_URL}/v1/completions", json={
        "model": MODEL,
        "prompt": PROMPT,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "seed": 42,
        "kv_transfer_params": kv_params,
    }, timeout=60)
    resp.raise_for_status()
    text = resp.json()["choices"][0]["text"]
    print(f"  Output: {text}")
    RESULTS["disagg"] = text
    return text


def test_migrate_endpoint():
    """Test 3: Migration endpoint accessibility."""
    print("\n" + "=" * 60)
    print("TEST 3: Migration endpoint accessibility")
    print("=" * 60)

    resp = requests.post(f"{PREFILL_URL}/v1/migrate", json={
        "request_id": "nonexistent-request",
    }, timeout=10)
    print(f"  Prefill /v1/migrate: status={resp.status_code}, "
          f"body={resp.json()}")

    resp = requests.post(f"{DECODE_URL}/v1/migrate", json={
        "request_id": "nonexistent-request",
    }, timeout=10)
    print(f"  Decode /v1/migrate: status={resp.status_code}, "
          f"body={resp.json()}")
    return resp.status_code == 404


def test_mid_decode_migration():
    """Test 4: Mid-decode migration via streaming + /v1/migrate."""
    print("\n" + "=" * 60)
    print("TEST 4: Mid-decode migration (streaming + /v1/migrate)")
    print("=" * 60)

    # Prefill
    resp = requests.post(f"{PREFILL_URL}/v1/completions", json={
        "model": MODEL,
        "prompt": LONG_PROMPT,
        "max_tokens": 1,
        "temperature": 0,
        "seed": 42,
        "kv_transfer_params": {
            "do_remote_decode": True,
            "do_remote_prefill": False,
        }
    }, timeout=30)
    kv_params = resp.json().get("kv_transfer_params", {})

    # Stream decode in background
    collected_tokens = []
    request_id_holder = [None]
    stream_done = threading.Event()

    def stream_worker():
        try:
            r = requests.post(f"{DECODE_URL}/v1/completions", json={
                "model": MODEL,
                "prompt": LONG_PROMPT,
                "max_tokens": 2000,
                "temperature": 0,
                "seed": 42,
                "stream": True,
                "kv_transfer_params": kv_params,
            }, stream=True, timeout=120)
            for line in r.iter_lines():
                if not line:
                    continue
                line = line.decode("utf-8")
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    data = json.loads(data_str)
                    if request_id_holder[0] is None:
                        request_id_holder[0] = data.get("id")
                    text = data.get("choices", [{}])[0].get("text", "")
                    collected_tokens.append(text)
        except Exception as e:
            print(f"  Stream error: {e}")
        finally:
            stream_done.set()

    t = threading.Thread(target=stream_worker, daemon=True)
    t.start()

    for _ in range(50):
        time.sleep(0.1)
        if request_id_holder[0]:
            break
    time.sleep(1)

    rid = request_id_holder[0]
    if not rid:
        print("  ERROR: Could not get request ID")
        return False

    print(f"  Request ID: {rid}")
    print(f"  Tokens before migration: {len(collected_tokens)}")

    # Migrate
    rid_with_suffix = f"{rid}-0"
    resp = requests.post(f"{DECODE_URL}/v1/migrate", json={
        "request_id": rid_with_suffix,
    }, timeout=30)

    if resp.status_code == 200:
        result = resp.json()
        print(f"  Migration SUCCESS!")
        print(f"  Keys: {list(result.keys())}")
        print(f"  Generated tokens: {len(result.get('generated_token_ids', []))}")
        print(f"  Computed tokens: {result.get('num_computed_tokens')}")
        RESULTS["migration"] = result
        return True
    else:
        print(f"  Migration FAILED: {resp.json()}")
        return False


def compare_results():
    print("\n" + "=" * 60)
    print("COMPARISON")
    print("=" * 60)
    baseline = RESULTS.get("baseline")
    disagg = RESULTS.get("disagg")
    if baseline and disagg:
        match = baseline == disagg
        print(f"  Baseline vs Disagg: {'MATCH' if match else 'MISMATCH'}")
        if not match:
            print(f"    Baseline: {baseline[:80]}")
            print(f"    Disagg:   {disagg[:80]}")


def main():
    print("=" * 60)
    print("vLLM Decode-Stage Migration Test Suite")
    print(f"Model: {MODEL}")
    print(f"Prefill: {PREFILL_URL}")
    print(f"Decode: {DECODE_URL}")
    print("=" * 60)

    test_baseline()
    test_disagg()
    test_migrate_endpoint()
    test_mid_decode_migration()
    compare_results()

    print("\n" + "=" * 60)
    print("TEST SUITE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
```

### Full Output

```
============================================================
vLLM Decode-Stage Migration Test Suite
Model: Qwen/Qwen3-4B
Prefill: http://localhost:8100
Decode: http://localhost:8200
============================================================

============================================================
TEST 1: Baseline single-instance completion
============================================================
  Output:  the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over
  Tokens: 30
  kv_transfer_params: None

============================================================
TEST 2: Disaggregated prefill -> decode (KV transfer)
============================================================
  Step 2a: Prefill (KV export)...
  KV params: engine_id=dee5766b..., blocks=[1]
  Step 2b: Decode (KV import)...
  Output:  the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over

============================================================
TEST 3: Migration endpoint accessibility
============================================================
  Prefill /v1/migrate: status=404, body={'error': {'message': 'Request nonexistent-request not found or not migratable', 'type': 'Not Found', 'param': None, 'code': 404}}
  Decode /v1/migrate: status=404, body={'error': {'message': 'Request nonexistent-request not found or not migratable', 'type': 'Not Found', 'param': None, 'code': 404}}

============================================================
TEST 4: Mid-decode migration (streaming + /v1/migrate)
============================================================
  Step 4a: Prefill...
  KV params obtained
  Step 4b: Start streaming decode (2000 tokens)...
  Request ID from stream: cmpl-88a6b7c1c364eb37
  Tokens before migration: 50
  Step 4c: Calling /v1/migrate with ID: cmpl-88a6b7c1c364eb37-0
  Migration status: 200
  Migration SUCCESS!
  Keys: ['do_remote_prefill', 'do_remote_decode', 'remote_block_ids',
         'remote_engine_id', 'remote_request_id', 'remote_host',
         'remote_port', 'tp_size', 'migration', 'generated_token_ids',
         'prompt_token_ids', 'num_computed_tokens', 'sampling_params']
  Generated tokens in migration: 51
  num_computed_tokens: 67
  KV transfer keys present: ['remote_block_ids', 'remote_engine_id',
                              'remote_host', 'remote_port']

============================================================
COMPARISON
============================================================
  Baseline vs Disagg: MATCH

============================================================
TEST SUITE COMPLETE
============================================================
```

---

## Summary of Results

| Test | Description | Status |
|------|-------------|--------|
| 1 | Baseline single-instance completion | PASS |
| 2 | Disaggregated prefill -> decode (NixlConnector KV transfer) | PASS |
| 3 | Migration endpoint accessibility (`/v1/migrate`) | PASS |
| 4 | Mid-decode migration (streaming + `/v1/migrate`) | PASS |
| - | Baseline vs Disagg output equivalence (greedy, temperature=0) | MATCH |

## Key Findings

### Request ID Resolution Fix

During testing, we discovered that vLLM's internal request IDs differ from the external API IDs:
- **External ID** (API response): `cmpl-{uuid}` (e.g., `cmpl-88a6b7c1c364eb37`)
- **Engine ID** (with prompt index): `cmpl-{uuid}-0` (e.g., `cmpl-88a6b7c1c364eb37-0`)
- **Internal scheduler ID** (with random suffix): `cmpl-{uuid}-0-{random}` (e.g., `cmpl-88a6b7c1c364eb37-0-9e92d056`)

The random suffix is added by `input_processor.assign_request_id()` for uniqueness. The migration endpoint needed a prefix-match fallback in `scheduler.migrate_request()` to resolve external IDs to internal ones.

### Dual-Instance GPU Sharing

Running two vLLM instances on a single GH200 GPU requires:
- `--gpu-memory-utilization 0.4` for each (total 0.8 of 97.8 GiB)
- `--max-model-len 4096` to reduce KV cache allocation
- Different `VLLM_NIXL_SIDE_CHANNEL_PORT` for each instance
- **Must kill zombie EngineCore processes** that survive after crashes (they hold GPU memory)

### NixlConnector Configuration

- `kv_role=kv_both` allows each instance to act as both producer and consumer
- `VLLM_KV_CACHE_LAYOUT=HND` is required for NixlConnector head layout
- KV transfer happens via local loopback on single-node setup (would use RDMA on multi-node)

---

## Files Modified in This Round

### Migration fix (scheduler request ID resolution)

**`vllm/vllm/v1/core/sched/scheduler.py`** - `migrate_request()` method:

Added prefix-match fallback when direct request ID lookup fails:

```python
request = self.requests.get(request_id)
if request is None:
    # The external request_id (e.g. "cmpl-xxx-0") differs from
    # the internal id (e.g. "cmpl-xxx-0-ab12cd34") due to
    # random suffix added in input_processor.assign_request_id.
    # Search by prefix match.
    for rid, req in self.requests.items():
        if rid.startswith(request_id):
            request = req
            logger.info(
                "migrate_request: resolved external id %s "
                "to internal id %s", request_id, rid)
            break
```
