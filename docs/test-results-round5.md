# Round 5 Test Results — Full Goal Alignment Check

**Date**: 2026-02-26
**Model**: Qwen/Qwen3-4B
**Platform**: GH200 (single GPU per node, 2 nodes)
**Instances**: Prefill:8100, Decode1:8200, Decode2:8300, Proxy:8192

## AC Coverage Gap Tests (6/6 PASS)

Tests created to fill specific gaps identified by systematic plan alignment review.

| Test | AC | Description | Result |
|------|----|-------------|--------|
| AC1-SEQ | AC-1+ | 3 sequential requests through disagg pipeline | PASS |
| AC1-NEG | AC-1− | Wrong KV produces different output | PASS |
| AC21-TIMEOUT | AC-2.1− | Migration timeout enforcement (404 in 2ms) | PASS |
| AC3-STOCHASTIC | AC-3 | Stochastic sampling migration (temp=0.7, seed=42) | PASS |
| AC31-MEMORY | AC-3.1− | Memory pressure (3000 tokens, finish_reason=length) | PASS |
| AC4-METADATA | AC-4− | Proxy strips KV metadata from responses | PASS |

## Proxy Integration Tests (5/5 PASS)

Tests for the migration-aware proxy with live vLLM instances.

| Test | Description | Result |
|------|-------------|--------|
| P1 | Basic completion through proxy | PASS |
| P2 | Non-streaming response completeness | PASS |
| P3 | 3 concurrent requests through proxy | PASS |
| P4 | Proxy does not expose KV metadata | PASS |
| P5 | Healthcheck endpoint | PASS |

## E2E Migration Test (3/3 PASS)

Core migration correctness regression test.

| Test | Description | Result |
|------|-------------|--------|
| Baseline | Single decode instance | PASS |
| Disagg | Prefill→Decode1 (no migration) | PASS |
| Migration | Prefill→Decode1(10tok)→migrate→Decode2 | PASS (exact bitwise match) |

## Bugs Fixed This Round

### 1. Proxy Empty Bearer Token (Critical)
- **Symptom**: All proxy requests returned 500 Internal Server Error
- **Root cause**: `Authorization: Bearer {os.environ.get('OPENAI_API_KEY', '')}` sent empty Bearer header
- **Fix**: `_make_headers()` helper skips Authorization when OPENAI_API_KEY is empty/unset
- **Impact**: 4 code locations fixed in migration_proxy.py

### 2. AC-4 Metadata Leakage
- **Symptom**: vLLM includes `kv_transfer_params` in regular API responses
- **Root cause**: vLLM disagg protocol embeds KV metadata in response JSON by design
- **Fix**: Proxy strips KV metadata from both non-streaming JSON and SSE streaming responses
- **Functions added**: `_strip_kv_metadata()`, `_strip_kv_metadata_sse()`, `_KV_METADATA_KEYS`
- **Impact**: Non-streaming path now returns clean JSON; streaming SSE chunks are filtered

### 3. Non-streaming Proxy Path
- **Symptom**: Non-streaming requests went through streaming generator, causing issues
- **Fix**: Added explicit non-streaming code path that does a simple POST → strip metadata → JSONResponse

## Test Execution Summary

| Suite | Tests | Pass | Fail | Total |
|-------|-------|------|------|-------|
| AC Coverage Gap | 6 | 6 | 0 | 6 |
| Proxy Integration | 5 | 5 | 0 | 5 |
| E2E Migration | 3 | 3 | 0 | 3 |
| **TOTAL** | **14** | **14** | **0** | **14** |
