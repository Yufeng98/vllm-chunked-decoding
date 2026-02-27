#!/usr/bin/env python3
"""Parametric checkpoint interval tests for decode-stage migration (AC-2).

Validates that migration at different token counts produces identical output
to the baseline. Tests migration at: 5, 15, 30 tokens (within max_tokens=50).

Each test:
  1. Gets a baseline (single instance, no migration)
  2. Runs Prefill → Decode1(N tokens) → /v1/migrate → Decode2(rest)
  3. Asserts exact match with baseline

Requires 3 live vLLM instances (Prefill:8100, Decode1:8200, Decode2:8300).
"""
import argparse
import json
import logging
import threading
import time
from typing import Optional

import requests

logger = logging.getLogger(__name__)

PROMPT = "The quick brown fox jumps over"
MAX_TOKENS = 50
TEMPERATURE = 0.0
SEED = 42

# Test migration at these checkpoint intervals
CHECKPOINT_INTERVALS = [5, 15, 30]


def baseline_complete(decode_url: str, model: str) -> str:
    """Single-instance greedy decode baseline."""
    resp = requests.post(f"{decode_url}/v1/completions", json={
        "model": model, "prompt": PROMPT,
        "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE, "seed": SEED,
    }, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["text"]


def migrate_at_checkpoint(
    prefill_url: str,
    decode1_url: str,
    decode2_url: str,
    model: str,
    migrate_after: int,
) -> dict:
    """Run migration at a specific checkpoint and return results."""
    timing = {}

    # Step 1: Prefill
    t0 = time.monotonic()
    resp = requests.post(f"{prefill_url}/v1/completions", json={
        "model": model, "prompt": PROMPT,
        "max_tokens": 1, "temperature": TEMPERATURE, "seed": SEED,
        "kv_transfer_params": {"do_remote_decode": True, "do_remote_prefill": False},
    }, timeout=60)
    resp.raise_for_status()
    kv_params = resp.json().get("kv_transfer_params", {})
    assert kv_params.get("remote_block_ids"), "Prefill did not return KV params"
    timing["prefill_s"] = time.monotonic() - t0

    # Step 2: Decode1 streaming, wait for migrate_after tokens
    t1 = time.monotonic()
    collected = []
    request_id_holder: list[Optional[str]] = [None]
    stream_done = threading.Event()

    def stream_worker():
        try:
            r = requests.post(f"{decode1_url}/v1/completions", json={
                "model": model, "prompt": PROMPT,
                "max_tokens": 2000, "temperature": TEMPERATURE, "seed": SEED,
                "stream": True, "kv_transfer_params": kv_params,
            }, stream=True, timeout=120)
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                s = line.decode("utf-8")
                if s.startswith("data: "):
                    data_str = s[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    data = json.loads(data_str)
                    if request_id_holder[0] is None:
                        request_id_holder[0] = data.get("id")
                    tok = data.get("choices", [{}])[0].get("text", "")
                    collected.append(tok)
        except Exception as e:
            logger.error("Stream error: %s", e)
        finally:
            stream_done.set()

    t = threading.Thread(target=stream_worker, daemon=True)
    t.start()

    # Wait for migrate_after tokens
    for _ in range(300):
        time.sleep(0.05)
        if request_id_holder[0] and len(collected) >= migrate_after:
            break

    if not request_id_holder[0]:
        raise RuntimeError("Did not receive request ID from Decode1")

    rid = request_id_holder[0]
    rid_engine = f"{rid}-0"

    # Step 3: Migrate
    t2 = time.monotonic()
    resp = requests.post(f"{decode1_url}/v1/migrate", json={
        "request_id": rid_engine,
    }, timeout=30)
    timing["migrate_export_s"] = time.monotonic() - t2

    if resp.status_code == 404:
        stream_done.wait(timeout=30)
        part1 = "".join(collected)
        timing["decode1_s"] = time.monotonic() - t1
        return {"text": part1, "part1": part1, "part2": "", "timing": timing,
                "note": "stream finished before migrate"}

    resp.raise_for_status()
    migration_result = resp.json()

    # Wait for stream to flush
    stream_done.wait(timeout=30)
    timing["decode1_s"] = time.monotonic() - t1

    part1 = "".join(collected)
    decode1_token_count = len(collected)

    # Step 4: Resume on Decode2
    remaining = MAX_TOKENS - decode1_token_count
    if remaining <= 0:
        return {"text": part1, "part1": part1, "part2": "", "timing": timing,
                "decode1_token_count": decode1_token_count}

    extended_prompt = PROMPT + part1
    resume_kv_params = {k: v for k, v in migration_result.items()
                        if k in ("do_remote_prefill", "do_remote_decode",
                                 "remote_block_ids", "remote_engine_id",
                                 "remote_request_id", "remote_host",
                                 "remote_port", "tp_size")}

    t3 = time.monotonic()
    resp = requests.post(f"{decode2_url}/v1/completions", json={
        "model": model, "prompt": extended_prompt,
        "max_tokens": remaining, "temperature": TEMPERATURE, "seed": SEED,
        "kv_transfer_params": resume_kv_params if resume_kv_params.get("remote_block_ids") else {},
    }, timeout=120)
    resp.raise_for_status()
    part2 = resp.json()["choices"][0]["text"]
    timing["decode2_s"] = time.monotonic() - t3

    return {
        "text": part1 + part2,
        "part1": part1,
        "part2": part2,
        "timing": timing,
        "decode1_token_count": decode1_token_count,
    }


def run_checkpoint_tests(
    prefill_url: str,
    decode1_url: str,
    decode2_url: str,
    model: str,
    checkpoints: list[int],
) -> bool:
    """Test migration at each checkpoint interval."""
    print("\n" + "=" * 70)
    print("Parametric Checkpoint Interval Tests")
    print(f"  Model: {model}")
    print(f"  Prompt: {PROMPT!r}")
    print(f"  Max tokens: {MAX_TOKENS}")
    print(f"  Checkpoints: {checkpoints}")
    print(f"  Temperature: {TEMPERATURE}, Seed: {SEED}")
    print("=" * 70)

    # Get baseline
    print("\n[0] Baseline (single instance)")
    baseline = baseline_complete(decode1_url, model)
    print(f"    Output: {baseline!r}")

    all_pass = True
    results = {}

    for i, cp in enumerate(checkpoints, 1):
        print(f"\n[{i}] Migration at checkpoint={cp} tokens")
        try:
            result = migrate_at_checkpoint(
                prefill_url, decode1_url, decode2_url, model, cp
            )
            mig_text = result["text"]

            print(f"    Part1: {result['part1']!r}")
            print(f"    Part2: {result['part2']!r}")
            print(f"    Full:  {mig_text!r}")
            if result.get("decode1_token_count") is not None:
                print(f"    Decode1 tokens: {result['decode1_token_count']}")
            if result.get("timing"):
                for k, v in result["timing"].items():
                    print(f"    {k}: {v*1000:.1f}ms")

            exact_match = mig_text == baseline
            print(f"    Exact match: {'YES' if exact_match else 'NO'}")
            print(f"    Migration len: {len(mig_text)}, Baseline len: {len(baseline)}")

            if exact_match:
                print(f"    Status: PASS")
            else:
                print(f"    Status: FAIL")
                all_pass = False
                # Find first difference
                min_len = min(len(mig_text), len(baseline))
                for j in range(min_len):
                    if mig_text[j] != baseline[j]:
                        print(f"    First diff at char {j}")
                        print(f"    Baseline[{j}:{j+30}]: {baseline[j:j+30]!r}")
                        print(f"    Migration[{j}:{j+30}]: {mig_text[j:j+30]!r}")
                        break

            results[cp] = exact_match

        except Exception as e:
            print(f"    Error: {e}")
            print(f"    Status: FAIL")
            results[cp] = False
            all_pass = False

    # Summary
    print("\n" + "=" * 70)
    print("CHECKPOINT TEST RESULTS")
    print("=" * 70)
    for cp, passed in results.items():
        print(f"  migrate_after={cp:3d}: {'PASS' if passed else 'FAIL'}")
    print(f"\nOverall: {'ALL PASS' if all_pass else 'SOME FAILURES'}")
    print("=" * 70)

    return all_pass


def main():
    parser = argparse.ArgumentParser(
        description="Parametric checkpoint interval migration tests"
    )
    parser.add_argument("--prefill-url", default="http://localhost:8100")
    parser.add_argument("--decode1-url", default="http://localhost:8200")
    parser.add_argument("--decode2-url", default="http://localhost:8300")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoints", type=int, nargs="+",
                        default=CHECKPOINT_INTERVALS)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    ok = run_checkpoint_tests(
        args.prefill_url,
        args.decode1_url,
        args.decode2_url,
        args.model,
        args.checkpoints,
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
