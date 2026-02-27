#!/usr/bin/env python3
"""Stress test for same-TP migration with mixed request lengths (AC-3.1 partial).

Validates that multiple concurrent requests with different prompt lengths
can all migrate correctly without crashes, hangs, or output corruption.

Test design:
  - 5 requests with different prompts/lengths
  - Each gets a baseline (no migration) for correctness reference
  - Each runs with migration at different checkpoints
  - All must produce exact match with their respective baselines
  - No crashes, timeouts, or error responses under concurrent load

Note: This tests same-TP (TP=1→TP=1) migration. TP-mismatch stress testing
requires multi-GPU hardware (DGX H100).

Requires 3 live vLLM instances (Prefill:8100, Decode1:8200, Decode2:8300).
"""
import argparse
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import requests

logger = logging.getLogger(__name__)

TEMPERATURE = 0.0
SEED = 42
MAX_TOKENS = 40

# Different prompts to test various token patterns
STRESS_PROMPTS = [
    ("short", "Hello world", 5),
    ("medium", "The quick brown fox jumps over", 10),
    ("repeated", "One two three four five six seven eight nine ten " * 3, 8),
    ("question", "What is the meaning of life? Please explain in detail", 12),
    ("code", "def fibonacci(n):\n    if n <= 1:\n        return n\n    return", 7),
]


def baseline_for_prompt(decode_url: str, model: str, prompt: str) -> str:
    """Get baseline output for a single prompt."""
    resp = requests.post(f"{decode_url}/v1/completions", json={
        "model": model, "prompt": prompt,
        "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE, "seed": SEED,
    }, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["text"]


def migrate_single_request(
    prefill_url: str,
    decode1_url: str,
    decode2_url: str,
    model: str,
    prompt: str,
    migrate_after: int,
) -> dict:
    """Run a single migration flow for one request."""
    timing = {}

    # Prefill
    t0 = time.monotonic()
    resp = requests.post(f"{prefill_url}/v1/completions", json={
        "model": model, "prompt": prompt,
        "max_tokens": 1, "temperature": TEMPERATURE, "seed": SEED,
        "kv_transfer_params": {"do_remote_decode": True, "do_remote_prefill": False},
    }, timeout=60)
    resp.raise_for_status()
    kv_params = resp.json().get("kv_transfer_params", {})
    if not kv_params.get("remote_block_ids"):
        return {"error": "Prefill did not return KV params"}
    timing["prefill_s"] = time.monotonic() - t0

    # Decode1 streaming
    t1 = time.monotonic()
    collected = []
    request_id_holder: list[Optional[str]] = [None]
    stream_done = threading.Event()

    def stream_worker():
        try:
            r = requests.post(f"{decode1_url}/v1/completions", json={
                "model": model, "prompt": prompt,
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

    for _ in range(300):
        time.sleep(0.05)
        if request_id_holder[0] and len(collected) >= migrate_after:
            break

    if not request_id_holder[0]:
        stream_done.wait(timeout=30)
        return {"error": "No request ID from Decode1",
                "text": "".join(collected)}

    rid = request_id_holder[0]
    rid_engine = f"{rid}-0"

    # Migrate
    t2 = time.monotonic()
    resp = requests.post(f"{decode1_url}/v1/migrate", json={
        "request_id": rid_engine,
    }, timeout=30)
    timing["migrate_export_s"] = time.monotonic() - t2

    if resp.status_code == 404:
        stream_done.wait(timeout=30)
        part1 = "".join(collected)
        return {"text": part1, "note": "finished before migrate"}

    resp.raise_for_status()
    migration_result = resp.json()

    stream_done.wait(timeout=30)
    timing["decode1_s"] = time.monotonic() - t1

    part1 = "".join(collected)
    decode1_token_count = len(collected)

    remaining = MAX_TOKENS - decode1_token_count
    if remaining <= 0:
        return {"text": part1, "decode1_token_count": decode1_token_count}

    extended_prompt = prompt + part1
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


def run_stress_test(
    prefill_url: str,
    decode1_url: str,
    decode2_url: str,
    model: str,
    concurrency: int = 1,
) -> bool:
    """Run stress test with multiple prompts and migration checkpoints."""
    print("\n" + "=" * 70)
    print("Stress Test: Mixed Request Lengths with Migration")
    print(f"  Model: {model}")
    print(f"  Max tokens: {MAX_TOKENS}")
    print(f"  Requests: {len(STRESS_PROMPTS)}")
    print(f"  Concurrency: {concurrency}")
    print(f"  Temperature: {TEMPERATURE}, Seed: {SEED}")
    print("=" * 70)

    # Phase 1: Get baselines for all prompts
    print("\n--- Phase 1: Baselines ---")
    baselines = {}
    for name, prompt, _ in STRESS_PROMPTS:
        baseline = baseline_for_prompt(decode1_url, model, prompt)
        baselines[name] = baseline
        print(f"  {name}: {baseline[:60]!r}...")

    # Phase 2: Run sequential migrations (to avoid overwhelming 3 instances)
    print("\n--- Phase 2: Sequential Migrations ---")
    all_pass = True
    results = {}

    for name, prompt, migrate_after in STRESS_PROMPTS:
        print(f"\n  [{name}] migrate_after={migrate_after}")
        try:
            result = migrate_single_request(
                prefill_url, decode1_url, decode2_url,
                model, prompt, migrate_after,
            )

            if "error" in result:
                print(f"    Error: {result['error']}")
                print(f"    Status: FAIL")
                results[name] = False
                all_pass = False
                continue

            mig_text = result["text"]
            baseline = baselines[name]
            exact_match = mig_text == baseline

            print(f"    Migration output: {mig_text[:60]!r}...")
            print(f"    Exact match: {'YES' if exact_match else 'NO'}")
            if result.get("decode1_token_count") is not None:
                print(f"    Decode1 tokens: {result['decode1_token_count']}")

            if exact_match:
                print(f"    Status: PASS")
                results[name] = True
            else:
                print(f"    Status: FAIL")
                print(f"    Baseline len={len(baseline)}, Migration len={len(mig_text)}")
                results[name] = False
                all_pass = False

        except Exception as e:
            print(f"    Exception: {e}")
            print(f"    Status: FAIL")
            results[name] = False
            all_pass = False

    # Phase 3: Concurrent requests (2 at a time)
    if concurrency > 1 and len(STRESS_PROMPTS) >= 2:
        print("\n--- Phase 3: Concurrent Migrations (2 at a time) ---")
        pair = STRESS_PROMPTS[:2]
        concurrent_results = {}

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {}
            for name, prompt, migrate_after in pair:
                future = executor.submit(
                    migrate_single_request,
                    prefill_url, decode1_url, decode2_url,
                    model, prompt, migrate_after,
                )
                futures[future] = name

            for future in as_completed(futures):
                name = futures[future]
                try:
                    result = future.result()
                    if "error" in result:
                        print(f"  [{name}] Error: {result['error']}")
                        concurrent_results[name] = False
                        all_pass = False
                    else:
                        mig_text = result["text"]
                        baseline = baselines[name]
                        exact_match = mig_text == baseline
                        print(f"  [{name}] Exact match: {'YES' if exact_match else 'NO'}")
                        concurrent_results[name] = exact_match
                        if not exact_match:
                            all_pass = False
                except Exception as e:
                    print(f"  [{name}] Exception: {e}")
                    concurrent_results[name] = False
                    all_pass = False

        results.update({f"{k}_concurrent": v for k, v in concurrent_results.items()})

    # Summary
    print("\n" + "=" * 70)
    print("STRESS TEST RESULTS")
    print("=" * 70)
    for name, passed in results.items():
        print(f"  {name:30s}: {'PASS' if passed else 'FAIL'}")

    print(f"\n  Total: {sum(results.values())}/{len(results)} passed")
    print(f"  Overall: {'ALL PASS' if all_pass else 'SOME FAILURES'}")
    print("=" * 70)

    return all_pass


def main():
    parser = argparse.ArgumentParser(
        description="Stress test for mixed-length migration"
    )
    parser.add_argument("--prefill-url", default="http://localhost:8100")
    parser.add_argument("--decode1-url", default="http://localhost:8200")
    parser.add_argument("--decode2-url", default="http://localhost:8300")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    ok = run_stress_test(
        args.prefill_url,
        args.decode1_url,
        args.decode2_url,
        args.model,
        args.concurrency,
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
