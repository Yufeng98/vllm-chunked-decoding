#!/usr/bin/env python3
"""End-to-end migration correctness test: Prefill → Decode1 → migrate → Decode2.

This test validates AC-2: decode-stage migration (TP=1 → TP=1) with bitwise
token equivalence between migrated and non-migrated runs.

Test flow:
  1. Baseline: single instance greedy decode
  2. Disagg (no migration): Prefill → Decode1 full decode
  3. E2E migration: Prefill → Decode1 (N tokens) → /v1/migrate → Decode2 (rest)

All three must produce identical output with temperature=0, seed=42.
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
MIGRATE_AFTER = 10  # tokens on Decode1 before migrating
TEMPERATURE = 0.0
SEED = 42


def baseline_complete(decode_url: str, model: str) -> str:
    """Single-instance greedy decode (no KV transfer)."""
    resp = requests.post(f"{decode_url}/v1/completions", json={
        "model": model, "prompt": PROMPT,
        "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE, "seed": SEED,
    }, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["text"]


def disagg_no_migrate(prefill_url: str, decode_url: str, model: str) -> str:
    """Disaggregated prefill→decode with no migration."""
    # Step 1: Prefill with KV export
    resp = requests.post(f"{prefill_url}/v1/completions", json={
        "model": model, "prompt": PROMPT,
        "max_tokens": 1, "temperature": TEMPERATURE, "seed": SEED,
        "kv_transfer_params": {"do_remote_decode": True, "do_remote_prefill": False},
    }, timeout=60)
    resp.raise_for_status()
    kv_params = resp.json().get("kv_transfer_params", {})
    assert kv_params.get("remote_block_ids"), "Prefill did not return KV params"

    # Step 2: Decode with KV import
    resp = requests.post(f"{decode_url}/v1/completions", json={
        "model": model, "prompt": PROMPT,
        "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE, "seed": SEED,
        "kv_transfer_params": kv_params,
    }, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["text"]


def disagg_with_migration(
    prefill_url: str,
    decode1_url: str,
    decode2_url: str,
    model: str,
    migrate_after: int,
) -> dict:
    """
    Full E2E migration: Prefill → Decode1 (partial) → /v1/migrate → Decode2 (resume).

    Returns a dict with:
      - text: full generated text (part1 + part2)
      - migration_result: the /v1/migrate response
      - part1: tokens from Decode1 before migration
      - part2: tokens from Decode2 after migration
      - timing: dict with wall times for each phase
    """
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
    logger.info("Prefill done in %.2fs, kv_params=%s", timing["prefill_s"], kv_params)

    # Step 2: Decode1 generates exactly migrate_after tokens, streaming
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

    # Wait for request ID and migrate_after tokens
    for _ in range(200):
        time.sleep(0.05)
        if request_id_holder[0] and len(collected) >= migrate_after:
            break

    if not request_id_holder[0]:
        raise RuntimeError("Did not receive request ID from Decode1")

    rid = request_id_holder[0]
    rid_engine = f"{rid}-0"  # Add prompt-index suffix for scheduler lookup
    tokens_at_migrate = len(collected)
    logger.info(
        "Decode1 generated %d tokens, request_id=%s, now migrating",
        tokens_at_migrate, rid,
    )

    # Step 3: Call /v1/migrate on Decode1
    t2 = time.monotonic()
    resp = requests.post(f"{decode1_url}/v1/migrate", json={
        "request_id": rid_engine,
    }, timeout=30)
    timing["migrate_export_s"] = time.monotonic() - t2

    if resp.status_code == 404:
        # Stream may have already finished; that's OK for correctness test
        logger.warning("Migration returned 404 - request may have already finished")
        stream_done.wait(timeout=30)
        part1 = "".join(collected)
        timing["decode1_s"] = time.monotonic() - t1
        return {
            "text": part1,
            "migration_result": None,
            "part1": part1,
            "part2": "",
            "timing": timing,
            "note": "stream finished before migrate call",
        }

    resp.raise_for_status()
    migration_result = resp.json()
    timing["decode1_s"] = time.monotonic() - t1

    assert migration_result.get("migration") is True, "migration flag not set"
    gen_tokens = migration_result.get("generated_token_ids", [])
    num_computed = migration_result.get("num_computed_tokens", 0)
    logger.info(
        "Migration export: %d generated tokens, %d computed tokens",
        len(gen_tokens), num_computed,
    )

    # Wait for Decode1 stream to finish flushing after migration stopped it.
    # This ensures `collected` has ALL tokens Decode1 produced.
    stream_done.wait(timeout=30)
    timing["decode1_s"] = time.monotonic() - t1

    # Use ALL collected streamed tokens as part1 (not just tokens_at_migrate).
    # After /v1/migrate stops the request, the stream flushes any buffered
    # tokens before closing. `collected` is the authoritative text output.
    part1 = "".join(collected)
    decode1_token_count = len(collected)

    logger.info(
        "Decode1 stream finished: %d streamed tokens, %d migration gen_tokens",
        decode1_token_count, len(gen_tokens),
    )

    # Step 4: Resume on Decode2
    # remaining tokens = total budget - tokens Decode1 already generated
    remaining = MAX_TOKENS - decode1_token_count
    if remaining <= 0:
        return {
            "text": part1,
            "migration_result": migration_result,
            "part1": part1,
            "part2": "",
            "timing": timing,
            "decode1_token_count": decode1_token_count,
            "note": "already generated enough tokens on Decode1",
        }

    # Build extended prompt = original prompt + ALL Decode1 output
    extended_prompt = PROMPT + part1

    # Build kv params for Decode2 resume
    resume_kv_params = {k: v for k, v in migration_result.items()
                        if k in ("do_remote_prefill", "do_remote_decode",
                                 "remote_block_ids", "remote_engine_id",
                                 "remote_request_id", "remote_host",
                                 "remote_port", "tp_size")}

    t3 = time.monotonic()
    resp = requests.post(f"{decode2_url}/v1/completions", json={
        "model": model, "prompt": extended_prompt,
        "max_tokens": remaining,
        "temperature": TEMPERATURE, "seed": SEED,
        "kv_transfer_params": resume_kv_params if resume_kv_params.get("remote_block_ids") else {},
    }, timeout=120)
    resp.raise_for_status()
    part2 = resp.json()["choices"][0]["text"]
    timing["decode2_s"] = time.monotonic() - t3

    logger.info("Decode2 generated: %r", part2[:80])

    return {
        "text": part1 + part2,
        "migration_result": migration_result,
        "part1": part1,
        "part2": part2,
        "timing": timing,
        "decode1_token_count": decode1_token_count,
    }


def run_tests(
    prefill_url: str,
    decode1_url: str,
    decode2_url: str,
    model: str,
    migrate_after: int,
) -> bool:
    """Run all E2E migration tests and return True if all pass."""
    print("\n" + "=" * 70)
    print("E2E Migration Correctness Test")
    print(f"  Model: {model}")
    print(f"  Prompt: {PROMPT!r}")
    print(f"  Max tokens: {MAX_TOKENS}, Migrate after: {migrate_after}")
    print(f"  Temperature: {TEMPERATURE}, Seed: {SEED}")
    print("=" * 70)

    results = {}
    all_pass = True

    # --- Test 1: Baseline ---
    print("\n[1] Baseline (single Decode instance, no KV transfer)")
    t = time.monotonic()
    results["baseline"] = baseline_complete(decode1_url, model)
    elapsed = time.monotonic() - t
    print(f"    Output: {results['baseline']!r}")
    print(f"    Time: {elapsed:.2f}s")
    print("    Status: PASS")

    # --- Test 2: Disagg, no migration ---
    print("\n[2] Disaggregated Prefill→Decode1 (no migration)")
    t = time.monotonic()
    results["disagg"] = disagg_no_migrate(prefill_url, decode1_url, model)
    elapsed = time.monotonic() - t
    print(f"    Output: {results['disagg']!r}")
    print(f"    Time: {elapsed:.2f}s")
    match = results["disagg"] == results["baseline"]
    print(f"    Baseline match: {'PASS' if match else 'FAIL'}")
    if not match:
        all_pass = False
        print(f"    MISMATCH:")
        print(f"      baseline: {results['baseline']!r}")
        print(f"      disagg:   {results['disagg']!r}")

    # --- Test 3: E2E migration ---
    print(f"\n[3] E2E Migration: Prefill→Decode1({migrate_after} tokens)→/v1/migrate→Decode2")
    t = time.monotonic()
    mig = disagg_with_migration(
        prefill_url, decode1_url, decode2_url, model, migrate_after
    )
    elapsed = time.monotonic() - t
    results["migration"] = mig["text"]

    print(f"    Part1 (Decode1): {mig['part1']!r}")
    print(f"    Part2 (Decode2): {mig['part2']!r}")
    print(f"    Full output:     {mig['text']!r}")
    print(f"    Total time: {elapsed:.2f}s")

    if mig.get("timing"):
        t_dict = mig["timing"]
        print(f"    Timing breakdown:")
        for k, v in t_dict.items():
            print(f"      {k}: {v*1000:.1f}ms")

    if mig.get("migration_result"):
        mr = mig["migration_result"]
        print(f"    Migration export:")
        print(f"      generated_token_ids count: {len(mr.get('generated_token_ids', []))}")
        print(f"      num_computed_tokens: {mr.get('num_computed_tokens')}")
        print(f"      remote_block_ids: {mr.get('remote_block_ids')}")
        print(f"      remote_host: {mr.get('remote_host')}")
        print(f"      remote_port: {mr.get('remote_port')}")

    if mig.get("note"):
        print(f"    Note: {mig['note']}")
    if mig.get("decode1_token_count") is not None:
        print(f"    Decode1 streamed token count: {mig['decode1_token_count']}")

    # Strict comparison: migration output must be EXACTLY equal to baseline.
    # With greedy decode (temperature=0, seed=42), the token sequence is
    # deterministic. Migration must not alter the output in any way.
    mig_text = mig["text"]
    baseline_text = results["baseline"]

    exact_match = mig_text == baseline_text
    mig_len = len(mig_text)
    baseline_len = len(baseline_text)

    print(f"\n    Comparison vs baseline:")
    print(f"      Exact match: {'YES' if exact_match else 'NO'}")
    print(f"      Migration output length: {mig_len} chars")
    print(f"      Baseline output length:  {baseline_len} chars")

    if exact_match:
        print("    Status: PASS (exact bitwise equivalence)")
    else:
        print("    Status: FAIL (output mismatch — migration must produce identical output)")
        all_pass = False
        # Show detailed diff for debugging
        min_len = min(mig_len, baseline_len)
        first_diff = min_len  # default: difference is in length
        for i in range(min_len):
            if mig_text[i] != baseline_text[i]:
                first_diff = i
                break
        print(f"      First difference at char {first_diff}")
        print(f"      Baseline[{first_diff}:{first_diff+40}]: {baseline_text[first_diff:first_diff+40]!r}")
        print(f"      Migration[{first_diff}:{first_diff+40}]: {mig_text[first_diff:first_diff+40]!r}")

    # --- Summary ---
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    for name, text in results.items():
        print(f"  {name:12s}: {text!r}")
    print()
    print(f"  baseline == disagg:    {'MATCH' if results.get('baseline') == results.get('disagg') else 'MISMATCH'}")
    print(f"  baseline == migration: {'MATCH' if results.get('baseline') == results.get('migration') else 'MISMATCH'}")
    print()
    print(f"Overall: {'ALL PASS' if all_pass else 'SOME FAILURES'}")
    print("=" * 70)

    return all_pass


def main():
    parser = argparse.ArgumentParser(description="E2E migration correctness test")
    parser.add_argument("--prefill-url", default="http://localhost:8100")
    parser.add_argument("--decode1-url", default="http://localhost:8200")
    parser.add_argument("--decode2-url", default="http://localhost:8300")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--migrate-after", type=int, default=MIGRATE_AFTER)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    ok = run_tests(
        args.prefill_url,
        args.decode1_url,
        args.decode2_url,
        args.model,
        args.migrate_after,
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
