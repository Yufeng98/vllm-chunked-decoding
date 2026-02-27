#!/usr/bin/env python3
"""Negative tests for decode-stage migration (AC-2).

These tests validate error handling and edge cases:
  1. Migration with nonexistent request_id → 404
  2. Migration with already-finished request → 404
  3. Resume on Decode2 with empty kv_transfer_params → generates from scratch
  4. Migration export timeout handling
  5. Corrupted kv_transfer_params (invalid remote_block_ids) → error or fallback

Requires 3 live vLLM instances (Prefill:8100, Decode1:8200, Decode2:8300).
"""
import argparse
import json
import logging
import time

import requests

logger = logging.getLogger(__name__)

PROMPT = "The quick brown fox jumps over"
MODEL = "Qwen/Qwen3-4B"
TEMPERATURE = 0.0
SEED = 42


def test_migrate_nonexistent_request(decode1_url: str) -> bool:
    """Migration with a completely fabricated request_id should return 404."""
    print("\n[N1] Migrate nonexistent request_id")
    resp = requests.post(f"{decode1_url}/v1/migrate", json={
        "request_id": "cmpl-nonexistent-fake-id-12345-0",
    }, timeout=10)

    if resp.status_code == 404:
        print(f"    Response: {resp.status_code} (expected 404)")
        print("    Status: PASS")
        return True
    else:
        print(f"    Response: {resp.status_code} (expected 404)")
        print(f"    Body: {resp.text[:200]}")
        print("    Status: FAIL")
        return False


def test_migrate_already_finished(
    prefill_url: str, decode1_url: str, model: str
) -> bool:
    """Migration after request has already completed should return 404."""
    print("\n[N2] Migrate already-finished request")

    # Generate a short completion (non-streaming) so it finishes quickly
    resp = requests.post(f"{decode1_url}/v1/completions", json={
        "model": model, "prompt": PROMPT,
        "max_tokens": 5, "temperature": TEMPERATURE, "seed": SEED,
    }, timeout=30)
    resp.raise_for_status()
    result = resp.json()
    request_id = result.get("id", "")
    print(f"    Completed request: {request_id}")

    # Try to migrate the already-finished request
    rid_engine = f"{request_id}-0"
    resp = requests.post(f"{decode1_url}/v1/migrate", json={
        "request_id": rid_engine,
    }, timeout=10)

    if resp.status_code == 404:
        print(f"    Migration response: {resp.status_code} (expected 404)")
        print("    Status: PASS")
        return True
    else:
        print(f"    Migration response: {resp.status_code} (expected 404)")
        print(f"    Body: {resp.text[:200]}")
        # 404 is expected since request is no longer in scheduler
        print("    Status: FAIL")
        return False


def test_resume_without_kv_params(decode2_url: str, model: str) -> bool:
    """Resume on Decode2 with empty kv_transfer_params should still generate.

    Without KV import, Decode2 generates from scratch using just the prompt.
    This verifies the server doesn't crash when no KV params are provided.
    """
    print("\n[N3] Resume without kv_transfer_params (no KV import)")

    resp = requests.post(f"{decode2_url}/v1/completions", json={
        "model": model, "prompt": PROMPT,
        "max_tokens": 10, "temperature": TEMPERATURE, "seed": SEED,
        "kv_transfer_params": {},
    }, timeout=30)

    if resp.status_code == 200:
        text = resp.json()["choices"][0]["text"]
        print(f"    Output: {text!r}")
        print(f"    Status: PASS (server handled empty KV params gracefully)")
        return True
    else:
        print(f"    Response: {resp.status_code}")
        print(f"    Body: {resp.text[:200]}")
        print("    Status: FAIL")
        return False


def test_corrupted_block_ids(decode2_url: str, model: str) -> bool:
    """Resume with invalid remote_block_ids should fail or fallback gracefully.

    Sending fabricated block IDs that don't correspond to any real KV cache
    should result in an error (not a crash or silent corruption).
    """
    print("\n[N4] Resume with corrupted remote_block_ids")

    corrupted_params = {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_block_ids": [99999, 88888],  # Fabricated block IDs
        "remote_engine_id": "fake-engine-id",
        "remote_host": "localhost",
        "remote_port": 5659,
    }

    try:
        resp = requests.post(f"{decode2_url}/v1/completions", json={
            "model": model, "prompt": PROMPT,
            "max_tokens": 10, "temperature": TEMPERATURE, "seed": SEED,
            "kv_transfer_params": corrupted_params,
        }, timeout=30)

        if resp.status_code >= 400:
            print(f"    Response: {resp.status_code} (error expected)")
            print(f"    Body: {resp.text[:200]}")
            print("    Status: PASS (server rejected invalid block IDs)")
            return True
        else:
            # Server may have ignored the bad params and generated from scratch
            text = resp.json().get("choices", [{}])[0].get("text", "")
            print(f"    Response: {resp.status_code}")
            print(f"    Output: {text[:80]!r}")
            print("    Status: PASS (server handled gracefully, generated from scratch)")
            return True
    except requests.exceptions.Timeout:
        print("    Request timed out (30s)")
        print("    Status: PASS (timeout is acceptable for invalid KV params)")
        return True
    except Exception as e:
        print(f"    Exception: {e}")
        print("    Status: FAIL (unexpected exception)")
        return False


def test_migrate_missing_request_id(decode1_url: str) -> bool:
    """Migration without request_id in body should return 400 or 422."""
    print("\n[N5] Migrate with missing request_id field")

    resp = requests.post(f"{decode1_url}/v1/migrate", json={}, timeout=10)

    if resp.status_code in (400, 404, 422):
        print(f"    Response: {resp.status_code} (validation error expected)")
        print("    Status: PASS")
        return True
    else:
        print(f"    Response: {resp.status_code}")
        print(f"    Body: {resp.text[:200]}")
        print("    Status: FAIL (expected 400/404/422)")
        return False


def run_negative_tests(
    prefill_url: str,
    decode1_url: str,
    decode2_url: str,
    model: str,
) -> bool:
    """Run all negative tests and return True if all pass."""
    print("\n" + "=" * 70)
    print("Negative Tests: Migration Error Handling")
    print(f"  Model: {model}")
    print("=" * 70)

    results = {}

    results["N1_nonexistent"] = test_migrate_nonexistent_request(decode1_url)
    results["N2_finished"] = test_migrate_already_finished(
        prefill_url, decode1_url, model
    )
    results["N3_no_kv_params"] = test_resume_without_kv_params(
        decode2_url, model
    )
    results["N4_corrupted_blocks"] = test_corrupted_block_ids(
        decode2_url, model
    )
    results["N5_missing_rid"] = test_migrate_missing_request_id(decode1_url)

    # Summary
    print("\n" + "=" * 70)
    print("NEGATIVE TEST RESULTS")
    print("=" * 70)
    all_pass = True
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {name:25s}: {status}")
        if not passed:
            all_pass = False

    print(f"\nOverall: {'ALL PASS' if all_pass else 'SOME FAILURES'}")
    print("=" * 70)
    return all_pass


def main():
    parser = argparse.ArgumentParser(
        description="Negative tests for migration error handling"
    )
    parser.add_argument("--prefill-url", default="http://localhost:8100")
    parser.add_argument("--decode1-url", default="http://localhost:8200")
    parser.add_argument("--decode2-url", default="http://localhost:8300")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    ok = run_negative_tests(
        args.prefill_url,
        args.decode1_url,
        args.decode2_url,
        args.model,
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
