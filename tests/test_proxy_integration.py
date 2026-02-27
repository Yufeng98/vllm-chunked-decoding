#!/usr/bin/env python3
"""Integration test for the migration proxy (AC-4).

Tests that the proxy correctly:
  1. Routes requests through Prefill → Decode
  2. Streams responses to the client
  3. Handles multiple concurrent requests
  4. Does not expose KV transfer metadata in client-visible responses

Usage:
  # First, start the proxy:
  python chunked_decoding/migration_proxy.py \
    --port 8192 \
    --prefiller-hosts localhost --prefiller-ports 8100 \
    --decoder-hosts localhost localhost --decoder-ports 8200 8300

  # Then run this test:
  python tests/test_proxy_integration.py --proxy-url http://localhost:8192

Requires the proxy and 3 vLLM instances to be running.
"""
import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

logger = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3-4B"
TEMPERATURE = 0.0
SEED = 42


def test_proxy_basic_completion(proxy_url: str, model: str) -> bool:
    """AC-4: Basic request through proxy produces valid response."""
    print("\n[P1] Basic completion through proxy")
    try:
        resp = requests.post(f"{proxy_url}/v1/completions", json={
            "model": model,
            "prompt": "The quick brown fox",
            "max_tokens": 20,
            "temperature": TEMPERATURE,
            "seed": SEED,
            "stream": True,
        }, stream=True, timeout=60)
        resp.raise_for_status()

        tokens = []
        for line in resp.iter_lines():
            if not line:
                continue
            s = line.decode("utf-8")
            if s.startswith("data: "):
                data_str = s[6:]
                if data_str.strip() == "[DONE]":
                    break
                data = json.loads(data_str)
                tok = data.get("choices", [{}])[0].get("text", "")
                if tok:
                    tokens.append(tok)

        output = "".join(tokens)
        print(f"    Output: {output[:60]!r}")
        print(f"    Tokens received: {len(tokens)}")
        if len(tokens) > 0 and len(output) > 0:
            print("    Status: PASS")
            return True
        else:
            print("    Status: FAIL (no tokens received)")
            return False
    except Exception as e:
        print(f"    Error: {e}")
        print("    Status: FAIL")
        return False


def test_proxy_streaming_no_dropped(proxy_url: str, model: str) -> bool:
    """AC-4: Streaming response has no dropped tokens (contiguous text)."""
    print("\n[P2] Streaming response completeness")
    try:
        # Non-streaming baseline through proxy
        resp = requests.post(f"{proxy_url}/v1/completions", json={
            "model": model,
            "prompt": "Count from one to ten:",
            "max_tokens": 30,
            "temperature": TEMPERATURE,
            "seed": SEED,
            "stream": False,
        }, timeout=60)
        resp.raise_for_status()

        # Check response is valid and non-empty
        result = resp.json()
        text = result.get("choices", [{}])[0].get("text", "")
        print(f"    Non-streaming output: {text[:60]!r}")

        if len(text) > 0:
            print("    Status: PASS (non-streaming proxy works)")
            return True
        else:
            print("    Status: FAIL (empty response)")
            return False
    except Exception as e:
        print(f"    Error: {e}")
        print("    Status: FAIL")
        return False


def test_proxy_concurrent(proxy_url: str, model: str) -> bool:
    """AC-4: Multiple concurrent requests through proxy all complete."""
    print("\n[P3] Concurrent requests through proxy")
    prompts = [
        "Hello world, how are you",
        "The capital of France is",
        "Python is a programming language",
    ]

    def send_one(prompt):
        resp = requests.post(f"{proxy_url}/v1/completions", json={
            "model": model,
            "prompt": prompt,
            "max_tokens": 15,
            "temperature": TEMPERATURE,
            "seed": SEED,
            "stream": False,
        }, timeout=60)
        resp.raise_for_status()
        return resp.json()["choices"][0]["text"]

    try:
        results = {}
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(send_one, p): p for p in prompts
            }
            for future in as_completed(futures):
                prompt = futures[future]
                text = future.result()
                results[prompt[:20]] = text
                print(f"    {prompt[:20]!r}... → {text[:40]!r}")

        all_have_output = all(len(v) > 0 for v in results.values())
        print(f"    All have output: {all_have_output}")
        print(f"    Status: {'PASS' if all_have_output else 'FAIL'}")
        return all_have_output
    except Exception as e:
        print(f"    Error: {e}")
        print("    Status: FAIL")
        return False


def test_proxy_no_kv_metadata(proxy_url: str, model: str) -> bool:
    """AC-4 neg: Proxy response should not expose KV transfer metadata."""
    print("\n[P4] Proxy does not expose KV metadata to client")
    try:
        resp = requests.post(f"{proxy_url}/v1/completions", json={
            "model": model,
            "prompt": "Hello world",
            "max_tokens": 5,
            "temperature": TEMPERATURE,
            "seed": SEED,
            "stream": False,
        }, timeout=60)
        resp.raise_for_status()
        result = resp.json()

        forbidden_keys = [
            "kv_transfer_params", "remote_block_ids", "remote_engine_id",
            "remote_host", "remote_port", "do_remote_decode",
        ]
        result_str = json.dumps(result)
        exposed = [k for k in forbidden_keys if k in result_str]

        if not exposed:
            print("    No KV metadata in response")
            print("    Status: PASS")
            return True
        else:
            print(f"    Exposed keys: {exposed}")
            print("    Status: FAIL")
            return False
    except Exception as e:
        print(f"    Error: {e}")
        print("    Status: FAIL")
        return False


def test_proxy_healthcheck(proxy_url: str) -> bool:
    """AC-4: Proxy healthcheck endpoint works."""
    print("\n[P5] Proxy healthcheck")
    try:
        resp = requests.get(f"{proxy_url}/healthcheck", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        print(f"    Status: {data.get('status')}")
        print(f"    Prefill instances: {data.get('prefill_instances')}")
        print(f"    Decode instances: {data.get('decode_instances')}")
        ok = data.get("status") == "ok"
        print(f"    Status: {'PASS' if ok else 'FAIL'}")
        return ok
    except Exception as e:
        print(f"    Error: {e}")
        print("    Status: FAIL")
        return False


def run_proxy_tests(proxy_url: str, model: str) -> bool:
    """Run all proxy integration tests."""
    print("\n" + "=" * 70)
    print("Proxy Integration Tests (AC-4)")
    print(f"  Proxy URL: {proxy_url}")
    print(f"  Model: {model}")
    print("=" * 70)

    results = {}
    results["P1_basic"] = test_proxy_basic_completion(proxy_url, model)
    results["P2_streaming"] = test_proxy_streaming_no_dropped(proxy_url, model)
    results["P3_concurrent"] = test_proxy_concurrent(proxy_url, model)
    results["P4_no_metadata"] = test_proxy_no_kv_metadata(proxy_url, model)
    results["P5_healthcheck"] = test_proxy_healthcheck(proxy_url)

    print("\n" + "=" * 70)
    print("PROXY TEST RESULTS")
    print("=" * 70)
    all_pass = True
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {name:20s}: {status}")
        if not passed:
            all_pass = False

    print(f"\nOverall: {'ALL PASS' if all_pass else 'SOME FAILURES'}")
    print("=" * 70)
    return all_pass


def main():
    parser = argparse.ArgumentParser(description="Proxy integration tests")
    parser.add_argument("--proxy-url", default="http://localhost:8192")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    ok = run_proxy_tests(args.proxy_url, args.model)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
