"""
Offline migration controller for decode-stage migration testing.

This is a Python harness that orchestrates the full Prefill -> Decode1 -> Decode2
flow without relying on streaming. It's the foundation for correctness testing
before the migration proxy handles this in production.

The controller:
  1. Sends a prompt to the Prefill instance
  2. Collects kv_transfer_params from the prefill response
  3. Sends a decode request to Decode1 with the KV params
  4. After N tokens, triggers migration:
     a. Stops generation on Decode1
     b. Collects the current request state (KV refs, generated tokens)
     c. Submits a resume request to Decode2
  5. Collects the full output for correctness comparison

Usage:
  python chunked_decoding/migration_controller.py \
    --prefill-url http://10.164.60.10:8100 \
    --decode1-url http://10.164.60.10:8200 \
    --decode2-url http://10.164.60.11:8300 \
    --model Qwen/Qwen3-0.6B \
    --prompt "The quick brown fox" \
    --migrate-after 10 \
    --max-tokens 50
"""

import argparse
import json
import logging
import os
import time
from typing import Any

import openai
import requests

from chunked_decoding.migration_state import (
    MigratableRequestState,
    MigrationConfig,
)

logger = logging.getLogger(__name__)


def generate_on_instance(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    kv_transfer_params: dict | None = None,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate tokens on a single vLLM instance.

    Returns the full response including kv_transfer_params if available.
    """
    client = openai.OpenAI(api_key="EMPTY", base_url=f"{base_url}/v1")

    extra_body = {}
    if kv_transfer_params:
        extra_body["kv_transfer_params"] = kv_transfer_params

    completion = client.completions.create(
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        extra_body=extra_body or None,
    )

    result = {
        "text": completion.choices[0].text,
        "finish_reason": completion.choices[0].finish_reason,
        "usage": {
            "prompt_tokens": completion.usage.prompt_tokens,
            "completion_tokens": completion.usage.completion_tokens,
            "total_tokens": completion.usage.total_tokens,
        },
    }

    # Extract kv_transfer_params from raw response if available
    raw = completion.model_dump()
    if "kv_transfer_params" in raw:
        result["kv_transfer_params"] = raw["kv_transfer_params"]

    return result


def prefill_request(
    prefill_url: str,
    model: str,
    prompt: str,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Send a prefill-only request (max_tokens=1) and collect KV params.

    This mimics what the proxy does: send to prefill with do_remote_decode=True
    so the prefill instance saves KV and returns transfer params.
    """
    url = f"{prefill_url}/v1/completions"
    data = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
        "kv_transfer_params": {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "remote_engine_id": None,
            "remote_block_ids": None,
            "remote_host": None,
            "remote_port": None,
        },
    }
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    response = requests.post(url, json=data, headers=headers, timeout=120)
    response.raise_for_status()
    result = response.json()

    kv_params = result.get("kv_transfer_params", {})
    logger.info("Prefill complete. KV transfer params: %s", json.dumps(kv_params, indent=2))

    return {
        "kv_transfer_params": kv_params,
        "prefill_response": result,
    }


def decode_with_kv(
    decode_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    kv_transfer_params: dict,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Send a decode request with pre-loaded KV cache from prefill."""
    url = f"{decode_url}/v1/completions"
    data = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
        "kv_transfer_params": kv_transfer_params,
    }
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    response = requests.post(url, json=data, headers=headers, timeout=120)
    response.raise_for_status()
    result = response.json()

    text = result["choices"][0]["text"]
    logger.info("Decode complete. Generated %d chars: %s...", len(text), text[:80])

    return {
        "text": text,
        "finish_reason": result["choices"][0]["finish_reason"],
        "full_response": result,
    }


def run_baseline(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
) -> str:
    """Run a baseline (non-disaggregated) completion for comparison."""
    result = generate_on_instance(
        url, model, prompt, max_tokens, temperature=temperature, seed=seed
    )
    return result["text"]


def run_disagg_no_migration(
    prefill_url: str,
    decode_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
) -> str:
    """Run disaggregated prefill->decode without migration."""
    # Step 1: Prefill
    prefill_result = prefill_request(prefill_url, model, prompt, temperature, seed)
    kv_params = prefill_result["kv_transfer_params"]

    # Step 2: Decode (full generation on a single decode instance)
    decode_result = decode_with_kv(
        decode_url, model, prompt, max_tokens, kv_params, temperature, seed
    )
    return decode_result["text"]


def migrate_from_decode(decode_url: str, request_id: str) -> dict[str, Any]:
    """Trigger migration export on a decode instance via /v1/migrate API.

    This calls the vLLM /v1/migrate endpoint which:
    1. Pauses the running request
    2. Exports KV blocks via the connector (keeps them alive for RDMA read)
    3. Returns kv_transfer_params + migration state (generated tokens, etc.)

    Returns:
        dict with kv_transfer_params, generated_token_ids, prompt_token_ids,
        num_computed_tokens, sampling_params
    """
    url = f"{decode_url}/v1/migrate"
    data = {"request_id": request_id}
    headers = {"Content-Type": "application/json"}

    response = requests.post(url, json=data, headers=headers, timeout=30)
    response.raise_for_status()
    result = response.json()

    logger.info(
        "Migration export complete for %s: %d computed tokens, "
        "%d generated tokens, kv_transfer_params keys: %s",
        request_id,
        result.get("num_computed_tokens", 0),
        len(result.get("generated_token_ids", [])),
        list(result.keys()),
    )
    return result


def run_disagg_with_migration(
    prefill_url: str,
    decode1_url: str,
    decode2_url: str,
    model: str,
    prompt: str,
    migrate_after: int,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
) -> str:
    """Run disaggregated prefill->decode1->decode2 with actual KV migration.

    Migration flow:
      1. Prefill on prefill instance -> get kv_transfer_params
      2. Decode1 generates migrate_after tokens using KV from prefill
      3. Call /v1/migrate on Decode1 to export KV + get migration state
      4. Send resume request to Decode2 with Decode1's kv_transfer_params
      5. Decode2 RDMA-loads KV from Decode1 and continues generating
    """
    # Step 1: Prefill
    logger.info("=== Step 1: Prefill on %s ===", prefill_url)
    prefill_result = prefill_request(prefill_url, model, prompt, temperature, seed)
    kv_params = prefill_result["kv_transfer_params"]

    # Step 2: Decode1 (generate migrate_after tokens)
    logger.info(
        "=== Step 2: Decode1 on %s (first %d tokens) ===",
        decode1_url, migrate_after)
    decode1_result = decode_with_kv(
        decode1_url, model, prompt, migrate_after, kv_params, temperature, seed
    )
    first_part = decode1_result["text"]
    logger.info("Decode1 generated: %s", first_part)

    remaining_tokens = max_tokens - migrate_after
    if remaining_tokens <= 0:
        return first_part

    # Step 3: Trigger migration export on Decode1
    # This uses the /v1/migrate API to pause the request, export KV blocks,
    # and get kv_transfer_params for the downstream instance.
    logger.info("=== Step 3: Migrate from Decode1 ===")
    request_id = decode1_result.get("full_response", {}).get(
        "id", "unknown")

    try:
        migration_result = migrate_from_decode(decode1_url, request_id)
        migration_kv_params = {
            k: v for k, v in migration_result.items()
            if k in (
                "do_remote_prefill", "do_remote_decode",
                "remote_block_ids", "remote_engine_id",
                "remote_request_id", "remote_host", "remote_port",
                "tp_size",
            )
        }
        has_kv_transfer = bool(migration_kv_params.get("remote_block_ids"))
    except Exception as e:
        logger.warning(
            "Migration export failed (%s), falling back to re-prefill", e)
        migration_kv_params = {}
        has_kv_transfer = False

    # Step 4: Resume on Decode2
    logger.info(
        "=== Step 4: Resume on Decode2 %s (%d remaining tokens, "
        "kv_transfer=%s) ===",
        decode2_url, remaining_tokens, has_kv_transfer)

    # Build extended prompt: original prompt + tokens generated by Decode1.
    # This is the full context that Decode2 needs as its "prompt".
    # The KV from Decode1 covers all these tokens, so Decode2 loads
    # via RDMA instead of recomputing.
    extended_prompt = prompt + first_part

    decode2_result = decode_with_kv(
        decode2_url,
        model,
        extended_prompt,
        remaining_tokens,
        kv_transfer_params=migration_kv_params,
        temperature=temperature,
        seed=seed,
    )
    second_part = decode2_result["text"]
    logger.info("Decode2 generated: %s", second_part)

    return first_part + second_part


def main():
    parser = argparse.ArgumentParser(description="Migration controller")
    parser.add_argument("--prefill-url", type=str, required=True)
    parser.add_argument("--decode1-url", type=str, required=True)
    parser.add_argument("--decode2-url", type=str, default=None)
    parser.add_argument("--baseline-url", type=str, default=None)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prompt", type=str, default="The quick brown fox jumps over")
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--migrate-after", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mode",
        choices=["baseline", "disagg", "migration", "compare-all"],
        default="compare-all",
    )

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    results = {}

    if args.mode in ("baseline", "compare-all"):
        url = args.baseline_url or args.decode1_url
        print("\n=== Baseline (single instance) ===")
        baseline_text = run_baseline(
            url, args.model, args.prompt, args.max_tokens,
            args.temperature, args.seed
        )
        results["baseline"] = baseline_text
        print(f"Output: {baseline_text}")

    if args.mode in ("disagg", "compare-all"):
        print("\n=== Disaggregated (Prefill -> Decode1, no migration) ===")
        disagg_text = run_disagg_no_migration(
            args.prefill_url, args.decode1_url, args.model,
            args.prompt, args.max_tokens, args.temperature, args.seed
        )
        results["disagg"] = disagg_text
        print(f"Output: {disagg_text}")

    if args.mode in ("migration", "compare-all") and args.decode2_url:
        print(
            f"\n=== Migration (Prefill -> Decode1 -> Decode2, "
            f"migrate after {args.migrate_after} tokens) ==="
        )
        migration_text = run_disagg_with_migration(
            args.prefill_url, args.decode1_url, args.decode2_url,
            args.model, args.prompt, args.migrate_after,
            args.max_tokens, args.temperature, args.seed
        )
        results["migration"] = migration_text
        print(f"Output: {migration_text}")

    # Compare results
    if len(results) > 1:
        print("\n=== Comparison ===")
        keys = list(results.keys())
        all_match = True
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                match = results[keys[i]] == results[keys[j]]
                status = "MATCH" if match else "MISMATCH"
                print(f"{keys[i]} vs {keys[j]}: {status}")
                if not match:
                    all_match = False
                    print(f"  {keys[i]}: {results[keys[i]][:100]}")
                    print(f"  {keys[j]}: {results[keys[j]][:100]}")

        if all_match:
            print("\nAll outputs match! (bitwise token equivalence)")
        else:
            print("\nWARNING: Output mismatch detected!")
            print(
                "This may indicate a bug in the migration flow. "
                "With greedy decoding (temperature=0), all modes "
                "should produce identical output."
            )


if __name__ == "__main__":
    main()
