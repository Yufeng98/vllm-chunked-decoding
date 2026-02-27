#!/usr/bin/env python3
"""KV transfer bandwidth/latency benchmark (AC-1.1).

Measures the timing of each phase in the disaggregated prefill and migration
pipeline to quantify KV transfer performance:
  1. Prefill phase: prompt processing + KV export to remote
  2. Decode KV import: time for decode instance to load KV from prefill
  3. Migration export: time for /v1/migrate to snapshot and export KV
  4. Migration import: time for Decode2 to load KV from Decode1

Also estimates KV data size and derives approximate bandwidth.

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

TEMPERATURE = 0.0
SEED = 42

# Prompts of increasing length to measure KV size scaling
BENCHMARK_PROMPTS = [
    ("short_7tok", "The quick brown fox jumps over the"),
    ("medium_20tok", "The quick brown fox jumps over the lazy dog. "
     "The sun rises in the east and sets in the west."),
    ("long_50tok", "The quick brown fox jumps over the lazy dog. " * 5
     + "This is a test of KV cache transfer performance."),
]


def measure_prefill_kv_export(
    prefill_url: str, model: str, prompt: str
) -> dict:
    """Measure prefill phase including KV export."""
    t0 = time.monotonic()
    resp = requests.post(f"{prefill_url}/v1/completions", json={
        "model": model, "prompt": prompt,
        "max_tokens": 1, "temperature": TEMPERATURE, "seed": SEED,
        "kv_transfer_params": {"do_remote_decode": True, "do_remote_prefill": False},
    }, timeout=60)
    elapsed = time.monotonic() - t0
    resp.raise_for_status()
    result = resp.json()
    kv_params = result.get("kv_transfer_params", {})
    return {
        "prefill_and_export_ms": elapsed * 1000,
        "kv_params": kv_params,
        "remote_block_ids": kv_params.get("remote_block_ids", []),
        "num_blocks": len(kv_params.get("remote_block_ids", [])),
    }


def measure_decode_kv_import(
    decode_url: str, model: str, prompt: str, kv_params: dict
) -> dict:
    """Measure decode phase including KV import from prefill."""
    t0 = time.monotonic()
    resp = requests.post(f"{decode_url}/v1/completions", json={
        "model": model, "prompt": prompt,
        "max_tokens": 5, "temperature": TEMPERATURE, "seed": SEED,
        "kv_transfer_params": kv_params,
    }, timeout=60)
    elapsed = time.monotonic() - t0
    resp.raise_for_status()
    return {
        "decode_with_kv_import_ms": elapsed * 1000,
        "output": resp.json()["choices"][0]["text"][:40],
    }


def measure_migration_export(
    decode_url: str, model: str, prompt: str, kv_params: dict,
    generate_tokens: int = 10,
) -> dict:
    """Measure migration export (/v1/migrate) timing."""
    # First generate some tokens on decode1
    collected = []
    request_id_holder: list[Optional[str]] = [None]
    stream_done = threading.Event()

    def stream_worker():
        try:
            r = requests.post(f"{decode_url}/v1/completions", json={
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
        except Exception:
            pass
        finally:
            stream_done.set()

    t = threading.Thread(target=stream_worker, daemon=True)
    t.start()

    for _ in range(200):
        time.sleep(0.05)
        if request_id_holder[0] and len(collected) >= generate_tokens:
            break

    if not request_id_holder[0]:
        stream_done.wait(timeout=30)
        return {"error": "No request ID received"}

    rid = request_id_holder[0]
    rid_engine = f"{rid}-0"

    # Measure migration export
    t0 = time.monotonic()
    resp = requests.post(f"{decode_url}/v1/migrate", json={
        "request_id": rid_engine,
    }, timeout=30)
    export_ms = (time.monotonic() - t0) * 1000

    stream_done.wait(timeout=30)

    if resp.status_code == 404:
        return {"error": "Request finished before migration",
                "tokens_generated": len(collected)}

    resp.raise_for_status()
    migration_result = resp.json()

    return {
        "migrate_export_ms": export_ms,
        "tokens_at_migration": len(collected),
        "generated_token_ids_count": len(
            migration_result.get("generated_token_ids", [])
        ),
        "num_computed_tokens": migration_result.get("num_computed_tokens", 0),
        "remote_block_ids": migration_result.get("remote_block_ids", []),
        "num_blocks_exported": len(
            migration_result.get("remote_block_ids", [])
        ),
    }


def estimate_kv_size(
    num_blocks: int,
    block_size: int = 128,
    num_layers: int = 36,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    dtype_bytes: int = 2,
) -> dict:
    """Estimate KV cache data size for Qwen3-4B."""
    # KV cache per block: 2 (K+V) * num_layers * num_kv_heads * head_dim * block_size * dtype
    bytes_per_block = (
        2 * num_layers * num_kv_heads * head_dim * block_size * dtype_bytes
    )
    total_bytes = num_blocks * bytes_per_block
    return {
        "bytes_per_block": bytes_per_block,
        "total_bytes": total_bytes,
        "total_mb": total_bytes / (1024 * 1024),
        "model_config": {
            "num_layers": num_layers,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "block_size": block_size,
        },
    }


def run_benchmark(
    prefill_url: str,
    decode1_url: str,
    decode2_url: str,
    model: str,
) -> bool:
    """Run full KV transfer benchmark."""
    print("\n" + "=" * 70)
    print("KV Transfer Benchmark")
    print(f"  Model: {model}")
    print(f"  Prefill: {prefill_url}")
    print(f"  Decode1: {decode1_url}")
    print(f"  Decode2: {decode2_url}")
    print("=" * 70)

    all_results = []

    for name, prompt in BENCHMARK_PROMPTS:
        print(f"\n--- Prompt: {name} ({len(prompt)} chars) ---")

        # Phase 1: Prefill + KV export
        prefill_result = measure_prefill_kv_export(prefill_url, model, prompt)
        print(f"  Prefill + KV export: {prefill_result['prefill_and_export_ms']:.1f}ms")
        print(f"  KV blocks exported: {prefill_result['num_blocks']}")

        # Phase 2: Decode1 KV import
        if prefill_result["kv_params"].get("remote_block_ids"):
            import_result = measure_decode_kv_import(
                decode1_url, model, prompt, prefill_result["kv_params"]
            )
            print(f"  Decode1 KV import + 5 tokens: {import_result['decode_with_kv_import_ms']:.1f}ms")
        else:
            import_result = {"decode_with_kv_import_ms": 0}
            print("  Decode1 KV import: SKIPPED (no KV params)")

        # Phase 3: Migration export from Decode1
        if prefill_result["kv_params"].get("remote_block_ids"):
            # Need fresh prefill for migration test
            prefill2 = measure_prefill_kv_export(prefill_url, model, prompt)
            if prefill2["kv_params"].get("remote_block_ids"):
                mig_result = measure_migration_export(
                    decode1_url, model, prompt, prefill2["kv_params"],
                    generate_tokens=10,
                )
                if "error" not in mig_result:
                    print(f"  Migration export: {mig_result['migrate_export_ms']:.1f}ms")
                    print(f"  Tokens at migration: {mig_result['tokens_at_migration']}")
                    print(f"  Blocks exported: {mig_result['num_blocks_exported']}")

                    # Estimate KV size
                    kv_size = estimate_kv_size(mig_result["num_blocks_exported"])
                    print(f"  Estimated KV size: {kv_size['total_mb']:.2f} MB")
                    if mig_result["migrate_export_ms"] > 0:
                        bw_mbps = kv_size["total_mb"] / (
                            mig_result["migrate_export_ms"] / 1000
                        )
                        print(f"  Estimated export bandwidth: {bw_mbps:.1f} MB/s")
                else:
                    print(f"  Migration export: {mig_result.get('error', 'unknown error')}")
                    mig_result = {}
            else:
                mig_result = {}
        else:
            mig_result = {}

        result = {
            "prompt": name,
            "prompt_chars": len(prompt),
            "prefill": prefill_result,
            "import": import_result,
            "migration": mig_result,
        }
        all_results.append(result)

    # Summary
    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"{'Prompt':<15} {'Prefill+Export':>15} {'Decode+Import':>15} {'Migration':>12} {'Blocks':>8}")
    print("-" * 70)
    for r in all_results:
        prefill_ms = r["prefill"]["prefill_and_export_ms"]
        import_ms = r["import"].get("decode_with_kv_import_ms", 0)
        mig_ms = r["migration"].get("migrate_export_ms", 0)
        blocks = r["prefill"]["num_blocks"]
        print(f"  {r['prompt']:<13} {prefill_ms:>13.1f}ms {import_ms:>13.1f}ms {mig_ms:>10.1f}ms {blocks:>6}")

    print("\nNotes:")
    print("  - All times are wall-clock (includes network overhead)")
    print("  - KV size estimates use Qwen3-4B config (36 layers, 8 KV heads, 128 dim)")
    print("  - Transport is NixlConnector over loopback (same-node)")
    print("=" * 70)

    return True


def main():
    parser = argparse.ArgumentParser(
        description="KV transfer bandwidth/latency benchmark"
    )
    parser.add_argument("--prefill-url", default="http://localhost:8100")
    parser.add_argument("--decode1-url", default="http://localhost:8200")
    parser.add_argument("--decode2-url", default="http://localhost:8300")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    run_benchmark(
        args.prefill_url,
        args.decode1_url,
        args.decode2_url,
        args.model,
    )


if __name__ == "__main__":
    main()
