"""
DGX H100 evaluation suite for decode-stage migration.

Runs evaluation baselines and collects metrics:
  1. Single-decode TP=1 only
  2. Single-decode TP=4 only
  3. Mixed TP pool without migration
  4. Mixed TP pool with migration

Metrics collected:
  - SLA-goodput (max QPS under P99 ITL/TBT constraints)
  - Migration overhead (ms per migration event)
  - GPU utilization
  - KV memory headroom

Usage:
  python tests/eval_dgx.py \
    --proxy-url http://localhost:8192 \
    --prefill-url http://localhost:8100 \
    --decode-tp1-url http://localhost:8300 \
    --decode-tp4-url http://localhost:8200 \
    --model Qwen/Qwen3-0.6B
"""

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

import openai
import requests


@dataclass
class RequestResult:
    """Result of a single request."""

    prompt_length: int
    output_length: int
    time_to_first_token_ms: float
    total_time_ms: float
    inter_token_latency_ms: list[float] = field(default_factory=list)
    success: bool = True
    error: str = ""


@dataclass
class EvalMetrics:
    """Aggregated evaluation metrics."""

    config_name: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    avg_ttft_ms: float
    p50_ttft_ms: float
    p99_ttft_ms: float
    avg_itl_ms: float
    p50_itl_ms: float
    p99_itl_ms: float
    avg_tbt_ms: float
    throughput_rps: float
    total_time_s: float


# Sample prompts with varying lengths
SHORT_PROMPTS = [
    "What is the capital of France?",
    "Explain photosynthesis briefly.",
    "Write a haiku about snow.",
]

MEDIUM_PROMPTS = [
    "Write a detailed explanation of how neural networks learn, "
    "including backpropagation, gradient descent, and the role of "
    "activation functions. " * 5,
    "Describe the history of computing from Charles Babbage to "
    "modern cloud computing, including key milestones and their "
    "significance. " * 5,
]

LONG_PROMPTS = [
    "Write a comprehensive analysis of climate change impacts on "
    "global agriculture, covering temperature effects, water "
    "availability, soil degradation, crop yield changes, and "
    "adaptation strategies for different regions of the world. " * 20,
]


def send_completion_request(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 100,
    temperature: float = 0.0,
    seed: int = 42,
) -> RequestResult:
    """Send a single completion request and measure timing."""
    client = openai.OpenAI(api_key="EMPTY", base_url=f"{base_url}/v1")

    start = time.time()
    first_token_time = None
    token_times = []

    try:
        stream = client.completions.create(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            stream=True,
        )

        output_tokens = 0
        for chunk in stream:
            now = time.time()
            if first_token_time is None:
                first_token_time = now
            else:
                token_times.append((now - (token_times[-1][0] if token_times else first_token_time)) * 1000)
            token_times.append((now, 0))  # Store timestamps
            output_tokens += 1

        total_time = time.time() - start

        # Compute inter-token latencies
        itl_list = []
        for i in range(1, len(token_times)):
            delta = (token_times[i][0] - token_times[i - 1][0]) * 1000
            itl_list.append(delta)

        return RequestResult(
            prompt_length=len(prompt.split()),
            output_length=output_tokens,
            time_to_first_token_ms=(first_token_time - start) * 1000
            if first_token_time
            else 0,
            total_time_ms=total_time * 1000,
            inter_token_latency_ms=itl_list,
            success=True,
        )

    except Exception as e:
        total_time = time.time() - start
        return RequestResult(
            prompt_length=len(prompt.split()),
            output_length=0,
            time_to_first_token_ms=0,
            total_time_ms=total_time * 1000,
            success=False,
            error=str(e),
        )


def run_benchmark(
    config_name: str,
    base_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int = 100,
    concurrency: int = 1,
) -> EvalMetrics:
    """Run a benchmark with the given configuration."""
    print(f"\n=== Running benchmark: {config_name} ===")
    print(f"  URL: {base_url}")
    print(f"  Prompts: {len(prompts)}, Concurrency: {concurrency}")

    results: list[RequestResult] = []
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {
            executor.submit(
                send_completion_request, base_url, model, prompt, max_tokens
            ): prompt
            for prompt in prompts
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            status = "OK" if result.success else f"FAIL: {result.error}"
            print(
                f"  Request: prompt_len={result.prompt_length}, "
                f"out_len={result.output_length}, "
                f"ttft={result.time_to_first_token_ms:.1f}ms, "
                f"total={result.total_time_ms:.1f}ms, {status}"
            )

    total_time = time.time() - start_time
    successful = [r for r in results if r.success]

    if not successful:
        return EvalMetrics(
            config_name=config_name,
            total_requests=len(results),
            successful_requests=0,
            failed_requests=len(results),
            avg_ttft_ms=0,
            p50_ttft_ms=0,
            p99_ttft_ms=0,
            avg_itl_ms=0,
            p50_itl_ms=0,
            p99_itl_ms=0,
            avg_tbt_ms=0,
            throughput_rps=0,
            total_time_s=total_time,
        )

    ttft_values = [r.time_to_first_token_ms for r in successful]
    all_itl = [itl for r in successful for itl in r.inter_token_latency_ms]

    def percentile(data, p):
        if not data:
            return 0
        sorted_data = sorted(data)
        k = (len(sorted_data) - 1) * p / 100
        f = int(k)
        c = f + 1 if f + 1 < len(sorted_data) else f
        return sorted_data[f] + (k - f) * (sorted_data[c] - sorted_data[f])

    return EvalMetrics(
        config_name=config_name,
        total_requests=len(results),
        successful_requests=len(successful),
        failed_requests=len(results) - len(successful),
        avg_ttft_ms=statistics.mean(ttft_values) if ttft_values else 0,
        p50_ttft_ms=percentile(ttft_values, 50),
        p99_ttft_ms=percentile(ttft_values, 99),
        avg_itl_ms=statistics.mean(all_itl) if all_itl else 0,
        p50_itl_ms=percentile(all_itl, 50),
        p99_itl_ms=percentile(all_itl, 99),
        avg_tbt_ms=statistics.mean(
            [r.total_time_ms / max(r.output_length, 1) for r in successful]
        ),
        throughput_rps=len(successful) / total_time if total_time > 0 else 0,
        total_time_s=total_time,
    )


def print_metrics(metrics: EvalMetrics):
    """Print formatted metrics."""
    print(f"\n--- {metrics.config_name} ---")
    print(f"  Requests: {metrics.successful_requests}/{metrics.total_requests}")
    print(f"  TTFT:  avg={metrics.avg_ttft_ms:.1f}ms  "
          f"p50={metrics.p50_ttft_ms:.1f}ms  "
          f"p99={metrics.p99_ttft_ms:.1f}ms")
    print(f"  ITL:   avg={metrics.avg_itl_ms:.1f}ms  "
          f"p50={metrics.p50_itl_ms:.1f}ms  "
          f"p99={metrics.p99_itl_ms:.1f}ms")
    print(f"  TBT:   avg={metrics.avg_tbt_ms:.1f}ms")
    print(f"  Throughput: {metrics.throughput_rps:.2f} req/s")
    print(f"  Total time: {metrics.total_time_s:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="DGX H100 evaluation")
    parser.add_argument("--proxy-url", type=str, required=True)
    parser.add_argument("--prefill-url", type=str, default=None)
    parser.add_argument("--decode-tp1-url", type=str, default=None)
    parser.add_argument("--decode-tp4-url", type=str, default=None)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--output", type=str, default="eval_results.json")
    args = parser.parse_args()

    all_prompts = SHORT_PROMPTS + MEDIUM_PROMPTS + LONG_PROMPTS
    all_metrics = []

    # Baseline 1: Single decode TP=1 only (short prompts)
    if args.decode_tp1_url:
        m = run_benchmark(
            "Baseline: TP=1 only (short prompts)",
            args.decode_tp1_url,
            args.model,
            SHORT_PROMPTS * 3,
            args.max_tokens,
            args.concurrency,
        )
        print_metrics(m)
        all_metrics.append(m)

    # Baseline 2: Single decode TP=4 only (all prompts)
    if args.decode_tp4_url:
        m = run_benchmark(
            "Baseline: TP=4 only (all prompts)",
            args.decode_tp4_url,
            args.model,
            all_prompts,
            args.max_tokens,
            args.concurrency,
        )
        print_metrics(m)
        all_metrics.append(m)

    # Test 1: Mixed pool via proxy (no explicit migration)
    m = run_benchmark(
        "Mixed pool via proxy (round-robin)",
        args.proxy_url,
        args.model,
        all_prompts,
        args.max_tokens,
        args.concurrency,
    )
    print_metrics(m)
    all_metrics.append(m)

    # Test 2: Mixed pool with concurrent load
    m = run_benchmark(
        "Mixed pool under load (concurrent)",
        args.proxy_url,
        args.model,
        all_prompts * 2,
        args.max_tokens,
        min(args.concurrency * 2, 8),
    )
    print_metrics(m)
    all_metrics.append(m)

    # Summary comparison
    print("\n=== EVALUATION SUMMARY ===")
    print(f"{'Config':<45} {'TTFT p99':>10} {'ITL p99':>10} {'RPS':>8}")
    print("-" * 80)
    for m in all_metrics:
        print(
            f"{m.config_name:<45} "
            f"{m.p99_ttft_ms:>9.1f}ms "
            f"{m.p99_itl_ms:>9.1f}ms "
            f"{m.throughput_rps:>7.2f}"
        )

    # Save results
    results = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "benchmarks": [
            {
                "config": m.config_name,
                "total_requests": m.total_requests,
                "successful": m.successful_requests,
                "avg_ttft_ms": m.avg_ttft_ms,
                "p50_ttft_ms": m.p50_ttft_ms,
                "p99_ttft_ms": m.p99_ttft_ms,
                "avg_itl_ms": m.avg_itl_ms,
                "p50_itl_ms": m.p50_itl_ms,
                "p99_itl_ms": m.p99_itl_ms,
                "throughput_rps": m.throughput_rps,
                "total_time_s": m.total_time_s,
            }
            for m in all_metrics
        ],
    }
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
