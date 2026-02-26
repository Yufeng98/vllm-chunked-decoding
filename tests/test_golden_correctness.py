"""
Golden correctness test for disaggregated prefill and decode-stage migration.

Compares outputs from:
  1. Baseline (single-instance) serving
  2. Disaggregated (Prefill -> Decode) serving
  3. Migration (Prefill -> Decode1 -> Decode2) serving [when available]

All comparisons use greedy decoding (temperature=0, seed=42) with Qwen3-0.6B
to ensure bitwise-identical token output.

Usage:
  # Run against baseline instance:
  python tests/test_golden_correctness.py --mode baseline --url http://localhost:8000

  # Run against disagg proxy and compare with saved baseline:
  python tests/test_golden_correctness.py --mode disagg --url http://localhost:8192

  # Run against migration proxy and compare:
  python tests/test_golden_correctness.py --mode migration --url http://localhost:8192

  # Run full pipeline (saves baseline then compares disagg):
  python tests/test_golden_correctness.py --mode full \
    --baseline-url http://localhost:8000 \
    --disagg-url http://localhost:8192
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import openai
import requests

# Default test configuration
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
MAX_OUTPUT_TOKENS = 50
TEMPERATURE = 0.0
SEED = 42

# Fixed prompts for golden test
GOLDEN_PROMPTS = [
    (
        "The quick brown fox jumps over the lazy dog. "
        "This sentence contains every letter of the English alphabet. "
        "Please continue this paragraph about"
    ),
    (
        "In the year 2024, artificial intelligence has made significant "
        "progress in natural language processing. The key breakthroughs "
        "include transformer architectures and"
    ),
    (
        "def fibonacci(n):\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    return fibonacci(n-1) + fibonacci(n-2)\n\n"
        "# This function computes"
    ),
]

GOLDEN_OUTPUTS_FILE = "tests/.golden_outputs.json"


def check_server_health(url: str, timeout: int = 10) -> bool:
    """Check if a vLLM server or proxy is healthy."""
    for endpoint in ["/health", "/healthcheck"]:
        try:
            resp = requests.get(f"{url}{endpoint}", timeout=timeout)
            if resp.status_code == 200:
                return True
        except requests.exceptions.RequestException:
            continue
    return False


def wait_for_server(url: str, max_wait: int = 300) -> bool:
    """Wait for a server to become healthy."""
    start = time.time()
    while time.time() - start < max_wait:
        if check_server_health(url):
            return True
        time.sleep(2)
    return False


def generate_completions(
    base_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int = MAX_OUTPUT_TOKENS,
) -> dict[str, str]:
    """Generate completions for all prompts using greedy decoding."""
    client = openai.OpenAI(api_key="EMPTY", base_url=f"{base_url}/v1")
    outputs = {}

    for prompt in prompts:
        completion = client.completions.create(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=TEMPERATURE,
            seed=SEED,
        )
        output_text = completion.choices[0].text
        outputs[prompt] = output_text
        print(f"  Prompt: {prompt[:60]}...")
        print(f"  Output: {output_text[:80]}...")
        print()

    return outputs


def save_golden_outputs(outputs: dict[str, str], filepath: str) -> None:
    """Save golden outputs to a JSON file."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(outputs, f, indent=2)
    print(f"Saved golden outputs to {filepath}")


def load_golden_outputs(filepath: str) -> dict[str, str]:
    """Load golden outputs from a JSON file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Golden outputs file not found: {filepath}. "
            "Run with --mode baseline first."
        )
    with open(filepath) as f:
        return json.load(f)


def compare_outputs(
    baseline: dict[str, str],
    test: dict[str, str],
    mode: str,
) -> bool:
    """Compare test outputs against baseline. Returns True if all match."""
    all_match = True
    for prompt in baseline:
        if prompt not in test:
            print(f"FAIL: Prompt missing in {mode} output: {prompt[:60]}...")
            all_match = False
            continue
        if baseline[prompt] != test[prompt]:
            print(f"FAIL: Output mismatch for prompt: {prompt[:60]}...")
            print(f"  Baseline: {baseline[prompt][:100]}")
            print(f"  {mode}:    {test[prompt][:100]}")
            all_match = False
        else:
            print(f"PASS: {prompt[:60]}...")

    return all_match


def run_baseline(url: str, model: str, output_file: str) -> dict[str, str]:
    """Run baseline (single-instance) and save outputs."""
    print("=== Running baseline (single-instance) ===")
    if not wait_for_server(url, max_wait=60):
        raise RuntimeError(f"Baseline server at {url} is not ready")

    outputs = generate_completions(url, model, GOLDEN_PROMPTS)
    save_golden_outputs(outputs, output_file)
    return outputs


def run_disagg(url: str, model: str, baseline_file: str) -> bool:
    """Run disagg test and compare with baseline."""
    print("=== Running disaggregated prefill test ===")
    if not wait_for_server(url, max_wait=60):
        raise RuntimeError(f"Disagg proxy at {url} is not ready")

    baseline = load_golden_outputs(baseline_file)
    test_outputs = generate_completions(url, model, GOLDEN_PROMPTS)

    print("\n=== Comparing disagg vs baseline ===")
    return compare_outputs(baseline, test_outputs, "disagg")


def run_migration(url: str, model: str, baseline_file: str) -> bool:
    """Run migration test and compare with baseline."""
    print("=== Running decode-stage migration test ===")
    if not wait_for_server(url, max_wait=60):
        raise RuntimeError(f"Migration proxy at {url} is not ready")

    baseline = load_golden_outputs(baseline_file)
    test_outputs = generate_completions(url, model, GOLDEN_PROMPTS)

    print("\n=== Comparing migration vs baseline ===")
    return compare_outputs(baseline, test_outputs, "migration")


def main():
    parser = argparse.ArgumentParser(description="Golden correctness test")
    parser.add_argument(
        "--mode",
        choices=["baseline", "disagg", "migration", "full"],
        required=True,
        help="Test mode",
    )
    parser.add_argument("--url", type=str, help="Server URL for single-mode tests")
    parser.add_argument("--baseline-url", type=str, help="Baseline URL (for full mode)")
    parser.add_argument("--disagg-url", type=str, help="Disagg proxy URL (for full mode)")
    parser.add_argument("--migration-url", type=str, help="Migration proxy URL")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--output-file", type=str, default=GOLDEN_OUTPUTS_FILE)
    args = parser.parse_args()

    if args.mode == "baseline":
        if not args.url:
            parser.error("--url required for baseline mode")
        run_baseline(args.url, args.model, args.output_file)
        print("\nBaseline outputs saved. Run disagg/migration mode to compare.")
        sys.exit(0)

    elif args.mode == "disagg":
        if not args.url:
            parser.error("--url required for disagg mode")
        success = run_disagg(args.url, args.model, args.output_file)
        sys.exit(0 if success else 1)

    elif args.mode == "migration":
        if not args.url:
            parser.error("--url required for migration mode")
        success = run_migration(args.url, args.model, args.output_file)
        sys.exit(0 if success else 1)

    elif args.mode == "full":
        baseline_url = args.baseline_url or args.url
        disagg_url = args.disagg_url or args.url
        if not baseline_url or not disagg_url:
            parser.error("--baseline-url and --disagg-url required for full mode")

        baseline_outputs = run_baseline(baseline_url, args.model, args.output_file)

        print()
        success = run_disagg(disagg_url, args.model, args.output_file)

        if args.migration_url:
            print()
            migration_success = run_migration(
                args.migration_url, args.model, args.output_file
            )
            success = success and migration_success

        if success:
            print("\n=== ALL TESTS PASSED ===")
        else:
            print("\n=== SOME TESTS FAILED ===")
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
