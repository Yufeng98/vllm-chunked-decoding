# Decode-Stage Migration for vLLM with Heterogeneous Tensor Parallelism

## Goal Description

Modify vLLM to support **decode-stage request migration** between serving instances with different tensor parallelism (TP) configurations. The end state is a single DGX H100 running a prefill instance and multiple decode instances (TP=1, TP=2, TP=4), where requests are routed by context length and dynamically migrated between decode instances as their context grows.

Development proceeds on two GH200 nodes (1 GPU each, connected via InfiniBand) using Qwen3-0.6B, then ports to DGX H100 for evaluation.

**Repository**: Fork at `git@github.com:Yufeng98/vllm.git` (tracking latest vLLM main branch).

**Dev environment**: GH200 node 1 (10.164.60.10) and node 2 (10.164.60.11), shared home directory, InfiniBand interconnect. Since both nodes share the home directory, a single development session on node 1 with SSH to node 2 for launching remote instances is sufficient.

## Acceptance Criteria

Following TDD philosophy, each criterion includes positive and negative tests for deterministic verification. Use Qwen3-0.6B for all correctness tests during development.

- AC-1: Baseline disaggregated prefill pipeline (Prefill → Decode) works across two GH200 nodes using NixlConnector over InfiniBand
  - Positive Tests (expected to PASS):
    - A fixed prompt with greedy decoding produces identical output tokens whether run on a single instance or via the disaggregated Prefill→Decode pipeline
    - KV transfer completes over IB and the decode instance successfully continues generation from the transferred KV cache
    - Multiple sequential requests each produce correct output through the pipeline
  - Negative Tests (expected to FAIL):
    - A request sent to the decode instance without prior KV transfer from prefill should fail or produce incorrect output (missing KV)
    - Launching the pipeline with an invalid NixlConnector backend configuration should raise a clear error
  - AC-1.1: KV transfer bandwidth/latency over IB is measured and logged
    - Positive: A benchmark script reports transfer time per layer and aggregate bandwidth
    - Negative: Transfer metrics are not silently dropped; missing instrumentation triggers a test failure

- AC-2: Decode-stage migration (Decode1 → Decode2) works for same-TP instances (TP=1 → TP=1)
  - Positive Tests (expected to PASS):
    - With greedy decoding and a fixed seed, a request that migrates from Decode1 to Decode2 after N tokens produces bitwise-identical output to a request that stays on Decode1 for the full generation
    - The migratable request state (request_id, sampling params, generated tokens, KV blocks) is fully transferred and Decode2 continues seamlessly
    - Migration at different configurable checkpoint intervals (e.g., 64, 128, 256 tokens) all produce correct output
  - Negative Tests (expected to FAIL):
    - A migration attempt with corrupted/incomplete request state should fail with a descriptive error, not produce silently wrong output
    - Attempting to resume a request on Decode2 without completing the KV transfer should be rejected
  - AC-2.1: Migration overhead is measured
    - Positive: Wall time of migration boundary (export + transfer + import) is logged per migration event
    - Negative: A migration that takes anomalously long (e.g., due to a stalled transfer) triggers a timeout rather than hanging indefinitely

- AC-3: Decode-stage migration works across TP mismatch (TP=1 → TP=2, then TP=1 → TP=4)
  - Positive Tests (expected to PASS):
    - Greedy decoding correctness: a request migrated from TP=1 to TP=2 produces the same tokens as a baseline run entirely on TP=2 (given the same prompt and KV state)
    - Same correctness for TP=1 → TP=4 migration
    - KV head resharding is correct: each TP rank on the consumer receives exactly its expected slice of KV heads
    - Stochastic sampling (with fixed seed) also produces correct results after TP-mismatch migration
  - Negative Tests (expected to FAIL):
    - Sending unsharded KV (full heads) to a TP=4 consumer without resharding should produce incorrect attention outputs or a shape mismatch error
    - Metadata with wrong head_offset/head_count should cause the consumer to reject the transfer
  - AC-3.1: Stress test with mixed request lengths
    - Positive: A batch of short and long requests, with some migrating mid-decode, all produce correct output
    - Negative: Exceeding KV memory on the target instance triggers the fallback policy (continue on current lane or offload), not a crash

- AC-4: End-to-end online serving with migration supports OpenAI-compatible API
  - Positive Tests (expected to PASS):
    - A client using the OpenAI chat completions API can send requests and receive streamed responses, including during migration events (no dropped tokens)
    - The proxy correctly routes requests through Prefill → Decode1, and transparently switches to Decode2 upon migration
    - Multiple concurrent requests with interleaved migrations all complete correctly
  - Negative Tests (expected to FAIL):
    - A request whose migration target rejects it (memory pressure) should gracefully fall back, not return an error to the client
    - The proxy should not expose internal migration state (e.g., KV transfer metadata) in the API response

- AC-5: The system runs on a single DGX H100 with NVSwitch-backed KV transfer and heterogeneous TP decode pool
  - Positive Tests (expected to PASS):
    - The same correctness tests from AC-1 through AC-4 pass on DGX H100 using P2pNcclConnector (or NixlConnector with local fast-path)
    - GPU partition (e.g., Prefill on GPUs 0-1, Decode TP=4 on GPUs 4-7, Decode TP=1 on a remaining GPU) is configurable and functional
    - Evaluation baselines can be reproduced: single-decode TP=1-only, TP=4-only, mixed pool without migration, mixed pool with migration
  - Negative Tests (expected to FAIL):
    - Assigning overlapping GPU sets to different instances should fail at startup with a clear error
    - Running the IB-only connector configuration on intra-node DGX topology should either fail or fall back to a local transport, not silently use a slow path
  - AC-5.1: Evaluation metrics are collected
    - Positive: Benchmark reports SLA-goodput (max QPS under P99 ITL/TBT constraints), migration overhead (ms), GPU utilization, and KV memory headroom
    - Negative: Missing or incomplete metric collection is flagged as a test failure

## Path Boundaries

Path boundaries define the acceptable range of implementation quality and choices.

### Upper Bound (Maximum Acceptable Scope)

The implementation includes all five phases (A through E): baseline disaggregated prefill, same-TP decode migration, TP-mismatch migration with TpReshardNixlConnector, a production-quality OpenAI-compatible serving proxy with streaming and migration-aware routing (including advanced triggers based on predicted decode cost and queue delay), and a DGX H100 evaluation suite with comprehensive benchmarks comparing single-decode, mixed-pool, and migration-enabled configurations. Integration with vLLM Router (Option 2) for production-shaped routing. Full test coverage including golden correctness tests running in CI.

### Lower Bound (Minimum Acceptable Scope)

The implementation includes Phases A through C and a minimal Phase D: baseline disaggregated prefill, same-TP decode migration, TP=1→TP=4 migration via TpReshardNixlConnector, and a lightweight proxy (Option 1) that routes requests through the pipeline with basic streaming support. Correctness verified via greedy-decode golden tests. Phase E (DGX porting) may be deferred if GH200 validation is solid. Migration trigger uses a simple context-length threshold (no advanced cost prediction).

### Allowed Choices

- **KV transfer backend (GH200 dev)**: Must use NixlConnector with UCX backend for InfiniBand
- **KV transfer backend (DGX H100)**: Can use P2pNcclConnector or NixlConnector with local fast-path backend
- **TP-mismatch connector**: Must create a new connector (e.g., TpReshardNixlConnector) under `vllm/distributed/kv_transfer/kv_connector/v1/`; strategy is reshard-on-transfer (not in-situ reshard)
- **Serving proxy**: Can use either a lightweight custom proxy (Option 1, faster) or vLLM Router integration (Option 2, more production-shaped)
- **Migration check interval**: Configurable parameter, default 128 tokens
- **Test model**: Qwen3-0.6B for development; larger models may be used for DGX evaluation
- **vLLM base**: Latest main branch of the Yufeng98/vllm fork
- **Cannot use**: In-situ TP resharding within a single instance; this is explicitly ruled out in favor of reshard-on-transfer
- **Instance distribution on GH200**: All instances are TP=1 during development (1 GPU per node). Prefill and Decode1 on node 1, Decode2 on node 2 (or similar split with time-sharing on one node)

## Feasibility Hints and Suggestions

> **Note**: This section is for reference and understanding only. These are conceptual suggestions, not prescriptive requirements.

### Conceptual Approach

The core insight is that vLLM's existing disaggregated prefill infrastructure (`vllm/distributed/kv_transfer/`) already implements the Connector/LookupBuffer/Pipe abstraction for transferring KV caches between instances. Decode-stage migration reuses this same machinery with two key additions:

1. **Migration orchestration**: A controller (initially an offline Python harness, later integrated into the proxy) that decides when to migrate and coordinates the handoff:

```
# Pseudocode for migration controller
for each active_request on decode_instance:
    if tokens_generated % migration_check_interval == 0:
        if should_migrate(request, current_instance, target_pool):
            # 1. Stop scheduling on current instance
            current_instance.pause_request(request_id)
            # 2. Export KV + request state via connector
            kv_data = current_instance.export_kv(request_id)
            state = current_instance.export_request_state(request_id)
            # 3. Transfer to target
            target_instance.import_kv(kv_data)
            target_instance.resume_request(state)
            # 4. Free resources on source
            current_instance.free_request(request_id)
```

2. **TP-aware resharding** (for Phase C): The producer connector slices KV tensors along the head dimension before sending to each target TP rank:

```
# In TpReshardNixlConnector.save_kv_layer()
# kv shape: [num_tokens, num_kv_heads, head_dim]
heads_per_rank = num_kv_heads // target_tp_size
for rank_i in range(target_tp_size):
    start = rank_i * heads_per_rank
    end = start + heads_per_rank
    shard = kv[:, start:end, :]
    send_to_rank(rank_i, shard, metadata={
        "head_offset": start,
        "head_count": heads_per_rank,
        "block_table": block_mapping
    })
```

### Relevant References

- `vllm/distributed/kv_transfer/` — KV transfer infrastructure (Connector, LookupBuffer, Pipe)
- `vllm/distributed/kv_transfer/kv_connector/v1/` — V1 connector implementations (NixlConnector, P2pNcclConnector)
- vLLM disaggregated prefill example — proxy-based multi-instance serving topology
- vLLM Router — production routing with prefill/decode awareness
- `vllm/v1/core/sched/` — V1 scheduler (request lifecycle, scheduling decisions)
- `vllm/v1/engine/` — V1 engine (request submission, output handling)

## Dependencies and Sequence

### Milestones

1. **Milestone 1: Repository Setup and Baseline Disaggregated Prefill**
   - Clone the vLLM fork onto both GH200 nodes (shared home directory means single clone)
   - Build vLLM with NIXL/UCX support for InfiniBand
   - Run the official disaggregated prefill example with Qwen3-0.6B across two nodes
   - Validate correctness and measure KV transfer performance
   - **Satisfies**: AC-1

2. **Milestone 2: Same-TP Decode Migration (TP=1 → TP=1)**
   - Define the migratable request state schema (request_id, sequence_id, sampling params, generated tokens, KV block references)
   - Implement KV export/import hooks in the connector lifecycle for mid-decode handoff
   - Build an offline migration controller (Python harness) that orchestrates Prefill → Decode1 → Decode2
   - Implement configurable migration checkpoint interval (default 128 tokens)
   - Validate bitwise token equivalence between migrated and non-migrated runs
   - Measure migration overhead
   - **Satisfies**: AC-2
   - **Depends on**: Milestone 1

3. **Milestone 3: TP-Mismatch Migration**
   - Implement TpReshardNixlConnector under `vllm/distributed/kv_transfer/kv_connector/v1/`
   - Producer-side: slice KV by head dimension, send per-rank shards
   - Consumer-side: receive and write local shard into paged KV buffer
   - Metadata: include (num_kv_heads, head_offset, head_count, block_table) per request per layer
   - Validate TP=1 → TP=2 first, then TP=1 → TP=4
   - Note: TP mismatch testing on GH200 (1 GPU per node) requires a simulated or multi-process TP setup, or deferral to DGX H100 where multi-GPU TP is available
   - Greedy correctness, then stochastic sampling, then mixed-length stress test
   - **Satisfies**: AC-3
   - **Depends on**: Milestone 2

4. **Milestone 4: Online Serving with Migration**
   - Extend the disaggregated prefill proxy to support Prefill → Decode1 → Decode2 flow
   - Implement streaming: proxy holds client connection and streams tokens from whichever decode instance currently owns the request
   - Implement routing policy: initial assignment by prompt length, re-evaluation at each migration checkpoint
   - Implement failure handling: fallback to "continue on current lane" if target rejects
   - Implement migration cooldown to prevent thrashing
   - **Satisfies**: AC-4
   - **Depends on**: Milestone 2 (can start in parallel with Milestone 3 for same-TP serving)

5. **Milestone 5: DGX H100 Port and Evaluation**
   - Configure GPU partition (e.g., Prefill GPUs 0-1 TP=2, Decode TP=4 GPUs 4-7, Decode TP=1 on remaining GPU)
   - Switch connector backend to P2pNcclConnector or NixlConnector with local fast-path
   - Run all correctness tests from Milestones 1-4 on DGX
   - Run evaluation baselines: single-decode TP=1, single-decode TP=4, mixed pool without migration, mixed pool with migration
   - Collect metrics: SLA-goodput, migration overhead, GPU utilization, KV memory headroom
   - **Satisfies**: AC-5
   - **Depends on**: Milestones 3 and 4

### Dependency Graph

```
Milestone 1 (Baseline Disagg Prefill)
    │
    ▼
Milestone 2 (Same-TP Migration)
    │
    ├──────────────────┐
    ▼                  ▼
Milestone 3         Milestone 4
(TP Mismatch)       (Online Serving)
    │                  │
    └──────┬───────────┘
           ▼
    Milestone 5
    (DGX H100 Eval)
```

Milestones 3 and 4 can proceed in parallel after Milestone 2, as they address orthogonal concerns (TP resharding vs. serving infrastructure). Milestone 5 requires both to be complete.

## Implementation Notes

### Code Style Requirements
- Implementation code and comments must NOT contain plan-specific terminology such as "AC-", "Milestone", "Step", "Phase", or similar workflow markers
- These terms are for plan documentation only, not for the resulting codebase
- Use descriptive, domain-appropriate naming in code instead

### Development Environment Notes
- Both GH200 nodes share the home directory; a single clone of vLLM serves both nodes
- Launch remote instances on node 2 via SSH from node 1 (e.g., `ssh 10.164.60.11 "cd /path/to/vllm && python -m vllm.entrypoints.openai.api_server ..."`)
- All instances are TP=1 during GH200 development (1 GPU per node)
- TP mismatch (Milestone 3) may require simulated multi-rank testing on GH200 or deferral of full TP>1 validation to DGX H100

### Practical Constraints
- Start with non-streaming offline harness for migration correctness, then add streaming
- Maintain a golden correctness test: fixed prompt + greedy decode + Qwen3-0.6B, verifying token-level equivalence
- Keep the migration check interval as a configurable parameter (default 128 tokens) from the start
- TP mismatch implementation order: TP=1→TP=2 first, then TP=1→TP=4, then add TP=2 lane last

### Failure Handling Policy
- If the migration target rejects a request (e.g., memory pressure): fall back to "continue on current lane but lower max_new_tokens"
- Alternative fallback: use vLLM's offloading connector for temporary KV offload
- Implement a cooldown period after migration to avoid thrashing

--- Original Design Draft Start ---

I want to develop a feasible VLLM implementation plan. My ultimate goal is to deploy serving instances with TP values ​​of 1, 2, and 4 on a single DGX H100 server. However, during software development, I want to use two GH200 servers because these servers have low utilization and are not used by other users. These two GH200 servers are connected via InfiniBand. In the early stages of development, I want to build two VLLM serving instances on the two GH200 servers and then enable them to support moving a request from one serving instance to another during the decoding phase. This requires KVCache transfer, and I also want to use disaggregated prefill decoding, meaning I need to build three serving instances: prefill, decoding1, and decoding2. A request is initially assigned to the decoding1 instance and then moved to the decoding2 instance after a period of time. KVCache transfer will likely be via InfiniBand, and I also hope it will support KV transfer over NVSwitch. My ultimate goal is to build a prefill instance and multiple decoding instances on the DGX H100 server. For different request context lengths, short-context queries are assigned to the instance with a TP of 1, while long-context requests are assigned to the instance with a TP of 4. When the KV cache for short-context requests grows to a certain size, it will be migrated to the instance with a TP of 4, because this instance can better support long-context inference. Please develop a VLLM framework modification strategy, first writing and testing the code on the GH200 server, and finally, I hope to port it to the DGX H100 server for evaluation. I have folked a vllm repo: git@github.com:Yufeng98/vllm.git

0) Target architecture (end state)
Final (single DGX H100)

Prefill instance: tuned for TTFT (choose TP/PP as you like).

Decode pool on the same DGX:

TP=1 instance(s) for short contexts

TP=2 instance for mid contexts

TP=4 instance for long contexts

Routing policy (initial assignment): based on context length class.

Migration rule (decode-stage): if a TP=1 request’s context grows beyond a threshold, migrate it to TP=4 (or TP=2→TP=4).

KV transfer should work over NVSwitch/NVLink inside DGX using a connector backend (e.g., P2pNcclConnector) or NIXL with GPU-backed buffers. vLLM already lists P2pNcclConnector and NixlConnector among supported disagg-prefill connectors.

Development (two GH200 nodes over InfiniBand)

You’ll build three instances:

Prefill (Producer)

Decode1 (Consumer initially; then also Producer for migration)

Decode2 (Consumer for migration target)

You’ll test:

Prefill → Decode1 (standard disagg prefill)

Decode1 → Decode2 (your new decode-stage migration)

Use InfiniBand-friendly backend like NixlConnector with UCX (explicitly supported) for KV transfer across nodes.

1) Key idea for decode-stage migration in vLLM terms

vLLM’s disagg-prefill works by:

Running multiple vLLM instances

Using a KV connector to transfer KV caches from producer to consumer

The implementation lives under vllm/distributed/kv_transfer and is designed around Connector / LookupBuffer / Pipe.

Your migration Decode1 → Decode2 can reuse the exact same machinery if you add:

a notion of “handoff points” during decoding (e.g., every 128 tokens),

an orchestration layer that can pause scheduling a migrating request on Decode1, trigger KV export, and then resume the same request on Decode2 after KV import.

The main engineering work is not “how to send tensors” (connectors already do that), but:

when to export/import,

how to represent request state so Decode2 can continue seamlessly,

and (eventually) how to handle TP mismatch (TP=1 → TP=4) without “in-situ reshard” inside one instance.

2) Phased implementation plan (GH200 → DGX)
Phase A — Bring up baseline disaggregated prefill on GH200 (no migration yet)

Goal: establish the “prefill → decode” pipeline and KV transfer over InfiniBand.

Pick a vLLM version and freeze it

Use a known release branch (e.g., v0.16.x) and vendor it as a git submodule for your experiments.

Run the official disaggregated prefill example topology

vLLM’s online example uses a proxy that forwards the request to prefill and then to decode.

Enable KV transfer via NixlConnector over IB

vLLM supports NixlConnector and lets you specify NIXL backends like UCX (appropriate for IB).

Ray’s documentation (built around vLLM PD disagg) also describes NIXL as network KV transfer with backends like UCX/libfabric/EFA.

Acceptance tests

Correctness: generated text matches a baseline (single-instance decode) for fixed seeds.

Performance sanity: KV transfer bandwidth/latency measured under IB.

Deliverable: a stable 2-instance pipeline (Prefill → Decode1) across GH200 nodes.

Phase B — Add Decode1 → Decode2 migration with the same TP (TP=1 → TP=1)

Goal: validate “mid-decode handoff” logic before introducing TP mismatch.

Introduce “migratable request state”

Minimal state to transfer at boundary:

request_id / sequence_id

sampling params (temperature/top-p/etc.)

generated tokens so far (or logits-processor state if needed)

KV blocks (the big one)

Implement a “migration controller” (orchestrator)

Start with offline/integration harness (Python driver) rather than OpenAI streaming.

Control flow:

Send prompt to Prefill

Hand off to Decode1

After every N tokens (e.g., 128), decide “stay or migrate”

If migrate:

stop scheduling this request on Decode1

export KV via connector

submit a “resume request” on Decode2 that triggers KV import and continues generation

Where to hook in vLLM

You can leverage the KV connector lifecycle (scheduler-side metadata + worker-side load/save). The connector base supports load/save and event collection patterns.

KV transfer backend

Keep using NixlConnector(UCX) so it exercises IB.

Acceptance tests

Bitwise token equivalence across “no-migrate” vs “migrate then continue” (same sampling seed).

Migration overhead: wall time of the migration boundary (export + transfer + import).

Deliverable: Decode-stage migration works for TP-equal instances across GH200 nodes.

Phase C — Extend migration to TP mismatch (TP=1 → TP=2 → TP=4)

Goal: make TP specialization real: short stays on TP=1; once it becomes “long”, move to TP=4.

This is the hardest part. The key challenge is KV layout differences:

TP=1 holds KV for all KV heads locally.

TP=4 expects each rank to hold a shard of heads (or some partition consistent with your model-parallel attention kernel).

Strategy (recommended): do “reshard on transfer,” not “in-situ reshard.”

Treat the TP=1 producer as holding the global KV.

During export, slice KV by head range and send the correct slice to each TP rank of Decode2.

On Decode2, each TP worker’s connector loads its local slice directly into its paged KV buffer.

How to implement this in vLLM terms:

Create a new connector: TpReshardNixlConnector

Under vllm/distributed/kv_transfer/kv_connector/v1/ (same folder family as existing connectors).

Producer side:

in save_kv_layer(...), slice on the KV-head dimension into N shards

push shard i into a per-destination pipe/buffer

Consumer side:

in start_load_kv(...), receive shard i only and write into local KV memory

Metadata

Include (num_kv_heads, head_offset, head_count, block_table mapping) per request per layer.

First support TP=1 → TP=2

Then generalize to TP=1 → TP=4.

Only after TP=1→TP=4 works, add TP=2 lane

Keep complexity bounded.

Acceptance tests

Correctness on deterministic decoding (greedy) first.

Then stochastic sampling.

Stress test with mixed request lengths.

Deliverable: decode migration across heterogeneous TP works across two GH200 nodes.

Phase D — Turn the harness into a real “serving” system

Goal: support real online requests, ideally OpenAI-compatible.

Two realistic options:

Option 1 (faster): keep vLLM servers, write your own lightweight proxy

vLLM’s own disagg-prefill example uses a proxy workflow to forward requests between instances.

Extend it from “prefill → decode” to “prefill → decode1 → decode2.”

For streaming: proxy keeps the client connection; it streams tokens from whichever decode instance currently owns the request.

Option 2 (more production-shaped): integrate with vLLM Router

vLLM Router is designed to be prefill/decode aware and stateful-load-balancer friendly.

You’d still need custom policy + the new “decode migration” control plane, but Router can reduce glue code.

Deliverable: end-to-end online serving with migration.

Phase E — Port to single DGX H100 and evaluate

Goal: same software, different topology, NVSwitch-backed transfers.

GPU partition plan (example)

Prefill: GPUs 0–1 (TP=2) or GPUs 0–3 (TP=4), depending on TTFT goals

Decode TP=4: GPUs 4–7

Decode TP=1: (if prefill is small) allocate one GPU; otherwise adjust layout

You can also time-multiplex if needed (but static partition is simpler initially).

Connector backend switch

For intra-node KV transfer:

try P2pNcclConnector first (designed for disagg serving and already in vLLM’s connector list).

or keep NixlConnector but configure backends for local fast-path if available.

Evaluation

Baselines:

single decode config (only TP=1 or only TP=4)

your mixed TP pool without migration

your mixed TP pool with migration

Metrics:

SLA-goodput (max QPS under P99 ITL / TBT constraints)

migration overhead (ms per migration)

GPU utilization, KV memory headroom

Deliverable: DGX evaluation showing your policy improves SLA-goodput under mixed context distributions.

3) Scheduling and policy details (what you should implement early)
Routing

At prefill→decode handoff: choose TP lane by current context length (prompt length).

During decoding: every 128 tokens (your chunk size), re-evaluate.

Migration trigger (robust version)

Instead of only ctx > threshold, use:

predicted remaining decode cost and KV pressure

queueing delay on each lane

a “cooldown” to avoid thrashing (don’t migrate too often)

Failure handling

If Decode2 rejects due to memory pressure, fall back to:

“continue on current lane but lower max_new_tokens”

or “temporary offload” connector (vLLM even has an offloading connector type)

4) Practical dev checklist (so this stays feasible)

Start with TP=1→TP=1 decode migration (Phase B). Don’t touch TP mismatch first.

Use NixlConnector(UCX) on GH200 for IB, because it’s explicitly designed for network KV transfer.

Only once you have stable migration:

implement TpReshardNixlConnector for TP=1→TP=2/4 (Phase C)

Keep the first prototype non-streaming, then add streaming once correctness is solid.

Maintain a golden correctness test (fixed prompt, greedy decode) that runs in CI on a small model.

This terminal locates in GH200 node 1, with IP 10.164.60.10, the second GH200 node has IP 10.164.60.11, I can login, should I open a new claude on GH200 node 2? Two GH200 nodes share the home directory.
--- Original Design Draft End ---
