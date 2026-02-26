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