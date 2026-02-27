"""
Migration-aware proxy for decode-stage migration.

Extends vLLM's disaggregated prefill proxy to support:
  1. Standard Prefill -> Decode flow
  2. Decode1 -> Decode2 migration (same TP)
  3. TP-mismatch migration (TP=1 -> TP=2/4) [future]

The proxy:
  - Routes prefill requests to the prefill instance
  - Streams decode tokens from whichever decode instance currently owns the request
  - On migration, transparently switches the token stream to the new decode instance

Usage:
  python chunked_decoding/migration_proxy.py \
    --port 8192 \
    --prefiller-hosts 10.164.60.10 \
    --prefiller-ports 8100 \
    --decoder-hosts 10.164.60.10 10.164.60.11 \
    --decoder-ports 8200 8300
"""

import argparse
import asyncio
import itertools
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from chunked_decoding.migration_state import (
    MigratableRequestState,
    MigrationConfig,
    MigrationDecision,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Internal KV metadata keys that must not leak to clients (AC-4).
_KV_METADATA_KEYS = {
    "kv_transfer_params", "remote_block_ids", "remote_engine_id",
    "remote_host", "remote_port", "do_remote_decode", "do_remote_prefill",
}


def _make_headers(request_id: str) -> dict:
    """Build headers for backend requests, skipping auth if key is empty."""
    headers: dict[str, str] = {"X-Request-Id": request_id}
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _strip_kv_metadata(obj: dict) -> dict:
    """Remove internal KV transfer metadata from a response dict."""
    return {k: v for k, v in obj.items() if k not in _KV_METADATA_KEYS}


def _strip_kv_metadata_sse(line: str) -> str:
    """Strip KV metadata from an SSE data line if present."""
    if not line.startswith("data: "):
        return line
    data_str = line[6:]
    if data_str.strip() == "[DONE]":
        return line
    try:
        data = json.loads(data_str)
        cleaned = _strip_kv_metadata(data)
        if len(cleaned) != len(data):
            return "data: " + json.dumps(cleaned)
    except (json.JSONDecodeError, TypeError):
        pass
    return line


@dataclass
class ActiveRequest:
    """Tracks an active request being served through the proxy."""

    request_id: str
    prompt: str
    model: str
    original_params: dict
    current_decoder_idx: int
    tokens_generated: int = 0
    last_migration_token: int = 0
    migration_count: int = 0
    start_time: float = field(default_factory=time.time)


class MigrationPolicy:
    """Decides when to migrate a request between decode instances.

    Initial implementation: simple context-length threshold.
    Future: predicted decode cost, queue delay, memory pressure.
    """

    def __init__(self, config: MigrationConfig, num_decoders: int):
        self.config = config
        self.num_decoders = num_decoders

    def evaluate(
        self,
        request: ActiveRequest,
        total_context_length: int,
    ) -> MigrationDecision:
        """Evaluate whether a request should be migrated.

        Currently implements a simple token-count threshold.
        """
        # Check if we're at a migration checkpoint
        if request.tokens_generated % self.config.check_interval_tokens != 0:
            return MigrationDecision(should_migrate=False)

        # Check cooldown
        tokens_since_last = request.tokens_generated - request.last_migration_token
        if tokens_since_last < self.config.cooldown_tokens:
            return MigrationDecision(
                should_migrate=False, reason="cooldown period"
            )

        # Simple threshold: migrate to next decoder if context exceeds threshold
        # For same-TP testing, this just moves to the next decoder
        threshold = self.config.context_length_thresholds.get("tp1_to_tp2", 2048)
        if total_context_length > threshold and self.num_decoders > 1:
            next_decoder = (request.current_decoder_idx + 1) % self.num_decoders
            if next_decoder != request.current_decoder_idx:
                return MigrationDecision(
                    should_migrate=True,
                    target_instance_id=str(next_decoder),
                    reason=(
                        f"context length {total_context_length} "
                        f"exceeds threshold {threshold}"
                    ),
                )

        return MigrationDecision(should_migrate=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize client pools for prefill and decode instances."""
    app.state.prefill_clients = []
    app.state.decode_clients = []
    app.state.active_requests: dict[str, ActiveRequest] = {}
    app.state.migration_config = MigrationConfig()

    for i, (host, port) in enumerate(global_args.prefiller_instances):
        base_url = f"http://{host}:{port}/v1"
        app.state.prefill_clients.append({
            "client": httpx.AsyncClient(
                timeout=None,
                base_url=base_url,
                limits=httpx.Limits(
                    max_connections=None, max_keepalive_connections=None
                ),
            ),
            "host": host,
            "port": port,
            "id": i,
        })

    for i, (host, port) in enumerate(global_args.decoder_instances):
        base_url = f"http://{host}:{port}/v1"
        app.state.decode_clients.append({
            "client": httpx.AsyncClient(
                timeout=None,
                base_url=base_url,
                limits=httpx.Limits(
                    max_connections=None, max_keepalive_connections=None
                ),
            ),
            "host": host,
            "port": port,
            "id": i,
        })

    app.state.prefill_iterator = itertools.cycle(
        range(len(app.state.prefill_clients))
    )
    app.state.decode_iterator = itertools.cycle(
        range(len(app.state.decode_clients))
    )
    app.state.migration_policy = MigrationPolicy(
        app.state.migration_config, len(app.state.decode_clients)
    )

    print(
        f"Migration proxy initialized: "
        f"{len(app.state.prefill_clients)} prefill, "
        f"{len(app.state.decode_clients)} decode instances"
    )

    yield

    for c in app.state.prefill_clients:
        await c["client"].aclose()
    for c in app.state.decode_clients:
        await c["client"].aclose()


app = FastAPI(lifespan=lifespan)


def get_next_client(app_state, service_type: str):
    """Get next client in round-robin fashion."""
    if service_type == "prefill":
        idx = next(app_state.prefill_iterator)
        return app_state.prefill_clients[idx]
    elif service_type == "decode":
        idx = next(app_state.decode_iterator)
        return app_state.decode_clients[idx]
    raise ValueError(f"Unknown service type: {service_type}")


async def send_prefill_request(
    client_info: dict, endpoint: str, req_data: dict, request_id: str
):
    """Send request to prefill instance (max_tokens=1, non-streaming)."""
    data = req_data.copy()
    data["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    data["stream"] = False
    data["max_tokens"] = 1
    if "max_completion_tokens" in data:
        data["max_completion_tokens"] = 1
    if "stream_options" in data:
        del data["stream_options"]

    headers = _make_headers(request_id)

    response = await client_info["client"].post(
        endpoint, json=data, headers=headers
    )
    response.raise_for_status()
    await response.aread()
    return response


async def trigger_migration_export(
    client_info: dict, request_id: str
) -> dict | None:
    """Trigger KV export on a decode instance via /v1/migrate.

    Returns migration result with kv_transfer_params, or None on failure.
    """
    try:
        # The /v1/migrate endpoint is relative to the server root, not /v1
        base_url = f"http://{client_info['host']}:{client_info['port']}"
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"{base_url}/v1/migrate",
                json={"request_id": request_id},
            )
            response.raise_for_status()
            return response.json()
    except Exception as e:
        logger.error(
            "Migration export failed on decoder %s for request %s: %s",
            client_info["id"], request_id, e)
        return None


async def stream_decode_response(
    client_info: dict, endpoint: str, req_data: dict, request_id: str
):
    """Stream response from a decode instance."""
    headers = _make_headers(request_id)

    async with client_info["client"].stream(
        "POST", endpoint, json=req_data, headers=headers
    ) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            yield chunk


async def _handle_completions(api: str, request: Request):
    """Handle a completion request with automatic migration support.

    The proxy streams tokens from the current decode instance and monitors
    token count. When the migration policy triggers, it:
      1. Calls /v1/migrate on the current decoder to export KV
      2. Builds a resume request for the target decoder
      3. Transparently switches the stream to the target decoder
      4. On failure, continues streaming from the current decoder
    """
    try:
        req_data = await request.json()
        request_id = str(uuid.uuid4())
        is_streaming = req_data.get("stream", False)

        # Step 1: Send to prefill
        prefill_client = get_next_client(request.app.state, "prefill")
        logger.debug("Prefill request %s -> %s", request_id, prefill_client["id"])

        response = await send_prefill_request(
            prefill_client, api, req_data, request_id
        )
        response_json = response.json()
        await response.aclose()

        kv_transfer_params = response_json.get("kv_transfer_params", {})
        if kv_transfer_params:
            req_data["kv_transfer_params"] = kv_transfer_params

        # Step 2: Route to decode instance
        decode_client = get_next_client(request.app.state, "decode")
        logger.debug(
            "Decode request %s -> decoder %s", request_id, decode_client["id"]
        )

        # Non-streaming: simple POST, strip metadata, return JSON
        if not is_streaming:
            decode_resp = await decode_client["client"].post(
                api, json=req_data, headers=_make_headers(request_id),
            )
            decode_resp.raise_for_status()
            result = decode_resp.json()
            await decode_resp.aclose()
            return JSONResponse(content=_strip_kv_metadata(result))

        # Track active request for migration monitoring
        active_req = ActiveRequest(
            request_id=request_id,
            prompt=req_data.get("prompt", ""),
            model=req_data.get("model", ""),
            original_params=req_data,
            current_decoder_idx=decode_client["id"],
        )
        request.app.state.active_requests[request_id] = active_req

        # Step 3: Stream response with migration-aware token monitoring
        async def generate_stream():
            nonlocal decode_client
            app_state = request.app.state
            policy = app_state.migration_policy
            collected_text = []
            vllm_request_id = None

            try:
                async with decode_client["client"].stream(
                    "POST", api, json=req_data,
                    headers=_make_headers(request_id),
                ) as resp:
                    resp.raise_for_status()
                    async for chunk in resp.aiter_lines():
                        if not chunk:
                            continue

                        # Strip internal KV metadata before forwarding
                        clean_chunk = _strip_kv_metadata_sse(chunk)
                        yield (clean_chunk + "\n").encode()

                        # Parse SSE to count tokens and track request ID
                        if chunk.startswith("data: "):
                            data_str = chunk[6:]
                            if data_str.strip() == "[DONE]":
                                break
                            try:
                                data = json.loads(data_str)
                                if vllm_request_id is None:
                                    vllm_request_id = data.get("id")
                                tok = (data.get("choices", [{}])[0]
                                       .get("text", ""))
                                if tok:
                                    collected_text.append(tok)
                                    active_req.tokens_generated += 1

                                # Check migration policy
                                if (is_streaming
                                        and len(app_state.decode_clients) > 1
                                        and vllm_request_id is not None):
                                    prompt_len = len(
                                        active_req.prompt.split()
                                    )
                                    total_ctx = (
                                        prompt_len
                                        + active_req.tokens_generated
                                    )
                                    decision = policy.evaluate(
                                        active_req, total_ctx
                                    )
                                    if decision.should_migrate:
                                        logger.info(
                                            "Migration triggered for %s "
                                            "at token %d: %s",
                                            request_id,
                                            active_req.tokens_generated,
                                            decision.reason,
                                        )
                                        # Attempt migration
                                        migrated = await _attempt_migration(
                                            app_state,
                                            active_req,
                                            decode_client,
                                            vllm_request_id,
                                            collected_text,
                                            req_data,
                                            api,
                                        )
                                        if migrated is not None:
                                            # Stream remaining from new decoder
                                            async for c2 in migrated:
                                                yield c2
                                            return
                                        # Migration failed — continue on
                                        # current decoder (fallback)
                                        logger.warning(
                                            "Migration failed for %s, "
                                            "continuing on decoder %d",
                                            request_id,
                                            active_req.current_decoder_idx,
                                        )
                            except (json.JSONDecodeError, KeyError):
                                pass

            finally:
                app_state.active_requests.pop(request_id, None)

        return StreamingResponse(generate_stream(), media_type="text/event-stream")

    except Exception as e:
        import traceback

        logger.error("Error in migration proxy: %s", e)
        traceback.print_exc()
        raise


async def _attempt_migration(
    app_state,
    active_req: ActiveRequest,
    current_decoder: dict,
    vllm_request_id: str,
    collected_text: list[str],
    original_req_data: dict,
    api: str,
):
    """Attempt to migrate a request to a different decoder.

    Returns an async generator of SSE chunks from the new decoder,
    or None if migration fails (caller should continue on current decoder).
    """
    try:
        # Pick target decoder (next in round-robin, different from current)
        target_idx = (active_req.current_decoder_idx + 1) % len(
            app_state.decode_clients
        )
        if target_idx == active_req.current_decoder_idx:
            return None

        target_decoder = app_state.decode_clients[target_idx]

        # Call /v1/migrate on current decoder
        rid_engine = f"{vllm_request_id}-0"
        migration_result = await trigger_migration_export(
            current_decoder, rid_engine
        )
        if migration_result is None:
            return None

        # Build resume request for target decoder
        part1 = "".join(collected_text)
        extended_prompt = active_req.prompt + part1

        resume_kv_params = {
            k: v for k, v in migration_result.items()
            if k in (
                "do_remote_prefill", "do_remote_decode",
                "remote_block_ids", "remote_engine_id",
                "remote_request_id", "remote_host", "remote_port",
                "tp_size",
            )
        }

        remaining = original_req_data.get("max_tokens", 100) - len(collected_text)
        if remaining <= 0:
            return None

        resume_data = {
            "model": original_req_data.get("model", ""),
            "prompt": extended_prompt,
            "max_tokens": remaining,
            "temperature": original_req_data.get("temperature", 0.0),
            "seed": original_req_data.get("seed"),
            "stream": True,
            "kv_transfer_params": resume_kv_params
            if resume_kv_params.get("remote_block_ids")
            else {},
        }

        # Update tracking
        active_req.current_decoder_idx = target_idx
        active_req.migration_count += 1
        active_req.last_migration_token = active_req.tokens_generated

        logger.info(
            "Migration successful for %s: decoder %d -> %d",
            active_req.request_id,
            current_decoder["id"],
            target_idx,
        )

        # Return async generator that streams from new decoder
        async def resume_stream():
            async with target_decoder["client"].stream(
                "POST", api, json=resume_data,
                headers=_make_headers(active_req.request_id),
            ) as resp:
                resp.raise_for_status()
                async for chunk in resp.aiter_lines():
                    if not chunk:
                        continue
                    clean_chunk = _strip_kv_metadata_sse(chunk)
                    yield (clean_chunk + "\n").encode()
                    if chunk.startswith("data: "):
                        data_str = chunk[6:]
                        if data_str.strip() == "[DONE]":
                            break

        return resume_stream()

    except Exception as e:
        logger.error("Migration attempt failed: %s", e)
        return None


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle_completions("/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/chat/completions", request)


@app.get("/healthcheck")
async def healthcheck():
    return {
        "status": "ok",
        "type": "migration_proxy",
        "prefill_instances": len(app.state.prefill_clients),
        "decode_instances": len(app.state.decode_clients),
        "active_requests": len(app.state.active_requests),
        "migration_config": app.state.migration_config.to_dict(),
    }


@app.get("/migration/config")
async def get_migration_config():
    """Get current migration configuration."""
    return app.state.migration_config.to_dict()


@app.post("/migration/config")
async def update_migration_config(request: Request):
    """Update migration configuration at runtime."""
    data = await request.json()
    app.state.migration_config = MigrationConfig.from_dict(data)
    app.state.migration_policy = MigrationPolicy(
        app.state.migration_config, len(app.state.decode_clients)
    )
    return {"status": "updated", "config": app.state.migration_config.to_dict()}


@app.get("/migration/stats")
async def get_migration_stats():
    """Get migration statistics."""
    active = app.state.active_requests
    return {
        "active_requests": len(active),
        "requests": {
            rid: {
                "tokens_generated": req.tokens_generated,
                "current_decoder": req.current_decoder_idx,
                "migration_count": req.migration_count,
            }
            for rid, req in active.items()
        },
    }


@app.post("/migration/trigger")
async def trigger_migration(request: Request):
    """Manually trigger migration of a request to a different decoder.

    Request body:
        {"request_id": "...", "target_decoder_idx": 1}

    This calls /v1/migrate on the current decode instance, then sends
    a resume request to the target decode instance with the KV params.
    """
    data = await request.json()
    proxy_request_id = data.get("request_id")
    target_idx = data.get("target_decoder_idx")

    if proxy_request_id not in request.app.state.active_requests:
        return JSONResponse(
            status_code=404,
            content={"error": f"Request {proxy_request_id} not found"},
        )

    active_req = request.app.state.active_requests[proxy_request_id]
    current_decoder = request.app.state.decode_clients[active_req.current_decoder_idx]

    if target_idx is None:
        target_idx = (active_req.current_decoder_idx + 1) % len(
            request.app.state.decode_clients
        )

    target_decoder = request.app.state.decode_clients[target_idx]

    # Trigger KV export on current decoder
    migration_result = await trigger_migration_export(
        current_decoder, proxy_request_id
    )
    if migration_result is None:
        return JSONResponse(
            status_code=500,
            content={"error": "Migration export failed"},
        )

    # Extract kv_transfer_params for the target decoder
    kv_params = {
        k: v for k, v in migration_result.items()
        if k in (
            "do_remote_prefill", "do_remote_decode",
            "remote_block_ids", "remote_engine_id",
            "remote_request_id", "remote_host", "remote_port",
            "tp_size",
        )
    }

    # Update active request tracking
    active_req.current_decoder_idx = target_idx
    active_req.migration_count += 1
    active_req.last_migration_token = active_req.tokens_generated

    return JSONResponse(content={
        "status": "migrated",
        "from_decoder": current_decoder["id"],
        "to_decoder": target_decoder["id"],
        "kv_transfer_params": kv_params,
        "generated_token_ids": migration_result.get("generated_token_ids", []),
        "num_computed_tokens": migration_result.get("num_computed_tokens", 0),
    })


def parse_args():
    parser = argparse.ArgumentParser(description="Migration-aware proxy")
    parser.add_argument("--port", type=int, default=8192)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument(
        "--prefiller-hosts", type=str, nargs="+", default=["localhost"]
    )
    parser.add_argument(
        "--prefiller-ports", type=int, nargs="+", default=[8100]
    )
    parser.add_argument(
        "--decoder-hosts", type=str, nargs="+", default=["localhost"]
    )
    parser.add_argument(
        "--decoder-ports", type=int, nargs="+", default=[8200]
    )
    parser.add_argument(
        "--migration-check-interval",
        type=int,
        default=128,
        help="Check migration every N tokens (default: 128)",
    )

    args = parser.parse_args()

    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError("Prefiller hosts/ports count mismatch")
    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Decoder hosts/ports count mismatch")

    args.prefiller_instances = list(
        zip(args.prefiller_hosts, args.prefiller_ports)
    )
    args.decoder_instances = list(
        zip(args.decoder_hosts, args.decoder_ports)
    )
    return args


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
