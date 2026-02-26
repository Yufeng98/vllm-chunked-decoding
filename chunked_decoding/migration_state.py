"""
Migratable request state schema for decode-stage migration.

When a request is migrated from one decode instance to another,
this state must be transferred so the target instance can seamlessly
resume generation.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MigratableRequestState:
    """Complete state needed to resume a request on a new decode instance.

    This is the wire format exchanged between the migration controller
    and vLLM instances during a decode-stage handoff. The KV cache blocks
    are transferred separately via the KV connector (NixlConnector/etc.);
    this structure carries the metadata needed by the scheduler and sampler.
    """

    # --- Identity ---
    request_id: str
    """Original request ID (from client). Preserved across migration."""

    # --- Prompt state ---
    prompt_token_ids: list[int]
    """The original prompt token IDs."""

    # --- Generation state ---
    generated_token_ids: list[int]
    """All tokens generated so far (before migration point)."""

    num_prompt_tokens: int
    """Number of prompt tokens (len(prompt_token_ids))."""

    num_generated_tokens: int
    """Number of tokens generated so far (len(generated_token_ids))."""

    # --- Sampling parameters ---
    sampling_params: dict[str, Any]
    """Sampling configuration (temperature, top_p, top_k, seed, etc.).
    Serialized as a dict for portability across instances."""

    # --- KV cache references ---
    kv_transfer_params: dict[str, Any] = field(default_factory=dict)
    """Parameters for the KV connector to locate and load the KV cache
    from the source instance. This is the same format used by vLLM's
    disaggregated prefill (do_remote_prefill, remote_engine_id,
    remote_block_ids, remote_host, remote_port, etc.)."""

    # --- TP resharding metadata (for TP-mismatch migration) ---
    source_tp_size: int = 1
    """Tensor parallelism of the source instance."""

    target_tp_size: int = 1
    """Tensor parallelism of the target instance."""

    num_kv_heads: int = 0
    """Total number of KV heads in the model. Used by TpReshardNixlConnector
    to compute per-rank head slices."""

    # --- Migration metadata ---
    migration_checkpoint: int = 0
    """Token index at which migration was triggered."""

    source_engine_id: str = ""
    """Engine ID of the source decode instance."""

    target_engine_id: str = ""
    """Engine ID of the target decode instance."""

    def total_tokens(self) -> int:
        """Total token count (prompt + generated) at migration point."""
        return self.num_prompt_tokens + self.num_generated_tokens

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "request_id": self.request_id,
            "prompt_token_ids": self.prompt_token_ids,
            "generated_token_ids": self.generated_token_ids,
            "num_prompt_tokens": self.num_prompt_tokens,
            "num_generated_tokens": self.num_generated_tokens,
            "sampling_params": self.sampling_params,
            "kv_transfer_params": self.kv_transfer_params,
            "source_tp_size": self.source_tp_size,
            "target_tp_size": self.target_tp_size,
            "num_kv_heads": self.num_kv_heads,
            "migration_checkpoint": self.migration_checkpoint,
            "source_engine_id": self.source_engine_id,
            "target_engine_id": self.target_engine_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MigratableRequestState":
        """Deserialize from a JSON-compatible dict."""
        return cls(
            request_id=data["request_id"],
            prompt_token_ids=data["prompt_token_ids"],
            generated_token_ids=data["generated_token_ids"],
            num_prompt_tokens=data["num_prompt_tokens"],
            num_generated_tokens=data["num_generated_tokens"],
            sampling_params=data["sampling_params"],
            kv_transfer_params=data.get("kv_transfer_params", {}),
            source_tp_size=data.get("source_tp_size", 1),
            target_tp_size=data.get("target_tp_size", 1),
            num_kv_heads=data.get("num_kv_heads", 0),
            migration_checkpoint=data.get("migration_checkpoint", 0),
            source_engine_id=data.get("source_engine_id", ""),
            target_engine_id=data.get("target_engine_id", ""),
        )


@dataclass
class MigrationDecision:
    """Result of a migration policy evaluation."""

    should_migrate: bool
    """Whether the request should be migrated."""

    target_instance_id: str = ""
    """Which decode instance to migrate to."""

    reason: str = ""
    """Human-readable reason for the decision."""


@dataclass
class MigrationConfig:
    """Configuration for the migration controller."""

    check_interval_tokens: int = 128
    """Check migration eligibility every N generated tokens."""

    context_length_thresholds: dict[str, int] = field(
        default_factory=lambda: {
            "tp1_to_tp2": 2048,
            "tp1_to_tp4": 4096,
            "tp2_to_tp4": 8192,
        }
    )
    """Context length thresholds for triggering migration to higher TP."""

    cooldown_tokens: int = 256
    """Minimum tokens between consecutive migrations for the same request."""

    migration_timeout_seconds: float = 30.0
    """Maximum time allowed for a single migration operation."""

    enable_fallback: bool = True
    """If migration target rejects (memory pressure), continue on current lane."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_interval_tokens": self.check_interval_tokens,
            "context_length_thresholds": self.context_length_thresholds,
            "cooldown_tokens": self.cooldown_tokens,
            "migration_timeout_seconds": self.migration_timeout_seconds,
            "enable_fallback": self.enable_fallback,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MigrationConfig":
        return cls(
            check_interval_tokens=data.get("check_interval_tokens", 128),
            context_length_thresholds=data.get(
                "context_length_thresholds",
                {"tp1_to_tp2": 2048, "tp1_to_tp4": 4096, "tp2_to_tp4": 8192},
            ),
            cooldown_tokens=data.get("cooldown_tokens", 256),
            migration_timeout_seconds=data.get("migration_timeout_seconds", 30.0),
            enable_fallback=data.get("enable_fallback", True),
        )
