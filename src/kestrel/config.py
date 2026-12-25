"""Typed configuration models for Kestrel serving engine, KV pools, lease policy, and router."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class LeasePolicyMode(str, Enum):
    """KV residency policy during agent tool-call pauses."""

    EVICT = "evict"  # Naive: evict on pause / aggressive LRU, recompute on resume
    PIN_ALL = "pin_all"  # Pin KV in HBM across tool pauses (starves concurrency)
    LRU_OFFLOAD = "lru_offload"  # Reactive offload on HBM pressure, reactive reload on resume
    KESTREL_NO_PREFETCH = "kestrel_no_prefetch"  # Cost-model PIN/OFFLOAD/EVICT without prefetch
    KESTREL = "kestrel"  # Full Tool-RTT-Aware cost model + predictive H2D prefetch


class SchedulerPolicy(str, Enum):
    """Batch & step scheduling policy."""

    FCFS = "fcfs"
    PREFIX_LOCALITY = "prefix_locality"
    CRITICAL_PATH_DAG = "critical_path_dag"


class RoutingStrategy(str, Enum):
    """Multi-worker cluster request routing strategy."""

    ROUND_ROBIN = "round_robin"
    LEAST_LOADED = "least_loaded"
    CONSISTENT_HASH = "consistent_hash"
    KESTREL_PREFIX_AFFINITY = "kestrel_prefix_affinity"


@dataclass(frozen=True)
class HardwareProfile:
    """Calibrated GPU + host interconnect performance profile.

    All latency formulas are explicitly parameterized so users can either run
    calibrated presets (Colab T4, L4, A100, H100) or plug in measurements from
    ``colab/kestrel_gpu_benchmark.ipynb``.

    Prefill latency model (ms) for ``delta_tokens`` new tokens attending over
    ``total_context_tokens`` context:
        T_prefill = base_overhead_ms
                    + (delta_tokens / prefill_tok_per_s) * 1000
                    + attn_quad_ms_per_ktok2 * (delta_tokens / 1000) * (total_context_tokens / 1000)
    """

    name: str
    model_name: str = "Qwen2.5-7B-Instruct-FP16"
    hbm_kv_gb: float = 8.0
    host_pinned_kv_gb: float = 32.0
    pcie_bw_gbps: float = 12.0  # Effective pinned H2D/D2H bandwidth (GB/s)
    prefill_tok_per_s: float = 6000.0
    decode_base_ms: float = 14.0  # Base per-step decode latency (ms)
    decode_per_seq_ms: float = 0.25  # Incremental per-active-sequence cost (ms)
    decode_per_ktok_kv_ms: float = 0.35  # KV bandwidth term per 1K attended tokens (ms)
    prefill_base_ms: float = 4.0
    attn_quad_ms_per_ktok2: float = 1.6  # O(L^2) attention prefill scaling term
    dma_launch_overhead_ms: float = 0.35
    kv_bytes_per_token: int = 57344  # 28 layers * 2 (K,V) * 4 KV heads * 128 dim * 2 bytes (FP16) = 56 KiB/tok (Qwen2.5-7B GQA)

    def prefill_ms(self, delta_tokens: int, total_context_tokens: int | None = None) -> float:
        """Estimate prefill compute latency in milliseconds."""
        if delta_tokens <= 0:
            return 0.0
        ctx = max(delta_tokens, total_context_tokens or delta_tokens)
        linear_ms = (delta_tokens / max(self.prefill_tok_per_s, 1.0)) * 1000.0
        quad_ms = self.attn_quad_ms_per_ktok2 * (delta_tokens / 1000.0) * (ctx / 1000.0)
        return self.prefill_base_ms + linear_ms + quad_ms

    def dma_ms(self, num_tokens: int) -> float:
        """Estimate PCIe HBM <-> Pinned Host DRAM transfer latency in milliseconds."""
        if num_tokens <= 0:
            return 0.0
        total_bytes = num_tokens * self.kv_bytes_per_token
        gb = total_bytes / (1024**3)
        return self.dma_launch_overhead_ms + (gb / max(self.pcie_bw_gbps, 0.1)) * 1000.0

    def decode_step_ms(self, batch_size: int, total_attended_tokens: int) -> float:
        """Estimate one continuous-batching decode step latency in milliseconds."""
        if batch_size <= 0:
            return 0.0
        return (
            self.decode_base_ms
            + self.decode_per_seq_ms * batch_size
            + self.decode_per_ktok_kv_ms * (total_attended_tokens / 1000.0)
        )


@dataclass
class KVPoolConfig:
    """Paged Radix KV Pool capacity and geometry."""

    block_size: int = 16  # Tokens per physical KV block
    hbm_blocks: int = 256  # Tier-1 GPU HBM block slots
    host_blocks: int = 1024  # Tier-2 Pinned Host DRAM block slots
    kv_bytes_per_token: int = 57344  # Qwen2.5-7B GQA FP16 default

    @property
    def bytes_per_block(self) -> int:
        return self.block_size * self.kv_bytes_per_token


@dataclass
class LeasePolicyConfig:
    """Parameters governing Tool-RTT-Aware KV Lease decisions."""

    mode: LeasePolicyMode = LeasePolicyMode.KESTREL
    hbm_high_watermark: float = 0.72
    hbm_low_watermark: float = 0.45
    # Marginal HBM opportunity cost scaling (ms per HBM-pool-share-second, Little's Law calibrated)
    hbm_opp_cost_base_ms_per_gb_s: float = 110.0
    hbm_opp_cost_pressure_gain: float = 420.0
    host_opp_cost_ms_per_gb_s: float = 4.0
    latency_weight: float = 1.0
    pcie_energy_weight: float = 0.50
    compute_weight: float = 0.65
    # Predictive prefetch triggers when elapsed >= quantile(prefetch_quantile) - T_dma
    enable_predictive_prefetch: bool = True
    prefetch_quantile: float = 0.50
    prefetch_hbm_headroom_limit: float = 0.85
    enable_shared_prefix_pinning: bool = True
    min_offload_blocks: int = 2
    max_lease_ttl_ms: float = 60_000.0


@dataclass
class SchedulerConfig:
    """Continuous-batching and critical-path DAG scheduler settings."""

    policy: SchedulerPolicy = SchedulerPolicy.CRITICAL_PATH_DAG
    max_batch_tokens: int = 1024  # Chunked prefill + decode token budget per iteration
    max_batch_seqs: int = 32
    w_critical_path: float = 2.5
    w_barrier_straggler: float = 3.5
    w_kv_locality: float = 1.8
    w_starvation_age_per_s: float = 0.4


@dataclass
class RouterConfig:
    """Multi-worker Prefix-Affinity Router settings."""

    strategy: RoutingStrategy = RoutingStrategy.KESTREL_PREFIX_AFFINITY
    overload_hbm_threshold: float = 0.82
    overload_penalty_ms: float = 600.0
    prefix_match_sample_stride: int = 1  # Check every block boundary


@dataclass
class EngineConfig:
    """Top-level configuration for a Kestrel inference worker or cluster."""

    hardware: HardwareProfile = field(default_factory=lambda: HardwareProfile(name="colab-t4-qwen7b"))
    kv_pool: KVPoolConfig = field(default_factory=KVPoolConfig)
    lease: LeasePolicyConfig = field(default_factory=LeasePolicyConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    enable_jump_forward: bool = True
    enable_branch_pruning: bool = True
    prune_score_margin: float = 0.25
    prune_min_steps: int = 1
    # Step Verifier / PRM forward-pass overhead charged during Best-of-N pruning
    verifier_context_tokens: int = 128
    verifier_forward_ms: float | None = None
    seed: int = 42
