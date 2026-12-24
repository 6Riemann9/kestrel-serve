"""Real PyTorch Dual-Stream Pinned-Memory Async KV Offload & Prefetch Engine.

Executes genuine non-blocking PCIe DMA transfers on CUDA GPUs (e.g., Google Colab T4/L4/A100)
using dedicated ``d2h_stream`` and ``h2d_stream`` CUDA streams, pre-allocated ``pin_memory()``
host page buffers, and ``torch.cuda.Event`` completion polling without stalling the host CPU.

In Kestrel's PagedAttention runtime (``kestrel.engine.paged_qwen``), ``hbm_pool`` IS the
single authoritative GPU KV block pool read and written directly by PagedAttention kernels
via ``layer_kv_cache(layer_idx)`` zero-copy views — zero duplicate ``DynamicCache`` buffers,
zero GPU-to-GPU repack copies, and automatic contiguous run coalescing on D2H/H2D DMA.
"""

from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch


def _prof_ctx(name: str):
    if hasattr(torch, "profiler") and hasattr(torch.profiler, "record_function"):
        return torch.profiler.record_function(name)
    return nullcontext()


def _coalesce_slot_runs(src_slots: list[int], dst_slots: list[int]) -> list[tuple[int, int, int]]:
    """Merge adjacent (src, dst) slot pairs into contiguous DMA runs ``(src_start, dst_start, length)``."""
    if not src_slots:
        return []
    runs: list[tuple[int, int, int]] = []
    s0, d0, length = src_slots[0], dst_slots[0], 1
    for s, d in zip(src_slots[1:], dst_slots[1:]):
        if s == s0 + length and d == d0 + length:
            length += 1
        else:
            runs.append((s0, d0, length))
            s0, d0, length = s, d, 1
    runs.append((s0, d0, length))
    return runs


@dataclass
class PendingDMATransfer:
    """In-flight async tensor copy between one HBM slot and one pinned Host DRAM slot."""

    block_id: int
    direction: str  # "d2h" | "h2d"
    src_slot: int
    dst_slot: int
    submitted_wall_s: float
    cuda_event: Any | None = None  # torch.cuda.Event on GPU, None on CPU


@dataclass
class PendingBatchDMATransfer:
    """In-flight coalesced batch DMA copy for a sequence's physical KV block set."""

    transfer_id: int
    direction: str  # "d2h" | "h2d"
    src_slots: list[int]
    dst_slots: list[int]
    num_runs: int
    submitted_wall_s: float
    cuda_event: Any | None = None


class CUDAPagedKVOffloader:
    """Real tensor-backed two-tier KV block pool with dual CUDA DMA streams.

    Tensor layout (Block-First 6D for coalesced page copies AND zero-copy PagedAttention):
        ``[num_blocks, num_layers, 2 (K/V), num_kv_heads, block_size, head_dim]``

    - **DMA path**: Each block copy (or coalesced contiguous run of blocks) transfers across all
      layers in a single ``copy_(..., non_blocking=True)`` on ``d2h_stream`` or ``h2d_stream``.
    - **Compute path**: ``layer_kv_cache(layer_idx)`` returns zero-copy views
      ``(hbm_pool[:, layer_idx, 0], hbm_pool[:, layer_idx, 1])`` of shape
      ``[num_hbm_blocks, num_kv_heads, block_size, head_dim]`` with contiguous inner
      ``[num_kv_heads, block_size, head_dim]`` strides directly consumed by Triton PagedAttention.
    """

    def __init__(
        self,
        *,
        num_hbm_blocks: int,
        num_host_blocks: int,
        num_layers: int,
        num_kv_heads: int,
        block_size: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: str | torch.device | None = None,
    ) -> None:
        self.num_hbm_blocks = num_hbm_blocks
        self.num_host_blocks = num_host_blocks
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.block_size = block_size
        self.head_dim = head_dim
        self.dtype = dtype

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"

        block_shape = (num_layers, 2, num_kv_heads, block_size, head_dim)
        self.hbm_pool = torch.zeros(
            (num_hbm_blocks, *block_shape), dtype=dtype, device=self.device
        )
        # Pinned page-locked host memory is mandatory for true async PCIe DMA overlap on CUDA
        self.host_pool = torch.zeros(
            (num_host_blocks, *block_shape),
            dtype=dtype,
            device="cpu",
            pin_memory=self.is_cuda,
        )

        # Pre-built zero-copy layer views for PagedAttention kernels
        self._layer_k_views = [self.hbm_pool[:, layer_idx, 0] for layer_idx in range(num_layers)]
        self._layer_v_views = [self.hbm_pool[:, layer_idx, 1] for layer_idx in range(num_layers)]

        self.d2h_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self.h2d_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None

        self._in_flight: dict[int, PendingDMATransfer] = {}
        self._in_flight_batches: dict[int, PendingBatchDMATransfer] = {}
        self.bytes_per_block = int(self.hbm_pool[0].numel() * self.hbm_pool.element_size())
        self.total_bytes_d2h = 0
        self.total_bytes_h2d = 0

    def layer_kv_cache(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return zero-copy ``(k_cache, v_cache)`` views for ``layer_idx`` inside ``hbm_pool``."""
        return self._layer_k_views[layer_idx], self._layer_v_views[layer_idx]

    @property
    def hbm_pool_bytes(self) -> int:
        return int(self.hbm_pool.numel() * self.hbm_pool.element_size())

    @property
    def host_pool_bytes(self) -> int:
        return int(self.host_pool.numel() * self.host_pool.element_size())

    def write_hbm_block(self, hbm_slot: int, kv_tensor: torch.Tensor) -> None:
        """Write a full KV block tensor ``[L, 2, H_kv, P, D]`` into HBM pool slot."""
        self.hbm_pool[hbm_slot].copy_(kv_tensor.to(device=self.device, dtype=self.dtype))

    def read_hbm_block(self, hbm_slot: int) -> torch.Tensor:
        """Return a view of the KV tensor stored at ``hbm_slot``."""
        return self.hbm_pool[hbm_slot]

    # ------------------------------------------------------------------
    # Single-Block Async DMA API
    # ------------------------------------------------------------------
    def offload_block_async(
        self,
        block_id: int,
        hbm_slot: int,
        host_slot: int,
        compute_stream: Any | None = None,
    ) -> PendingDMATransfer:
        """Submit non-blocking D2H DMA copy from HBM to pinned Host DRAM."""
        with _prof_ctx("kestrel_d2h_offload_block"):
            if self.is_cuda and self.d2h_stream is not None:
                if compute_stream is not None:
                    ready_ev = torch.cuda.Event()
                    ready_ev.record(compute_stream)
                    self.d2h_stream.wait_event(ready_ev)
                with torch.cuda.stream(self.d2h_stream):
                    self.host_pool[host_slot].copy_(self.hbm_pool[hbm_slot], non_blocking=True)
                    done_ev = torch.cuda.Event()
                    done_ev.record(self.d2h_stream)
            else:
                self.host_pool[host_slot].copy_(self.hbm_pool[hbm_slot])
                done_ev = None

        transfer = PendingDMATransfer(
            block_id=block_id,
            direction="d2h",
            src_slot=hbm_slot,
            dst_slot=host_slot,
            submitted_wall_s=time.perf_counter(),
            cuda_event=done_ev,
        )
        self._in_flight[block_id] = transfer
        self.total_bytes_d2h += self.bytes_per_block
        return transfer

    def prefetch_block_async(
        self,
        block_id: int,
        host_slot: int,
        hbm_slot: int,
    ) -> PendingDMATransfer:
        """Submit non-blocking H2D DMA copy from pinned Host DRAM back into HBM."""
        with _prof_ctx("kestrel_h2d_prefetch_block"):
            if self.is_cuda and self.h2d_stream is not None:
                with torch.cuda.stream(self.h2d_stream):
                    self.hbm_pool[hbm_slot].copy_(self.host_pool[host_slot], non_blocking=True)
                    done_ev = torch.cuda.Event()
                    done_ev.record(self.h2d_stream)
            else:
                self.hbm_pool[hbm_slot].copy_(self.host_pool[host_slot])
                done_ev = None

        transfer = PendingDMATransfer(
            block_id=block_id,
            direction="h2d",
            src_slot=host_slot,
            dst_slot=hbm_slot,
            submitted_wall_s=time.perf_counter(),
            cuda_event=done_ev,
        )
        self._in_flight[block_id] = transfer
        self.total_bytes_h2d += self.bytes_per_block
        return transfer

    # ------------------------------------------------------------------
    # Coalesced Batch Async DMA API (1 event per sequence pause/resume!)
    # ------------------------------------------------------------------
    def offload_blocks_async(
        self,
        transfer_id: int,
        hbm_slots: list[int],
        host_slots: list[int],
        compute_stream: Any | None = None,
        ready_event: Any | None = None,
    ) -> PendingBatchDMATransfer:
        """Submit coalesced non-blocking D2H DMA transfers for a sequence's physical KV blocks.

        When ``ready_event`` (recorded when this specific sequence finished computing) is supplied,
        ``d2h_stream`` waits ONLY on that sequence's producer kernels — never serializing behind
        unrelated concurrent sequences currently executing on the compute stream.
        """
        if len(hbm_slots) != len(host_slots):
            raise ValueError("hbm_slots and host_slots must have equal length")
        runs = _coalesce_slot_runs(hbm_slots, host_slots)
        with _prof_ctx("kestrel_d2h_offload_batch"):
            if self.is_cuda and self.d2h_stream is not None:
                if ready_event is not None:
                    self.d2h_stream.wait_event(ready_event)
                elif compute_stream is not None:
                    ready_ev = torch.cuda.Event()
                    ready_ev.record(compute_stream)
                    self.d2h_stream.wait_event(ready_ev)
                with torch.cuda.stream(self.d2h_stream):
                    for g0, h0, length in runs:
                        self.host_pool[h0 : h0 + length].copy_(
                            self.hbm_pool[g0 : g0 + length], non_blocking=True
                        )
                    done_ev = torch.cuda.Event()
                    done_ev.record(self.d2h_stream)
            else:
                for g0, h0, length in runs:
                    self.host_pool[h0 : h0 + length].copy_(self.hbm_pool[g0 : g0 + length])
                done_ev = None

        tr = PendingBatchDMATransfer(
            transfer_id=transfer_id,
            direction="d2h",
            src_slots=list(hbm_slots),
            dst_slots=list(host_slots),
            num_runs=len(runs),
            submitted_wall_s=time.perf_counter(),
            cuda_event=done_ev,
        )
        self._in_flight_batches[transfer_id] = tr
        self.total_bytes_d2h += len(hbm_slots) * self.bytes_per_block
        return tr

    def prefetch_blocks_async(
        self,
        transfer_id: int,
        host_slots: list[int],
        hbm_slots: list[int],
    ) -> PendingBatchDMATransfer:
        """Submit coalesced non-blocking H2D DMA transfers from pinned Host DRAM to HBM slots."""
        if len(host_slots) != len(hbm_slots):
            raise ValueError("host_slots and hbm_slots must have equal length")
        runs = _coalesce_slot_runs(host_slots, hbm_slots)
        with _prof_ctx("kestrel_h2d_prefetch_batch"):
            if self.is_cuda and self.h2d_stream is not None:
                with torch.cuda.stream(self.h2d_stream):
                    for h0, g0, length in runs:
                        self.hbm_pool[g0 : g0 + length].copy_(
                            self.host_pool[h0 : h0 + length], non_blocking=True
                        )
                    done_ev = torch.cuda.Event()
                    done_ev.record(self.h2d_stream)
            else:
                for h0, g0, length in runs:
                    self.hbm_pool[g0 : g0 + length].copy_(self.host_pool[h0 : h0 + length])
                done_ev = None

        tr = PendingBatchDMATransfer(
            transfer_id=transfer_id,
            direction="h2d",
            src_slots=list(host_slots),
            dst_slots=list(hbm_slots),
            num_runs=len(runs),
            submitted_wall_s=time.perf_counter(),
            cuda_event=done_ev,
        )
        self._in_flight_batches[transfer_id] = tr
        self.total_bytes_h2d += len(hbm_slots) * self.bytes_per_block
        return tr

    def poll_completed(self) -> list[PendingDMATransfer]:
        """Zero-stall non-blocking poll using ``torch.cuda.Event.query()``."""
        done: list[PendingDMATransfer] = []
        for bid, tr in list(self._in_flight.items()):
            if tr.cuda_event is None or tr.cuda_event.query():
                done.append(tr)
                del self._in_flight[bid]
        return done

    def poll_completed_batches(self) -> list[PendingBatchDMATransfer]:
        """Zero-stall non-blocking poll for coalesced batch DMA transfers."""
        done: list[PendingBatchDMATransfer] = []
        for tid, tr in list(self._in_flight_batches.items()):
            if tr.cuda_event is None or tr.cuda_event.query():
                done.append(tr)
                del self._in_flight_batches[tid]
        return done

    def wait_on_compute_stream(
        self,
        block_id: int,
        compute_stream: Any | None = None,
    ) -> None:
        """Insert GPU-side stream dependency so attention waits for H2D without CPU stall."""
        tr = self._in_flight.get(block_id)
        if tr is None or tr.cuda_event is None:
            return
        if self.is_cuda:
            target = compute_stream or torch.cuda.current_stream(self.device)
            target.wait_event(tr.cuda_event)

    def wait_batch_on_compute_stream(
        self,
        transfer_id: int,
        compute_stream: Any | None = None,
    ) -> None:
        """Insert GPU-side stream dependency for a coalesced batch DMA transfer."""
        tr = self._in_flight_batches.get(transfer_id)
        if tr is None or tr.cuda_event is None:
            return
        if self.is_cuda:
            target = compute_stream or torch.cuda.current_stream(self.device)
            target.wait_event(tr.cuda_event)

    def synchronize_block(self, block_id: int) -> None:
        """Explicitly wait on host for a specific transfer (used in benchmarks/tests)."""
        tr = self._in_flight.pop(block_id, None)
        if tr is not None and tr.cuda_event is not None:
            tr.cuda_event.synchronize()

    def synchronize_batch(self, transfer_id: int) -> None:
        """Explicitly wait on host for a coalesced batch DMA transfer."""
        tr = self._in_flight_batches.pop(transfer_id, None)
        if tr is not None and tr.cuda_event is not None:
            tr.cuda_event.synchronize()

    def benchmark_pcie_bandwidth_gbps(self, num_blocks: int = 16, iters: int = 10) -> dict[str, float]:
        """Measure actual effective D2H and H2D bandwidth (GB/s) on the current device."""
        n = min(num_blocks, self.num_hbm_blocks, self.num_host_blocks)
        if n <= 0:
            return {"d2h_gbps": 0.0, "h2d_gbps": 0.0, "bytes_per_block": float(self.bytes_per_block)}

        # Warmup
        self.host_pool[:n].copy_(self.hbm_pool[:n], non_blocking=self.is_cuda)
        self.hbm_pool[:n].copy_(self.host_pool[:n], non_blocking=self.is_cuda)
        if self.is_cuda:
            torch.cuda.synchronize(self.device)

        total_gb = (n * self.bytes_per_block * iters) / (1024**3)

        t0 = time.perf_counter()
        for _ in range(iters):
            self.host_pool[:n].copy_(self.hbm_pool[:n], non_blocking=self.is_cuda)
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        d2h_s = max(time.perf_counter() - t0, 1e-6)

        t1 = time.perf_counter()
        for _ in range(iters):
            self.hbm_pool[:n].copy_(self.host_pool[:n], non_blocking=self.is_cuda)
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        h2d_s = max(time.perf_counter() - t1, 1e-6)

        return {
            "d2h_gbps": round(total_gb / d2h_s, 3),
            "h2d_gbps": round(total_gb / h2d_s, 3),
            "per_block_d2h_ms": round((d2h_s / (iters * n)) * 1000.0, 4),
            "per_block_h2d_ms": round((h2d_s / (iters * n)) * 1000.0, 4),
            "bytes_per_block": float(self.bytes_per_block),
        }
