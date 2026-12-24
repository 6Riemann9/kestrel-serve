"""Real PyTorch Dual-Stream Pinned-Memory Async KV Offload & Prefetch Engine.

Executes genuine non-blocking PCIe DMA transfers on CUDA GPUs (e.g., Google Colab T4/L4/A100)
using dedicated ``d2h_stream`` and ``h2d_stream`` CUDA streams, pre-allocated ``pin_memory()``
host page buffers, and ``torch.cuda.Event`` completion polling without stalling the host CPU.

On CPU-only environments, transparently executes exact tensor copies through the same
block-indexed API so bit-exact K/V roundtrip invariants are verifiable everywhere.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class PendingDMATransfer:
    """In-flight async tensor copy between HBM slot and pinned Host DRAM slot."""

    block_id: int
    direction: str  # "d2h" | "h2d"
    src_slot: int
    dst_slot: int
    submitted_wall_s: float
    cuda_event: Any | None = None  # torch.cuda.Event on GPU, None on CPU


class CUDAPagedKVOffloader:
    """Real tensor-backed two-tier KV block pool with dual CUDA DMA streams.

    Tensor layout (Block-First 6D for coalesced page copies):
        ``[num_blocks, num_layers, 2 (K/V), num_kv_heads, block_size, head_dim]``

    Each single page copy transfers one contiguous ``block_id`` slice across all layers
    in a single ``copy_(..., non_blocking=True)`` call on the dedicated DMA stream,
    minimizing CUDA kernel/DMA launch overhead compared to per-layer copies.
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

        self.d2h_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self.h2d_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None

        self._in_flight: dict[int, PendingDMATransfer] = {}
        self.bytes_per_block = int(self.hbm_pool[0].numel() * self.hbm_pool.element_size())
        self.total_bytes_d2h = 0
        self.total_bytes_h2d = 0

    def write_hbm_block(self, hbm_slot: int, kv_tensor: torch.Tensor) -> None:
        """Write a full KV block tensor ``[L, 2, H_kv, P, D]`` into HBM pool slot."""
        self.hbm_pool[hbm_slot].copy_(kv_tensor.to(device=self.device, dtype=self.dtype))

    def read_hbm_block(self, hbm_slot: int) -> torch.Tensor:
        """Return a view of the KV tensor stored at ``hbm_slot``."""
        return self.hbm_pool[hbm_slot]

    def offload_block_async(
        self,
        block_id: int,
        hbm_slot: int,
        host_slot: int,
        compute_stream: Any | None = None,
    ) -> PendingDMATransfer:
        """Submit non-blocking D2H DMA copy from HBM to pinned Host DRAM."""
        if self.is_cuda and self.d2h_stream is not None:
            if compute_stream is not None:
                # Ensure D2H waits for producer attention/prefill kernel without CPU sync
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

    def poll_completed(self) -> list[PendingDMATransfer]:
        """Zero-stall non-blocking poll using ``torch.cuda.Event.query()``."""
        done: list[PendingDMATransfer] = []
        for bid, tr in list(self._in_flight.items()):
            if tr.cuda_event is None or tr.cuda_event.query():
                done.append(tr)
                del self._in_flight[bid]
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

    def synchronize_block(self, block_id: int) -> None:
        """Explicitly wait on host for a specific transfer (used in benchmarks/tests)."""
        tr = self._in_flight.pop(block_id, None)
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
