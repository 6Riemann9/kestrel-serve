"""Calibrated GPU hardware roofline profiles (Colab T4/L4, A100, H100, RTX 5070 Ti)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from kestrel.config import HardwareProfile

HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "colab-t4-qwen7b": HardwareProfile(
        name="colab-t4-qwen7b",
        model_name="Qwen2.5-7B-Instruct-FP16",
        hbm_kv_gb=2.5,
        host_pinned_kv_gb=10.0,
        pcie_bw_gbps=11.5,  # Colab T4 PCIe Gen3 x16 effective pinned DMA
        prefill_tok_per_s=4200.0,
        decode_base_ms=26.0,
        decode_per_seq_ms=0.45,
        decode_per_ktok_kv_ms=0.65,
        prefill_base_ms=5.0,
        attn_quad_ms_per_ktok2=2.8,
        dma_launch_overhead_ms=0.40,
        kv_bytes_per_token=57344,  # 56 KiB/tok (28L * 2 * 4 KVH * 128D * 2B)
    ),
    "colab-t4-qwen1.5b": HardwareProfile(
        name="colab-t4-qwen1.5b",
        model_name="Qwen2.5-1.5B-Instruct-FP16",
        hbm_kv_gb=6.0,
        host_pinned_kv_gb=10.0,
        pcie_bw_gbps=11.5,
        prefill_tok_per_s=11500.0,
        decode_base_ms=11.0,
        decode_per_seq_ms=0.20,
        decode_per_ktok_kv_ms=0.28,
        prefill_base_ms=3.0,
        attn_quad_ms_per_ktok2=1.1,
        dma_launch_overhead_ms=0.35,
        kv_bytes_per_token=28672,  # 28 KiB/tok (28L * 2 * 2 KVH * 128D * 2B)
    ),
    "colab-l4-qwen7b": HardwareProfile(
        name="colab-l4-qwen7b",
        model_name="Qwen2.5-7B-Instruct-FP16",
        hbm_kv_gb=7.5,
        host_pinned_kv_gb=32.0,
        pcie_bw_gbps=22.0,  # PCIe Gen4 x16 effective pinned DMA
        prefill_tok_per_s=12500.0,
        decode_base_ms=14.0,
        decode_per_seq_ms=0.25,
        decode_per_ktok_kv_ms=0.32,
        prefill_base_ms=3.5,
        attn_quad_ms_per_ktok2=1.4,
        dma_launch_overhead_ms=0.30,
        kv_bytes_per_token=57344,
    ),
    "a100-80g-qwen32b": HardwareProfile(
        name="a100-80g-qwen32b",
        model_name="Qwen2.5-32B-Instruct-FP16",
        hbm_kv_gb=16.0,
        host_pinned_kv_gb=128.0,
        pcie_bw_gbps=25.0,
        prefill_tok_per_s=16000.0,
        decode_base_ms=19.0,
        decode_per_seq_ms=0.30,
        decode_per_ktok_kv_ms=0.40,
        prefill_base_ms=4.0,
        attn_quad_ms_per_ktok2=1.5,
        dma_launch_overhead_ms=0.25,
        kv_bytes_per_token=262144,  # 256 KiB/tok (64L * 2 * 8 KVH * 128D * 2B)
    ),
    "rtx5070ti-qwen4b": HardwareProfile(
        name="rtx5070ti-qwen4b",
        model_name="Qwen3-4B-Instruct-FP16",
        hbm_kv_gb=5.0,
        host_pinned_kv_gb=24.0,
        pcie_bw_gbps=24.0,
        prefill_tok_per_s=15000.0,
        decode_base_ms=10.5,
        decode_per_seq_ms=0.18,
        decode_per_ktok_kv_ms=0.25,
        prefill_base_ms=2.8,
        attn_quad_ms_per_ktok2=0.95,
        dma_launch_overhead_ms=0.25,
        kv_bytes_per_token=73728,  # 72 KiB/tok (36L * 2 * 4 KVH * 128D * 2B)
    ),
}


def get_hardware_profile(name: str) -> HardwareProfile:
    if name not in HARDWARE_PROFILES:
        valid = ", ".join(sorted(HARDWARE_PROFILES))
        raise KeyError(f"Unknown hardware profile {name!r}. Valid profiles: {valid}")
    return HARDWARE_PROFILES[name]


def save_hardware_profile(profile: HardwareProfile, path: str | Path) -> None:
    Path(path).write_text(json.dumps(asdict(profile), indent=2), encoding="utf-8")


def load_hardware_profile(path: str | Path) -> HardwareProfile:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return HardwareProfile(**data)
