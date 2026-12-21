"""Automatic hardware and environment configuration for Phase 1 (local) and Phase 2 (Colab)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareProfile:
    """Resolved execution profile based on available GPU/VRAM and runtime environment."""

    environment: str
    device: str
    gpu_name: str
    vram_gb: float
    quantization: str
    torch_dtype: str
    phase: str
    recommended_batch_size: int
    hook_headroom_gb: float


def _is_colab_environment() -> bool:
    """Detect whether execution is running inside Google Colab."""
    return bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"))


def select_profile_for_vram(
    vram_gb: float | None,
    gpu_name: str = "",
    in_colab: bool = False,
) -> HardwareProfile:
    """Select the recommended precision, quantization, and phase profile from VRAM capacity."""
    env = "colab" if in_colab else "local"

    if vram_gb is None or vram_gb <= 0:
        return HardwareProfile(
            environment=env,
            device="cpu",
            gpu_name=gpu_name or "CPU",
            vram_gb=0.0,
            quantization="none",
            torch_dtype="float32",
            phase="dry_run",
            recommended_batch_size=1,
            hook_headroom_gb=0.0,
        )

    if vram_gb >= 36.0:
        return HardwareProfile(
            environment=env,
            device="cuda",
            gpu_name=gpu_name or "NVIDIA A100 40GB+",
            vram_gb=round(vram_gb, 2),
            quantization="none",
            torch_dtype="bfloat16",
            phase="phase2_cloud_bf16" if in_colab else "phase2_local_bf16",
            recommended_batch_size=8,
            hook_headroom_gb=round(max(vram_gb - 18.0, 4.0), 2),
        )

    if vram_gb >= 20.0:
        return HardwareProfile(
            environment=env,
            device="cuda",
            gpu_name=gpu_name or ("NVIDIA L4 24GB" if in_colab else "Local 24GB GPU (RTX 4090)"),
            vram_gb=round(vram_gb, 2),
            quantization="none",
            torch_dtype="bfloat16",
            phase="phase2_cloud_bf16" if in_colab else "phase2_local_bf16",
            recommended_batch_size=4,
            hook_headroom_gb=round(max(vram_gb - 16.0, 3.0), 2),
        )

    if vram_gb >= 12.0:
        return HardwareProfile(
            environment=env,
            device="cuda",
            gpu_name=gpu_name or "Local 16GB GPU (RTX 5060 Ti)",
            vram_gb=round(vram_gb, 2),
            quantization="4bit-nf4",
            torch_dtype="bfloat16",
            phase="phase1_local_quantized",
            recommended_batch_size=1,
            hook_headroom_gb=3.0,
        )

    return HardwareProfile(
        environment=env,
        device="cuda",
        gpu_name=gpu_name or "Low-VRAM GPU",
        vram_gb=round(vram_gb, 2),
        quantization="4bit-nf4",
        torch_dtype="float16",
        phase="phase1_local_minimal",
        recommended_batch_size=1,
        hook_headroom_gb=1.5,
    )


def detect_device_config() -> HardwareProfile:
    """Auto-detect local workstation or Google Colab GPU resources."""
    in_colab = _is_colab_environment()

    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
            return select_profile_for_vram(
                vram_gb=vram_gb,
                gpu_name=props.name,
                in_colab=in_colab,
            )
    except ImportError:
        pass

    return select_profile_for_vram(vram_gb=None, gpu_name="CPU", in_colab=in_colab)
