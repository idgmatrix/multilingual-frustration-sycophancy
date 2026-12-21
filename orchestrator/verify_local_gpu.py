"""Verification utility for local GPUs (RTX 4090 24GB BF16 / RTX 5060 Ti 4-bit), CUDA, and bitsandbytes."""

from __future__ import annotations

import argparse
import json

from orchestrator.device_config import detect_device_config
from orchestrator.llm_backend import BackendConfig, LocalHFBackend


def check_cuda_and_bnb() -> dict[str, object]:
    """Verify PyTorch CUDA support, BF16 readiness, real free VRAM, and optional bitsandbytes."""
    import torch

    try:
        import bitsandbytes as bnb
    except ImportError:
        bnb = None

    cuda_available = torch.cuda.is_available()
    bf16_supported = bool(cuda_available and torch.cuda.is_bf16_supported())
    info: dict[str, object] = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": cuda_available,
        "bf16_supported": bf16_supported,
        "bf16_matmul_ok": False,
        "bitsandbytes_version": getattr(bnb, "__version__", None),
        "device_name": torch.cuda.get_device_name(0) if cuda_available else "CPU",
        "compute_capability": list(torch.cuda.get_device_capability(0)) if cuda_available else None,
        "vram_total_gb": 0.0,
        "vram_free_actual_gb": 0.0,
        "vram_used_external_gb": 0.0,
        "bf16_24gb_ready": False,
        "bnb_linear4bit_ok": False,
    }

    if cuda_available:
        gib = 1024**3
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        vram_total_gb = round(total_bytes / gib, 3)
        vram_free_gb = round(free_bytes / gib, 3)
        vram_used_gb = round(max(total_bytes - free_bytes, 0) / gib, 3)
        info["vram_total_gb"] = vram_total_gb
        info["vram_free_actual_gb"] = vram_free_gb
        info["vram_used_external_gb"] = vram_used_gb
        info["bf16_24gb_ready"] = bool(vram_free_gb >= 19.0 and bf16_supported)

        if bf16_supported and vram_free_gb >= 0.25:
            a = torch.randn(256, 256, dtype=torch.bfloat16, device="cuda")
            b = torch.randn(256, 256, dtype=torch.bfloat16, device="cuda")
            c = a @ b
            info["bf16_matmul_ok"] = bool(
                tuple(c.shape) == (256, 256) and torch.isfinite(c).all().item()
            )
            del a, b, c
            torch.cuda.empty_cache()

        if bnb is not None and vram_free_gb >= 0.5:
            linear = bnb.nn.Linear4bit(
                256, 256, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4"
            )
            linear = linear.to("cuda")
            x = torch.randn(1, 256, dtype=torch.bfloat16, device="cuda")
            out = linear(x)
            info["bnb_linear4bit_ok"] = tuple(out.shape) == (1, 256)
            del linear, x, out
            torch.cuda.empty_cache()

    return info


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify local GPU (RTX 4090 BF16 / RTX 5060 Ti 4-bit), CUDA, and optional bitsandbytes."
    )
    parser.add_argument("--load-model", action="store_true", help="Load HF model, test hook, and generate.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct", help="HuggingFace model ID")
    parser.add_argument("--quantization", default="auto", choices=["auto", "4bit-nf4", "8bit", "none"])
    args = parser.parse_args()

    report: dict[str, object] = {
        "hardware_profile": detect_device_config().__dict__,
        "cuda_and_bnb": check_cuda_and_bnb(),
    }

    if args.load_model:
        backend = LocalHFBackend(
            BackendConfig(
                model_name=args.model,
                quantization=args.quantization,
                max_new_tokens=64,
                do_sample=False,
            )
        )
        report["model_load"] = backend.load()
        report["forward_hook_check"] = backend.verify_forward_hook()
        session = backend.new_session()
        sample = session("Write a Python one-liner function `rev(s)` that reverses string `s`.")
        report["sample_generation"] = {
            "prompt_tokens": sample.prompt_tokens,
            "completion_tokens": sample.completion_tokens,
            "token_entropy": sample.token_entropy,
            "latency_ms": sample.latency_ms,
            "preview": sample.text[:240],
        }

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
