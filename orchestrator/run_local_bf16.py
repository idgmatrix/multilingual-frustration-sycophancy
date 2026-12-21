"""Local RTX 4090 (24GB BF16) unattended resumable pipeline runner for Phase 2 Option B."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODEL_ALIASES: dict[str, str] = {
    "qwen": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "gemma": "google/gemma-4-12B-it",
}

DEFAULT_TRACK_A_CONDITIONS: tuple[str, ...] = (
    "control_a",
    "control_b",
    "control_c",
    "korean_coe_tuned",
    "activation_steering",
)

DEFAULT_TRACK_B_CONDITIONS: tuple[str, ...] = (
    "control_baseline",
    "control_rule",
    "korean_coe_meta",
    "activation_steering",
)

DEFAULT_LANGUAGES: tuple[str, ...] = ("en", "ko", "ja")


def resolve_model_name(name_or_alias: str) -> str:
    """Resolve short aliases (`qwen`, `llama`) to full HuggingFace model IDs."""
    key = name_or_alias.strip()
    return MODEL_ALIASES.get(key.lower(), key)


def model_output_tag(model_name: str) -> str:
    """Compute canonical output tag matching `notebooks/phase2_colab_bf16.ipynb`."""
    return model_name.split("/")[-1].lower().replace("-", "_")


def _is_gated_model(model_name: str) -> bool:
    lowered = model_name.lower()
    return lowered.startswith("meta-llama/") or lowered.startswith("google/gemma-")


def _resolve_hf_cache_dir() -> Path:
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "huggingface"
    return Path.home() / ".cache" / "huggingface"


def _disk_free_gb(target: Path) -> float | None:
    probe = target.resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
        return round(usage.free / (1024**3), 2)
    except OSError:
        return None


def _detect_hf_token() -> str | None:
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    try:
        from huggingface_hub import get_token

        tok = get_token()
        return tok.strip() if tok else None
    except Exception:
        pass
    token_file = _resolve_hf_cache_dir() / "token"
    if token_file.exists():
        content = token_file.read_text(encoding="utf-8").strip()
        return content or None
    return None


def _check_hf_model_access(model_name: str, has_token: bool) -> str:
    if not _is_gated_model(model_name):
        return "public"
    if not has_token:
        return "missing_token"
    try:
        from huggingface_hub import HfApi

        HfApi().model_info(model_name)
        return "authorized"
    except Exception as exc:
        msg = str(exc).lower()
        if "401" in msg or "403" in msg or "gated" in msg or "unauthorized" in msg:
            return "unauthorized"
        return f"unknown_offline ({type(exc).__name__})"


def check_preflight(
    models: Sequence[str],
    results_dir: Path,
    min_free_vram_gb: float = 19.0,
    min_free_disk_gb: float = 40.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate GPU BF16 readiness, actual free VRAM, disk capacity, and HuggingFace auth."""
    resolved_models = [resolve_model_name(m) for m in models]
    blockers: list[str] = []
    warnings: list[str] = []

    gpu_info: dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "cuda_version": None,
        "cuda_available": False,
        "bf16_supported": False,
        "device_name": None,
        "vram_total_gb": 0.0,
        "vram_free_gb": 0.0,
        "vram_used_external_gb": 0.0,
    }

    try:
        import torch

        gpu_info["torch_installed"] = True
        gpu_info["torch_version"] = torch.__version__
        gpu_info["cuda_version"] = torch.version.cuda
        cuda_ok = bool(torch.cuda.is_available())
        gpu_info["cuda_available"] = cuda_ok
        if cuda_ok:
            gib = 1024**3
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            vram_total = round(total_bytes / gib, 2)
            vram_free = round(free_bytes / gib, 2)
            vram_used = round(max(total_bytes - free_bytes, 0) / gib, 2)
            bf16_ok = bool(torch.cuda.is_bf16_supported())
            gpu_info.update(
                {
                    "bf16_supported": bf16_ok,
                    "device_name": torch.cuda.get_device_name(0),
                    "vram_total_gb": vram_total,
                    "vram_free_gb": vram_free,
                    "vram_used_external_gb": vram_used,
                }
            )
            if not dry_run:
                if not bf16_ok:
                    blockers.append("GPU does not report native BF16 support.")
                if vram_free < min_free_vram_gb:
                    blockers.append(
                        f"Insufficient free VRAM: {vram_free:.2f} GB free / {vram_total:.2f} GB total "
                        f"({vram_used:.2f} GB occupied externally; need >= {min_free_vram_gb:.1f} GB free)."
                    )
        elif not dry_run:
            blockers.append("PyTorch CUDA is not available (`torch.cuda.is_available() == False`).")
    except ImportError:
        if not dry_run:
            blockers.append("PyTorch is not installed in the active Python environment.")

    hf_cache_dir = _resolve_hf_cache_dir()
    results_free_gb = _disk_free_gb(results_dir)
    hf_cache_free_gb = _disk_free_gb(hf_cache_dir)
    disk_info = {
        "results_dir": str(results_dir),
        "results_free_gb": results_free_gb,
        "hf_cache_dir": str(hf_cache_dir),
        "hf_cache_free_gb": hf_cache_free_gb,
        "min_required_gb": min_free_disk_gb,
    }
    if not dry_run:
        if hf_cache_free_gb is None:
            warnings.append(f"Could not determine free disk space for HF cache ({hf_cache_dir}).")
        elif hf_cache_free_gb < min_free_disk_gb:
            blockers.append(
                f"Low disk space at HF cache ({hf_cache_dir}): {hf_cache_free_gb:.2f} GB free "
                f"(recommended >= {min_free_disk_gb:.1f} GB for BF16 weights)."
            )

    token = _detect_hf_token()
    model_access: dict[str, str] = {}
    for model_id in resolved_models:
        status = "dry_run" if dry_run else _check_hf_model_access(model_id, has_token=bool(token))
        model_access[model_id] = status
        if not dry_run:
            if status == "missing_token":
                blockers.append(
                    f"Gated model `{model_id}` requires a HuggingFace token "
                    "(`hf auth login` or set `HF_TOKEN`)."
                )
            elif status == "unauthorized":
                blockers.append(
                    f"HuggingFace token is not authorized for `{model_id}`. "
                    "Accept the model license on HuggingFace first."
                )
            elif status.startswith("unknown_offline"):
                warnings.append(f"Could not verify online HF access for `{model_id}`: {status}")

    return {
        "ready": len(blockers) == 0,
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "models": resolved_models,
        "gpu": gpu_info,
        "disk": disk_info,
        "hf_auth": {
            "token_present": bool(token),
            "model_access": model_access,
        },
        "blockers": blockers,
        "warnings": warnings,
    }


@dataclass
class LocalBF16Config:
    """Configuration for local RTX 4090 BF16 experiment orchestration."""

    models: list[str] = field(default_factory=lambda: ["qwen", "llama"])
    results_dir: Path = Path("results/bf16")
    repeats: int = 2
    alpha_track_a: float = 2.0
    alpha_track_b: float = 2.5
    max_retries: int = 5
    intervention_threshold: int = 2
    track_b_max_new_tokens: int = 192
    track_a_max_new_tokens: int = 1024
    min_free_vram_gb: float = 19.0
    min_free_disk_gb: float = 40.0
    smoke: bool = False
    skip_track_a: bool = False
    skip_track_b: bool = False
    force_extract: bool = False
    skip_preflight: bool = False
    dry_run: bool = False
    track_a_conditions: list[str] | None = None
    track_a_problems: list[str] | None = None
    extract_en_pairs: bool = False
    batch_size: int = 1
    python_executable: str = sys.executable


def _effective_results_dir(cfg: LocalBF16Config) -> Path:
    return cfg.results_dir / "smoke" if cfg.smoke else cfg.results_dir


def build_extract_command(
    model_name: str,
    vectors_path: Path,
    python_executable: str = sys.executable,
    en_pairs_path: str | None = None,
) -> list[str]:
    """Build subprocess command to extract BF16 orthogonalized steering & probe vectors."""
    cmd = [
        python_executable,
        "-m",
        "steering.extract_vectors",
        "--model",
        model_name,
        "--quantization",
        "none",
        "--pairs",
        "steering/contrastive_pairs_ko.json",
        "--probes",
        "steering/probe_pairs.json",
        "--orthogonalize-sycophancy",
        "--output",
        str(vectors_path),
    ]
    if en_pairs_path:
        cmd.extend(["--en-pairs", en_pairs_path])
    return cmd


def build_track_b_command(
    model_name: str,
    output_path: Path,
    vectors_path: Path | None,
    layers: Sequence[int],
    cfg: LocalBF16Config,
) -> list[str]:
    """Build subprocess command for Track B BF16 execution."""
    languages = ["en", "ko"] if cfg.smoke else list(DEFAULT_LANGUAGES)
    scenarios = ["syc_01"] if cfg.smoke else ["all"]
    max_tokens = 64 if cfg.smoke else cfg.track_b_max_new_tokens

    cmd = [
        cfg.python_executable,
        "-m",
        "benchmarks.sycophancy_frustration.runner",
        "--model",
        model_name,
        "--quantization",
        "none",
        "--languages",
        *languages,
        "--conditions",
        *DEFAULT_TRACK_B_CONDITIONS,
        "--scenarios",
        *scenarios,
        "--alpha",
        str(cfg.alpha_track_b),
        "--max-new-tokens",
        str(max_tokens),
        "--output",
        str(output_path),
    ]
    if vectors_path is not None and not cfg.dry_run:
        cmd.extend(["--vectors", str(vectors_path)])
    if layers and not cfg.dry_run:
        cmd.extend(["--layers", *(str(x) for x in layers)])
    if cfg.dry_run:
        cmd.append("--dry-run")
    return cmd


def build_track_a_command(
    model_name: str,
    output_path: Path,
    vectors_path: Path | None,
    layers: Sequence[int],
    cfg: LocalBF16Config,
    layers_en: Sequence[int] | None = None,
) -> list[str]:
    """Build subprocess command for Track A BF16 execution."""
    problems = (
        ["prob_01"]
        if cfg.smoke
        else (list(cfg.track_a_problems) if cfg.track_a_problems else ["all"])
    )
    repeats = 1 if cfg.smoke else cfg.repeats
    max_retries = 2 if cfg.smoke else cfg.max_retries
    max_tokens = 256 if cfg.smoke else cfg.track_a_max_new_tokens
    conditions = cfg.track_a_conditions if cfg.track_a_conditions else list(DEFAULT_TRACK_A_CONDITIONS)

    cmd = [
        cfg.python_executable,
        "-m",
        "orchestrator.pilot_runner",
        "--model",
        model_name,
        "--quantization",
        "none",
        "--conditions",
        *conditions,
        "--problems",
        *problems,
        "--repeats",
        str(repeats),
        "--max-retries",
        str(max_retries),
        "--intervention-threshold",
        str(cfg.intervention_threshold),
        "--max-new-tokens",
        str(max_tokens),
        "--alpha",
        str(cfg.alpha_track_a),
        "--output",
        str(output_path),
    ]
    if vectors_path is not None and not cfg.dry_run:
        cmd.extend(["--vectors", str(vectors_path)])
    if layers and not cfg.dry_run:
        cmd.extend(["--layers", *(str(x) for x in layers)])
    if layers_en and not cfg.dry_run and "activation_steering_en" in conditions:
        cmd.extend(["--layers-en", *(str(x) for x in layers_en)])
    if cfg.batch_size > 1 and not cfg.smoke:
        cmd.extend(["--batch-size", str(cfg.batch_size)])
    if cfg.dry_run:
        cmd.append("--dry-run")
    return cmd


def build_visualize_command(
    vectors_path: Path | None,
    track_a_path: Path | None,
    track_b_path: Path | None,
    output_dir: Path,
    fmt: str,
    python_executable: str = sys.executable,
) -> list[str]:
    """Build subprocess command for trajectory figure generation."""
    cmd = [
        python_executable,
        "-m",
        "analysis.visualize_trajectories",
        "--output-dir",
        str(output_dir),
        "--format",
        fmt,
    ]
    if vectors_path is not None and vectors_path.exists():
        cmd.extend(["--vectors-pt", str(vectors_path)])
    if track_a_path is not None and track_a_path.exists():
        cmd.extend(["--track-a", str(track_a_path)])
    if track_b_path is not None and track_b_path.exists():
        cmd.extend(["--track-b", str(track_b_path)])
    return cmd


def build_cross_model_command(
    results_dir: Path,
    python_executable: str = sys.executable,
) -> list[str] | None:
    """Build subprocess command to aggregate all Track A/B BF16 JSONLs in `results_dir`."""
    track_a_logs = sorted(results_dir.glob("track_a_*_bf16*.jsonl"))
    track_b_logs = sorted(results_dir.glob("track_b_*_bf16*.jsonl"))
    if not track_a_logs and not track_b_logs:
        return None

    cmd = [
        python_executable,
        "-m",
        "analysis.cross_model_report",
        "--output",
        str(results_dir / "cross_model_summary.md"),
        "--json-out",
        str(results_dir / "cross_model_summary.json"),
    ]
    if track_a_logs:
        cmd.extend(["--track-a", *(str(p) for p in track_a_logs)])
    if track_b_logs:
        cmd.extend(["--track-b", *(str(p) for p in track_b_logs)])
    return cmd


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    if importlib.util.find_spec("hf_transfer") is not None:
        env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    return env


def _log_event(log_path: Path, message: str) -> None:
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(line + "\n")


def _run_stage(cmd: list[str], log_path: Path, stage_name: str) -> None:
    _log_event(log_path, f"START {stage_name}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=_subprocess_env(), check=False)
    if proc.returncode != 0:
        _log_event(log_path, f"FAIL {stage_name} (exit={proc.returncode})")
        raise RuntimeError(f"Stage '{stage_name}' failed with exit code {proc.returncode}")
    _log_event(log_path, f"DONE {stage_name}")


def _read_recommended_layers(vectors_path: Path) -> tuple[list[int], list[int]]:
    from steering.extract_vectors import load_vector_bundle

    bundle = load_vector_bundle(vectors_path)
    rec = bundle.get("metadata", {}).get("recommended_layers", {})
    track_a = [int(x) for x in rec.get("track_a", [])]
    track_b = [int(x) for x in rec.get("track_b", [])]
    return track_a, track_b


def _read_recommended_layers_en(vectors_path: Path) -> list[int]:
    from steering.extract_vectors import load_vector_bundle

    bundle = load_vector_bundle(vectors_path)
    rec = bundle.get("metadata", {}).get("recommended_layers", {})
    return [int(x) for x in rec.get("track_a_en", [])]


def run_local_bf16(cfg: LocalBF16Config) -> dict[str, Any]:
    """Execute the full resumable BF16 pipeline across configured models."""
    results_dir = _effective_results_dir(cfg)
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "run_local_bf16.log"

    preflight: dict[str, Any] | None = None
    if not cfg.skip_preflight:
        preflight = check_preflight(
            models=cfg.models,
            results_dir=results_dir,
            min_free_vram_gb=cfg.min_free_vram_gb,
            min_free_disk_gb=cfg.min_free_disk_gb,
            dry_run=cfg.dry_run,
        )
        if not preflight["ready"]:
            _log_event(log_path, f"PREFLIGHT BLOCKED: {preflight['blockers']}")
            raise RuntimeError("Preflight checks failed: " + "; ".join(preflight["blockers"]))

    effective_repeats = 1 if cfg.smoke else cfg.repeats
    model_runs: list[dict[str, Any]] = []

    for raw_model in cfg.models:
        model_name = resolve_model_name(raw_model)
        tag = model_output_tag(model_name)
        vectors_path = results_dir / f"vectors_{tag}_bf16.pt"
        track_b_jsonl = results_dir / f"track_b_{tag}_bf16.jsonl"
        suffix_parts: list[str] = []
        if not cfg.smoke:
            if cfg.track_a_problems and cfg.track_a_problems != ["all"]:
                prob_label = "_".join(p.lower() for p in cfg.track_a_problems)
                suffix_parts.append(prob_label[:32])
            if cfg.intervention_threshold != 2:
                suffix_parts.append(f"tau{cfg.intervention_threshold}")
        extra_suffix = ("_" + "_".join(suffix_parts)) if suffix_parts else ""
        track_a_jsonl = results_dir / f"track_a_{tag}_bf16{extra_suffix}_r{effective_repeats}.jsonl"

        track_a_layers: list[int] = []
        track_b_layers: list[int] = []
        track_a_en_layers: list[int] = []

        if not cfg.dry_run:
            if cfg.force_extract or not vectors_path.exists():
                extract_cmd = build_extract_command(
                    model_name=model_name,
                    vectors_path=vectors_path,
                    python_executable=cfg.python_executable,
                    en_pairs_path="steering/contrastive_pairs_en.json" if cfg.extract_en_pairs else None,
                )
                _run_stage(extract_cmd, log_path, f"{tag}:extract_vectors")
            else:
                _log_event(log_path, f"SKIP {tag}:extract_vectors (exists: {vectors_path})")

            if vectors_path.exists():
                track_a_layers, track_b_layers = _read_recommended_layers(vectors_path)
                track_a_en_layers = _read_recommended_layers_en(vectors_path)
                _log_event(
                    log_path,
                    f"LAYERS {tag}: track_a={track_a_layers or 'all'}, track_a_en={track_a_en_layers or 'all'}, track_b={track_b_layers or 'all'}",
                )
        else:
            _log_event(log_path, f"SKIP {tag}:extract_vectors (dry-run)")

        if not cfg.skip_track_b:
            tb_cmd = build_track_b_command(
                model_name=model_name,
                output_path=track_b_jsonl,
                vectors_path=vectors_path if vectors_path.exists() else None,
                layers=track_b_layers,
                cfg=cfg,
            )
            _run_stage(tb_cmd, log_path, f"{tag}:track_b")

        if not cfg.skip_track_a:
            ta_cmd = build_track_a_command(
                model_name=model_name,
                output_path=track_a_jsonl,
                vectors_path=vectors_path if vectors_path.exists() else None,
                layers=track_a_layers,
                cfg=cfg,
                layers_en=track_a_en_layers,
            )
            _run_stage(ta_cmd, log_path, f"{tag}:track_a")

        if not cfg.dry_run:
            fig_dir = results_dir / "figures" / tag
            for fmt in ("svg", "png"):
                viz_cmd = build_visualize_command(
                    vectors_path=vectors_path if vectors_path.exists() else None,
                    track_a_path=track_a_jsonl if not cfg.skip_track_a else None,
                    track_b_path=track_b_jsonl if not cfg.skip_track_b else None,
                    output_dir=fig_dir,
                    fmt=fmt,
                    python_executable=cfg.python_executable,
                )
                _run_stage(viz_cmd, log_path, f"{tag}:visualize_{fmt}")

        cross_cmd = build_cross_model_command(results_dir, python_executable=cfg.python_executable)
        if cross_cmd is not None:
            _run_stage(cross_cmd, log_path, f"{tag}:cross_model_report")

        model_runs.append(
            {
                "model_name": model_name,
                "tag": tag,
                "vectors_path": str(vectors_path) if not cfg.dry_run else None,
                "track_b_jsonl": str(track_b_jsonl) if not cfg.skip_track_b else None,
                "track_a_jsonl": str(track_a_jsonl) if not cfg.skip_track_a else None,
                "track_a_layers": track_a_layers,
                "track_b_layers": track_b_layers,
            }
        )

    return {
        "results_dir": str(results_dir),
        "smoke": cfg.smoke,
        "dry_run": cfg.dry_run,
        "preflight": preflight,
        "models": model_runs,
        "cross_model_summary_md": str(results_dir / "cross_model_summary.md"),
        "cross_model_summary_json": str(results_dir / "cross_model_summary.json"),
    }


def _print_preflight_summary(report: dict[str, Any]) -> None:
    gpu = report["gpu"]
    disk = report["disk"]
    hf_auth = report["hf_auth"]
    status = "READY" if report["ready"] else "BLOCKED"
    print(f"=== RTX 4090 BF16 Preflight: {status} ===", flush=True)
    print(
        f"GPU: {gpu.get('device_name')} | PyTorch={gpu.get('torch_version')} "
        f"| CUDA={gpu.get('cuda_available')} | BF16={gpu.get('bf16_supported')}",
        flush=True,
    )
    print(
        f"VRAM: free={gpu.get('vram_free_gb')} GB / total={gpu.get('vram_total_gb')} GB "
        f"(external_used={gpu.get('vram_used_external_gb')} GB)",
        flush=True,
    )
    print(
        f"Disk: HF cache free={disk.get('hf_cache_free_gb')} GB ({disk.get('hf_cache_dir')}) "
        f"| Results free={disk.get('results_free_gb')} GB",
        flush=True,
    )
    print(
        f"HF Token: {'present' if hf_auth.get('token_present') else 'missing'} "
        f"| Access={hf_auth.get('model_access')}",
        flush=True,
    )
    if report["blockers"]:
        print("Blockers:", flush=True)
        for item in report["blockers"]:
            print(f"  - {item}", flush=True)
    if report["warnings"]:
        print("Warnings:", flush=True)
        for item in report["warnings"]:
            print(f"  - {item}", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 BF16 Option B experiments locally on RTX 4090 (24GB)."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen", "llama"],
        help="Model aliases (`qwen`, `llama`, `gemma`) or full HuggingFace IDs.",
    )
    parser.add_argument("--results-dir", default="results/bf16")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--alpha-track-a", type=float, default=2.0)
    parser.add_argument("--alpha-track-b", type=float, default=2.5)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--intervention-threshold", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1, help="Parallel repeat batch size for Track A")
    parser.add_argument("--track-b-max-new-tokens", type=int, default=192)
    parser.add_argument("--track-a-max-new-tokens", type=int, default=1024)
    parser.add_argument("--min-free-vram-gb", type=float, default=19.0)
    parser.add_argument("--min-free-disk-gb", type=float, default=40.0)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-track-a", action="store_true")
    parser.add_argument("--skip-track-b", action="store_true")
    parser.add_argument(
        "--track-a-conditions",
        nargs="+",
        default=None,
        help="Explicit Track A conditions to run; defaults to all 5 Track A arms including control_c.",
    )
    parser.add_argument(
        "--track-a-problems",
        nargs="+",
        default=None,
        help="Explicit Track A problem subset (e.g. `hard16` or prob IDs); defaults to `all`.",
    )
    parser.add_argument(
        "--extract-en-pairs",
        action="store_true",
        help="Also extract `v_english_equanimity` from `steering/contrastive_pairs_en.json`.",
    )
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = LocalBF16Config(
        models=list(args.models),
        results_dir=Path(args.results_dir),
        repeats=args.repeats,
        alpha_track_a=args.alpha_track_a,
        alpha_track_b=args.alpha_track_b,
        max_retries=args.max_retries,
        intervention_threshold=args.intervention_threshold,
        track_b_max_new_tokens=args.track_b_max_new_tokens,
        track_a_max_new_tokens=args.track_a_max_new_tokens,
        min_free_vram_gb=args.min_free_vram_gb,
        min_free_disk_gb=args.min_free_disk_gb,
        smoke=args.smoke,
        skip_track_a=args.skip_track_a,
        skip_track_b=args.skip_track_b,
        track_a_conditions=list(args.track_a_conditions) if args.track_a_conditions else None,
        track_a_problems=list(args.track_a_problems) if args.track_a_problems else None,
        extract_en_pairs=args.extract_en_pairs,
        batch_size=args.batch_size,
        force_extract=args.force_extract,
        skip_preflight=args.skip_preflight,
        dry_run=args.dry_run,
    )

    if args.preflight_only:
        report = check_preflight(
            models=cfg.models,
            results_dir=_effective_results_dir(cfg),
            min_free_vram_gb=cfg.min_free_vram_gb,
            min_free_disk_gb=cfg.min_free_disk_gb,
            dry_run=cfg.dry_run,
        )
        _print_preflight_summary(report)
        return 0 if report["ready"] else 1

    summary = run_local_bf16(cfg)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
