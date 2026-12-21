#!/usr/bin/env bash
set -euo pipefail

# Turnkey Phase 2 BF16 runner for google/gemma-4-12B-it on 48GB–80GB BF16 GPUs
# Recommended GPUs: L40S (48GB), RTX 6000 Ada (48GB), or A100 (40GB / 80GB)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_DIR"

MODEL_NAME="${MODEL_NAME:-google/gemma-4-12B-it}"
REPEATS="${REPEATS:-2}"
SMOKE="${SMOKE:-0}"
MIN_FREE_VRAM_GB="${MIN_FREE_VRAM_GB:-34.0}"
MIN_FREE_DISK_GB="${MIN_FREE_DISK_GB:-45.0}"
SKIP_TRACK_B="${SKIP_TRACK_B:-0}"
TRACK_A_CONDITIONS="${TRACK_A_CONDITIONS:-}"

if [[ -d "/workspace" && -w "/workspace" ]]; then
  export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
  RESULTS_DIR="${RESULTS_DIR:-/workspace/affective-engineering-results}"
else
  RESULTS_DIR="${RESULTS_DIR:-results/bf16}"
fi

mkdir -p "$RESULTS_DIR"
if [[ -n "${HF_HOME:-}" ]]; then
  mkdir -p "$HF_HOME"
fi

export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export TOKENIZERS_PARALLELISM=false
export PIP_NO_CACHE_DIR=1

echo "============================================================"
echo "Affective Engineering — Gemma-4-12B-it BF16 Cloud Runner"
echo "Repo:        $REPO_DIR"
echo "Model:       $MODEL_NAME"
echo "Results dir: $RESULTS_DIR"
echo "HF_HOME:     ${HF_HOME:-$HOME/.cache/huggingface}"
echo "Repeats:     $REPEATS | Smoke: $SMOKE"
echo "============================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader
else
  echo "ERROR: nvidia-smi not found. A CUDA GPU pod is required." >&2
  exit 1
fi

echo "--- Disk space ---"
df -h "$REPO_DIR" "$RESULTS_DIR"

HF_CACHE_BASE="${HF_HOME:-$HOME/.cache/huggingface}"
if [[ -z "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" && ! -f "${HF_CACHE_BASE}/token" ]]; then
  echo "ERROR: HuggingFace token is required for gated model $MODEL_NAME." >&2
  echo "  1) Accept the Gemma 4 license on https://huggingface.co/$MODEL_NAME" >&2
  echo "  2) Export your token before running: export HF_TOKEN=\"hf_...\"" >&2
  exit 1
fi

echo "--- Installing / upgrading Python dependencies ---"
if ! python3 -c "import torch" >/dev/null 2>&1; then
  python3 -m pip install --upgrade torch
fi

python3 -m pip install --upgrade \
  "transformers>=5.0.0" \
  "accelerate>=0.34.0" \
  "safetensors>=0.4.0" \
  "huggingface_hub>=0.25.0" \
  hf_transfer \
  sentencepiece \
  protobuf \
  "numpy>=1.26.0" \
  "scipy>=1.12.0" \
  "scikit-learn>=1.4.0" \
  "pandas>=2.2.0" \
  "matplotlib>=3.8.0" \
  "seaborn>=0.13.0"

python3 -m pip install --no-deps --no-build-isolation -e .

echo "--- Verifying CUDA, BF16, and Gemma 4 support ---"
python3 - <<'PY'
import torch
import transformers
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| BF16:", torch.cuda.is_bf16_supported())
print("Transformers:", transformers.__version__)
assert torch.cuda.is_available(), "CUDA is not available"
assert torch.cuda.is_bf16_supported(), "BF16 is not supported on this GPU"
assert hasattr(transformers, "Gemma4ForConditionalGeneration"), (
    f"Installed transformers ({transformers.__version__}) lacks Gemma4ForConditionalGeneration"
)
PY

echo "--- Running preflight check ---"
python3 -m orchestrator.run_local_bf16 \
  --models "$MODEL_NAME" \
  --results-dir "$RESULTS_DIR" \
  --min-free-vram-gb "$MIN_FREE_VRAM_GB" \
  --min-free-disk-gb "$MIN_FREE_DISK_GB" \
  --preflight-only

CMD=(
  python3 -m orchestrator.run_local_bf16
  --models "$MODEL_NAME"
  --results-dir "$RESULTS_DIR"
  --repeats "$REPEATS"
  --min-free-vram-gb "$MIN_FREE_VRAM_GB"
  --min-free-disk-gb "$MIN_FREE_DISK_GB"
)
if [[ "$SMOKE" == "1" ]]; then
  CMD+=(--smoke)
fi
if [[ "$SKIP_TRACK_B" == "1" ]]; then
  CMD+=(--skip-track-b)
fi
if [[ -n "$TRACK_A_CONDITIONS" ]]; then
  read -r -a TRACK_A_COND_ARR <<< "$TRACK_A_CONDITIONS"
  CMD+=(--track-a-conditions "${TRACK_A_COND_ARR[@]}")
fi

echo "--- Starting experiment: ${CMD[*]} ---"
"${CMD[@]}"

STAMP="$(date +%Y%m%d_%H%M%S)"
ARCHIVE_PATH="${RESULTS_DIR}/gemma4_12b_bf16_results_${STAMP}.tar.gz"
SOURCE_DIR="$RESULTS_DIR"
if [[ "$SMOKE" == "1" ]]; then
  SOURCE_DIR="${RESULTS_DIR}/smoke"
fi

echo "--- Packaging results into $ARCHIVE_PATH ---"
FIND_EXCLUDES=()
if [[ "$SMOKE" != "1" ]]; then
  FIND_EXCLUDES=(-not -path "*/smoke/*")
fi
TAR_ITEMS=()
while IFS= read -r -d '' entry; do
  rel="${entry#${SOURCE_DIR}/}"
  TAR_ITEMS+=("$rel")
done < <(
  find "$SOURCE_DIR" -maxdepth 4 \
    \( -name "*.jsonl" -o -name "*_summary.md" -o -name "*_summary.json" \
       -o -name "*.pt" -o -name "run_local_bf16.log" -o -name "cross_model_summary.*" \
       -o -path "*/figures/*" \) \
    "${FIND_EXCLUDES[@]}" \
    -print0
)

if [[ ${#TAR_ITEMS[@]} -gt 0 ]]; then
  tar -czf "$ARCHIVE_PATH" -C "$SOURCE_DIR" "${TAR_ITEMS[@]}"
  echo "Archive ready: $ARCHIVE_PATH"
  ls -lh "$ARCHIVE_PATH"
else
  echo "WARNING: No result files matched for archiving under $SOURCE_DIR" >&2
fi

echo ""
echo "Next steps after downloading $ARCHIVE_PATH to your local analysis environment:"
echo "  tar -xzf gemma4_12b_bf16_results_${STAMP}.tar.gz -C results/bf16/"
echo "  .\\.venv\\Scripts\\python.exe -m analysis.cross_model_report --track-a results\\bf16\\track_a_*_bf16*.jsonl --track-b results\\bf16\\track_b_*_bf16*.jsonl --output results\\bf16\\cross_model_summary.md --json-out results\\bf16\\cross_model_summary.json"

