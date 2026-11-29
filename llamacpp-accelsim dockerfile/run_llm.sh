#!/usr/bin/env bash
set -euo pipefail

# Run one short inference, with exactly one logical matrix operation on CUDA.

usage() {
    cat <<'EOF'
Run one short inference on a pre-downloaded GGUF model, then exit.
Nothing is installed or downloaded.
The default mode requires the patched CUDA build from Dockerfile.gpu.

Usage:
  ./run_llm.sh /models/model.gguf
  ./run_llm.sh /models/model.gguf "Explain gravity in one sentence."

Default prompt: What is 2 + 2? Answer in one short sentence.

Environment variables:
  LLAMA_CLI     Executable name or path (default: llama-cli)
  LLM_CONTEXT   Context size in tokens (default: 2048)
  LLM_TOKENS    Maximum tokens to generate (default: 64)
  LLM_GPU_ONCE  1 = one matrix execution on CUDA; 0 = all CPU (default: 1)
  LLM_GPU_OP    Tensor to execute on CUDA once (default: ffn_up-0)
  LLM_GPU_DEVICE CUDA device name (default: CUDA0)
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi

if (( $# < 1 || $# > 2 )); then
    usage >&2
    exit 2
fi

model_path="$1"
prompt="${2:-What is 2 + 2? Answer in one short sentence.}"

if [[ ! -f "$model_path" || ! -r "$model_path" ]]; then
    printf 'Model file does not exist or is not readable: %s\n' "$model_path" >&2
    exit 1
fi

llama_cli="${LLAMA_CLI:-llama-cli}"
if ! command -v "$llama_cli" >/dev/null 2>&1; then
    printf 'Cannot find %s. Set LLAMA_CLI to your existing llama-cli executable.\n' "$llama_cli" >&2
    exit 127
fi

gpu_once="${LLM_GPU_ONCE:-1}"
if [[ "$gpu_once" != 0 && "$gpu_once" != 1 ]]; then
    printf 'LLM_GPU_ONCE must be 0 or 1.\n' >&2
    exit 2
fi

args=(
    --offline \
    --model "$model_path" \
    --ctx-size "${LLM_CONTEXT:-2048}" \
    --n-predict "${LLM_TOKENS:-64}" \
    --temp 0 \
    --single-turn \
    --simple-io \
    --no-display-prompt \
    --no-warmup \
    --device none \
    --gpu-layers 0 \
    --no-op-offload \
    --no-kv-offload \
    --no-repack \
    --fit off \
    --prompt "$prompt"
)

unset GGML_ONE_GPU_OP GGML_ONE_GPU_DEVICE
if [[ "$gpu_once" == 0 ]]; then
    exec "$llama_cli" "${args[@]}"
fi

export GGML_ONE_GPU_OP="${LLM_GPU_OP:-ffn_up-0}"
export GGML_ONE_GPU_DEVICE="${LLM_GPU_DEVICE:-CUDA0}"
export GGML_CUDA_DISABLE_GRAPHS=1
log=$(mktemp)
trap 'rm -- "$log"' EXIT

# Keep generated text on stdout and engine diagnostics on stderr. Check the
# engine's completion marker so unpatched builds and missing tensors fail.
status=0
"$llama_cli" "${args[@]}" 2>"$log" || status=$?
cat "$log" >&2
if (( status != 0 )); then
    exit "$status"
fi
count=$(grep -c '^\[one-gpu-op\] completed count=1 ' "$log" || true)
if [[ "$count" != 1 ]]; then
    printf 'Expected exactly one GPU matrix execution; observed %s. Use Dockerfile.gpu and a model containing %s.\n' \
        "$count" "$GGML_ONE_GPU_OP" >&2
    exit 1
fi
