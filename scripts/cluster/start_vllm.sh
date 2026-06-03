# Environment-specific example scripts for a Slurm/A100 cluster; edit paths, partitions, and node names for your environment.
#!/usr/bin/env bash
set -euo pipefail

# Qwen2.5-32B OpenAI-compatible vLLM server for the A100 Slurm cluster.
# Run inside a Slurm GPU allocation. Slurm owns CUDA_VISIBLE_DEVICES.
if [[ -z "${SLURM_JOB_ID:-}" && "${ALLOW_NON_SLURM_VLLM:-0}" != "1" ]]; then
  echo "Refusing to start vLLM outside a Slurm allocation. Use sbatch/srun, or set ALLOW_NON_SLURM_VLLM=1 for a controlled local test." >&2
  exit 2
fi

TP_SIZE="${TP_SIZE:-2}"
PP_SIZE="${PP_SIZE:-1}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MODEL_DIR="${MODEL_DIR:-${MODEL_DIR}/models/Qwen2.5-32B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen2.5-32B-Instruct}"
HF_HOME="${HF_HOME:-${MODEL_DIR}/hf_cache}"
HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${MODEL_DIR}/vllm_cache}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
DTYPE="${DTYPE:-bfloat16}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
DISABLE_CUSTOM_ALL_REDUCE="${DISABLE_CUSTOM_ALL_REDUCE:-0}"

export HF_HOME
export HF_HUB_CACHE
export VLLM_CACHE_ROOT

ARGS=(
  -m vllm.entrypoints.cli.main serve "${MODEL_DIR}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --dtype "${DTYPE}"
  --tensor-parallel-size "${TP_SIZE}"
  --pipeline-parallel-size "${PP_SIZE}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --max-model-len "${MAX_MODEL_LEN}"
)

if [[ "${ENFORCE_EAGER}" == "1" ]]; then
  ARGS+=(--enforce-eager)
fi

if [[ "${DISABLE_CUSTOM_ALL_REDUCE}" == "1" ]]; then
  ARGS+=(--disable-custom-all-reduce)
fi

echo "Starting Qwen vLLM on host=$(hostname) job=${SLURM_JOB_ID:-none} visible_gpus=${CUDA_VISIBLE_DEVICES:-all-visible} tp=${TP_SIZE} pp=${PP_SIZE} dtype=${DTYPE} model=${MODEL_DIR}" >&2

exec "$(dirname "$0")/../.venv-llm/bin/python" "${ARGS[@]}"
