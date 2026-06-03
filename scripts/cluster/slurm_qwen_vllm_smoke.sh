# Environment-specific example scripts for a Slurm/A100 cluster; edit paths, partitions, and node names for your environment.
#!/usr/bin/env bash
#SBATCH -p <your-a100-partition>
#SBATCH -G 2
#SBATCH -t 0-01:00
#SBATCH -J ai_composer
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err

set -euo pipefail

cd "${AICOMPOSER_ROOT:-$PWD}"
mkdir -p outputs/logs outputs/vllm_smoke

export HF_HOME=${MODEL_DIR}/hf_cache
export HF_HUB_CACHE=${MODEL_DIR}/hf_cache/hub
export TRANSFORMERS_CACHE=${MODEL_DIR}/hf_cache/hub
export VLLM_CACHE_ROOT=${MODEL_DIR}/vllm_cache
export TOKENIZERS_PARALLELISM=false

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MODEL="${SERVED_MODEL_NAME:-Qwen2.5-32B-Instruct}"
LOG_PATH="outputs/logs/qwen32b_vllm_server.${SLURM_JOB_ID}.log"
SUMMARY_PATH="outputs/vllm_smoke/qwen32b_vllm_smoke.${SLURM_JOB_ID}.json"
export HOST PORT SERVED_MODEL_NAME="${MODEL}" SUMMARY_PATH

echo "JOBID=${SLURM_JOB_ID:-}"
echo "NODELIST=${SLURM_JOB_NODELIST:-}"
echo "HOST=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
date '+START %Y-%m-%d %H:%M:%S %Z'
nvidia-smi

TP_SIZE="${TP_SIZE:-2}" \
PP_SIZE="${PP_SIZE:-1}" \
HOST="${HOST}" \
PORT="${PORT}" \
DTYPE="${DTYPE:-bfloat16}" \
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}" \
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}" \
./serving/start_vllm.sh >"${LOG_PATH}" 2>&1 &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null || true; wait ${SERVER_PID} 2>/dev/null || true' EXIT

echo "server_pid=${SERVER_PID}"
echo "server_log=${LOG_PATH}"

READY=0
for _ in $(seq 1 180); do
  if curl -fsS "http://${HOST}:${PORT}/v1/models" >/tmp/qwen32b_models.${SLURM_JOB_ID}.json 2>/dev/null; then
    READY=1
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "vLLM server exited early" >&2
    tail -120 "${LOG_PATH}" >&2 || true
    exit 1
  fi
  sleep 2
done

if [[ "${READY}" != "1" ]]; then
  echo "vLLM server did not become ready" >&2
  tail -120 "${LOG_PATH}" >&2 || true
  exit 1
fi

.venv-llm/bin/python -c '
import json
import os
import time
from openai import OpenAI

host = os.environ.get("HOST", "127.0.0.1")
port = os.environ.get("PORT", "8000")
model = os.environ.get("SERVED_MODEL_NAME", "Qwen2.5-32B-Instruct")
summary_path = os.environ["SUMMARY_PATH"]
client = OpenAI(base_url=f"http://{host}:{port}/v1", api_key="EMPTY")
start = time.time()
response = client.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": "You are a concise local smoke-test assistant."},
        {"role": "user", "content": "Reply in one sentence: vLLM is ready for AI Composer."},
    ],
    max_tokens=48,
    temperature=0.0,
)
elapsed = time.time() - start
payload = {
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.uname().nodename,
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "model": model,
    "elapsed_sec": round(elapsed, 3),
    "response": response.choices[0].message.content,
    "usage": response.usage.model_dump() if response.usage else None,
}
os.makedirs(os.path.dirname(summary_path), exist_ok=True)
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)
    f.write("\n")
print(json.dumps(payload, ensure_ascii=False, indent=2))
'

nvidia-smi
date '+END %Y-%m-%d %H:%M:%S %Z'
