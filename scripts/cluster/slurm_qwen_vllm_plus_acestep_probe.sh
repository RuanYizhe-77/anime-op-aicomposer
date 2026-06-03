# Environment-specific example scripts for a Slurm/A100 cluster; edit paths, partitions, and node names for your environment.
#!/usr/bin/env bash
#SBATCH -p <your-a100-partition>
#SBATCH -G 3
#SBATCH -t 0-12:00
#SBATCH -J ai_composer
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err

set -euo pipefail

cd "${AICOMPOSER_ROOT:-$PWD}"
mkdir -p outputs/logs outputs/qwen_vllm_inference_node outputs/acestep_a100_bf16_probe

export HF_HOME=${MODEL_DIR}/hf_cache
export HF_HUB_CACHE=${MODEL_DIR}/hf_cache/hub
export TRANSFORMERS_CACHE=${MODEL_DIR}/hf_cache/hub
export VLLM_CACHE_ROOT=${MODEL_DIR}/vllm_cache
export ACESTEP_CHECKPOINTS_DIR=${MODEL_DIR}/acestep_checkpoints
export ACESTEP_DISABLE_TQDM=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=<repo>:<repo>/external/ACE-Step-1.5${PYTHONPATH:+:$PYTHONPATH}

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MODEL="${SERVED_MODEL_NAME:-Qwen2.5-32B-Instruct}"
LOG_PATH="outputs/logs/qwen_vllm_inference_node.${SLURM_JOB_ID}.log"
SMOKE_PATH="outputs/qwen_vllm_inference_node/smoke.${SLURM_JOB_ID}.json"
STATE_PATH="outputs/qwen_vllm_inference_node/state.${SLURM_JOB_ID}.json"
LATEST_PATH="outputs/qwen_vllm_inference_node/latest.json"
ACE_ROOT="outputs/acestep_a100_bf16_probe"
ACE_DONE_PATH="${ACE_ROOT}/ACE_DONE.${SLURM_JOB_ID}.json"
KEEPALIVE_AFTER_ACE="${KEEPALIVE_AFTER_ACE:-1}"
export HOST PORT SERVED_MODEL_NAME="${MODEL}" SMOKE_PATH STATE_PATH LATEST_PATH ACE_DONE_PATH ACE_ROOT KEEPALIVE_AFTER_ACE
export LOG_PATH

IFS=',' read -r -a ALLOCATED_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2}"
if [[ "${#ALLOCATED_GPUS[@]}" -lt 3 ]]; then
  echo "Need 3 Slurm-granted visible GPUs, got CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" >&2
  exit 2
fi
VLLM_VISIBLE="${ALLOCATED_GPUS[0]},${ALLOCATED_GPUS[1]}"
ACE_VISIBLE="${ALLOCATED_GPUS[2]}"
export VLLM_VISIBLE ACE_VISIBLE

echo "JOBID=${SLURM_JOB_ID:-}"
echo "NODELIST=${SLURM_JOB_NODELIST:-}"
echo "HOST=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "VLLM_VISIBLE=${VLLM_VISIBLE}"
echo "ACE_VISIBLE=${ACE_VISIBLE}"
date '+START %Y-%m-%d %H:%M:%S %Z'
nvidia-smi

.venv-llm/bin/python -c '
import json, os, time
host = os.environ.get("HOST", "127.0.0.1")
port = os.environ.get("PORT", "8000")
payload = {
    "status": "starting",
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.uname().nodename,
    "slurm_node_list": os.environ.get("SLURM_JOB_NODELIST"),
    "allocated_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "vllm_visible": os.environ["VLLM_VISIBLE"],
    "ace_visible": os.environ["ACE_VISIBLE"],
    "endpoint": f"http://{host}:{port}/v1",
    "model": os.environ.get("SERVED_MODEL_NAME", "Qwen2.5-32B-Instruct"),
    "started_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
}
for path in (os.environ["STATE_PATH"], os.environ["LATEST_PATH"]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
'

CUDA_VISIBLE_DEVICES="${VLLM_VISIBLE}" \
TP_SIZE="${TP_SIZE:-2}" \
PP_SIZE="${PP_SIZE:-1}" \
HOST="${HOST}" \
PORT="${PORT}" \
DTYPE="${DTYPE:-bfloat16}" \
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}" \
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}" \
./serving/start_vllm.sh >"${LOG_PATH}" 2>&1 &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null || true; wait ${SERVER_PID} 2>/dev/null || true' EXIT

echo "server_pid=${SERVER_PID}"
echo "server_log=${LOG_PATH}"

READY=0
for _ in $(seq 1 600); do
  if curl -fsS "http://${HOST}:${PORT}/v1/models" >/tmp/qwen_models.${SLURM_JOB_ID}.json 2>/dev/null; then
    READY=1
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "vLLM server exited early" >&2
    tail -160 "${LOG_PATH}" >&2 || true
    exit 1
  fi
  sleep 2
done

if [[ "${READY}" != "1" ]]; then
  echo "vLLM server did not become ready" >&2
  tail -160 "${LOG_PATH}" >&2 || true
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
client = OpenAI(base_url=f"http://{host}:{port}/v1", api_key="EMPTY")
start = time.time()
response = client.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": "You are the local AI Composer director LLM."},
        {"role": "user", "content": "Return one concise sentence confirming Qwen vLLM is ready for Japanese anime OP planning."},
    ],
    max_tokens=64,
    temperature=0.0,
)
elapsed = time.time() - start
payload = {
    "status": "ready",
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.uname().nodename,
    "allocated_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "vllm_visible": os.environ["VLLM_VISIBLE"],
    "ace_visible": os.environ["ACE_VISIBLE"],
    "endpoint": f"http://{host}:{port}/v1",
    "model": model,
    "elapsed_sec": round(elapsed, 3),
    "response": response.choices[0].message.content,
    "usage": response.usage.model_dump() if response.usage else None,
    "server_log": os.environ.get("LOG_PATH"),
    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
}
for path in (os.environ["SMOKE_PATH"], os.environ["STATE_PATH"], os.environ["LATEST_PATH"]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
print(json.dumps(payload, ensure_ascii=False, indent=2))
'

echo "Qwen vLLM is ready; starting ACE-Step on ACE_VISIBLE=${ACE_VISIBLE}"
nvidia-smi

CUDA_VISIBLE_DEVICES="${ACE_VISIBLE}" .venv-compose/bin/python evaluation/probe_acestep_a100_bf16.py \
  --out-root "${ACE_ROOT}" \
  --checkpoints-dir ${MODEL_DIR}/acestep_checkpoints \
  --duration-sec 75 \
  --turbo-batch-size 4 \
  --turbo-guidance-scale 1.0 \
  --sft-inference-steps 32 \
  --sft-guidance-scale 3.5 \
  --lm-backend pt

.venv-llm/bin/python -c '
import json, os, time
host = os.environ.get("HOST", "127.0.0.1")
port = os.environ.get("PORT", "8000")
manifest_path = os.path.join(os.environ["ACE_ROOT"], "manifest.json")
manifest = json.load(open(manifest_path, encoding="utf-8")) if os.path.exists(manifest_path) else {}
payload = {
    "status": "ace_probe_done_vllm_still_alive",
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.uname().nodename,
    "endpoint": f"http://{host}:{port}/v1",
    "vllm_visible": os.environ["VLLM_VISIBLE"],
    "ace_visible": os.environ["ACE_VISIBLE"],
    "ace_manifest": manifest_path,
    "ace_summary": manifest.get("summary", {}),
    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
}
for path in (os.environ["ACE_DONE_PATH"], os.environ["STATE_PATH"], os.environ["LATEST_PATH"]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
print(json.dumps(payload, ensure_ascii=False, indent=2))
'

nvidia-smi
date '+ACE_DONE %Y-%m-%d %H:%M:%S %Z'

if [[ "${KEEPALIVE_AFTER_ACE}" == "1" ]]; then
  echo "Keeping Qwen vLLM alive until the Slurm job is cancelled or reaches its time limit."
  while kill -0 "${SERVER_PID}" 2>/dev/null; do
    sleep 60
  done
else
  echo "KEEPALIVE_AFTER_ACE=0; exiting after ACE probe."
fi
