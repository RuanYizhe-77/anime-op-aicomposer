# Environment-specific example scripts for a Slurm/A100 cluster; edit paths, partitions, and node names for your environment.
#!/usr/bin/env bash
#SBATCH -p <your-a100-partition>
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:3
#SBATCH -t 0-04:00
#SBATCH -J ai_composer
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err

set -euo pipefail

cd "${AICOMPOSER_ROOT:-$PWD}"
mkdir -p outputs/logs outputs/qwen_vllm_inference_node outputs/loops

export HF_HOME=${MODEL_DIR}/hf_cache
export HF_HUB_CACHE=${MODEL_DIR}/hf_cache/hub
export TRANSFORMERS_CACHE=${MODEL_DIR}/hf_cache/hub
export VLLM_CACHE_ROOT=${MODEL_DIR}/vllm_cache
export TORCH_HOME=${MODEL_DIR}/torch_cache
export ACESTEP_CHECKPOINTS_DIR=${MODEL_DIR}/acestep_checkpoints
export ACESTEP_DISABLE_TQDM=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=<repo>:<repo>/external/ACE-Step-1.5${PYTHONPATH:+:$PYTHONPATH}

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8010}"
MODEL="${SERVED_MODEL_NAME:-Qwen2.5-32B-Instruct}"
LOG_PATH="outputs/logs/qwen_vllm_audio_loop.${SLURM_JOB_ID}.log"
SMOKE_PATH="outputs/qwen_vllm_inference_node/loop_smoke.${SLURM_JOB_ID}.json"
STATE_PATH="outputs/qwen_vllm_inference_node/loop_state.${SLURM_JOB_ID}.json"
LATEST_PATH="outputs/qwen_vllm_inference_node/latest.json"
LOOP_DONE_PATH="outputs/loops/LOOP_DONE.${SLURM_JOB_ID}.json"
KEEPALIVE_AFTER_LOOP="${KEEPALIVE_AFTER_LOOP:-1}"
export HOST PORT SERVED_MODEL_NAME="${MODEL}" SMOKE_PATH STATE_PATH LATEST_PATH LOOP_DONE_PATH KEEPALIVE_AFTER_LOOP LOG_PATH

IFS=',' read -r -a ALLOCATED_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2}"
SAFE_GPUS=()
SKIPPED_GPUS=()
for gpu in "${ALLOCATED_GPUS[@]}"; do
  ecc_count="$(nvidia-smi --id="${gpu}" --query-gpu=ecc.errors.uncorrected.volatile.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
  if [[ -n "${ecc_count}" && "${ecc_count}" != "0" && "${ecc_count}" != "[NotSupported]" ]]; then
    SKIPPED_GPUS+=("${gpu}:volatile_ecc=${ecc_count}")
  else
    SAFE_GPUS+=("${gpu}")
  fi
done
if [[ "${#SAFE_GPUS[@]}" -lt 1 ]]; then
  echo "No safe Slurm-granted GPUs after ECC filter; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}; skipped=${SKIPPED_GPUS[*]:-none}" >&2
  exit 2
fi
GPU_COUNT="${#SAFE_GPUS[@]}"
if [[ "${GPU_COUNT}" -ge 1 ]]; then
  if [[ "${GPU_COUNT}" -ge 3 ]]; then
    DEFAULT_VLLM_GPU_COUNT=2
  else
    DEFAULT_VLLM_GPU_COUNT=1
  fi
  VLLM_GPU_COUNT="${VLLM_GPU_COUNT:-${DEFAULT_VLLM_GPU_COUNT}}"
  if (( VLLM_GPU_COUNT < 1 || VLLM_GPU_COUNT > GPU_COUNT )); then
    echo "Invalid VLLM_GPU_COUNT=${VLLM_GPU_COUNT} for safe GPUs=${SAFE_GPUS[*]} from CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}; skipped=${SKIPPED_GPUS[*]:-none}" >&2
    exit 2
  fi
  VLLM_GPU_SLICE=("${SAFE_GPUS[@]:0:${VLLM_GPU_COUNT}}")
  VLLM_VISIBLE="$(IFS=,; echo "${VLLM_GPU_SLICE[*]}")"
  if (( GPU_COUNT > VLLM_GPU_COUNT )); then
    ACE_VISIBLE="${SAFE_GPUS[${VLLM_GPU_COUNT}]}"
  else
    ACE_VISIBLE="${SAFE_GPUS[$((VLLM_GPU_COUNT - 1))]}"
  fi
  DEFAULT_TP_SIZE="${VLLM_GPU_COUNT}"
else
  echo "Need at least 1 Slurm-granted visible GPU, got CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" >&2
  exit 2
fi
if [[ -n "${VLLM_VISIBLE_OVERRIDE:-}" ]]; then
  VLLM_VISIBLE="${VLLM_VISIBLE_OVERRIDE}"
fi
if [[ -n "${ACE_VISIBLE_OVERRIDE:-}" ]]; then
  ACE_VISIBLE="${ACE_VISIBLE_OVERRIDE}"
fi
export VLLM_VISIBLE ACE_VISIBLE VLLM_GPU_COUNT
export TP_SIZE="${TP_SIZE:-${DEFAULT_TP_SIZE}}"

echo "JOBID=${SLURM_JOB_ID:-}"
echo "NODELIST=${SLURM_JOB_NODELIST:-}"
echo "HOST=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "SAFE_GPUS=$(IFS=,; echo "${SAFE_GPUS[*]}")"
echo "SKIPPED_GPUS=${SKIPPED_GPUS[*]:-none}"
echo "VLLM_VISIBLE=${VLLM_VISIBLE}"
echo "VLLM_GPU_COUNT=${VLLM_GPU_COUNT}"
echo "ACE_VISIBLE=${ACE_VISIBLE}"
echo "ACE_MODEL_VARIANT=${ACE_MODEL_VARIANT:-turbo}"
echo "ACE_THINKING=${ACE_THINKING:-0}"
echo "ACE_LM_MODEL_PATH=${ACE_LM_MODEL_PATH:-}"
date '+START %Y-%m-%d %H:%M:%S %Z'
nvidia-smi

.venv-llm/bin/python -c '
import json, os, time
host = os.environ.get("HOST", "127.0.0.1")
port = os.environ.get("PORT", "8000")
payload = {
    "status": "starting_loop_node",
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.uname().nodename,
    "allocated_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "vllm_visible": os.environ["VLLM_VISIBLE"],
    "vllm_gpu_count": os.environ.get("VLLM_GPU_COUNT"),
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
TP_SIZE="${TP_SIZE}" \
PP_SIZE="${PP_SIZE:-1}" \
HOST="${HOST}" \
PORT="${PORT}" \
DTYPE="${DTYPE:-bfloat16}" \
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}" \
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}" \
./serving/start_vllm.sh >"${LOG_PATH}" 2>&1 &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null || true; wait ${SERVER_PID} 2>/dev/null || true' EXIT

echo "server_pid=${SERVER_PID}"
echo "server_log=${LOG_PATH}"

READY=0
for _ in $(seq 1 600); do
  if curl -fsS "http://${HOST}:${PORT}/v1/models" >/tmp/qwen_loop_models.${SLURM_JOB_ID}.json 2>/dev/null; then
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
import json, os, time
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
        {"role": "user", "content": "Return one concise sentence confirming Qwen vLLM is ready for the ACE-Step audio loop."},
    ],
    max_tokens=64,
    temperature=0.0,
)
payload = {
    "status": "ready_loop_node",
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.uname().nodename,
    "endpoint": f"http://{host}:{port}/v1",
    "model": model,
    "vllm_gpu_count": os.environ.get("VLLM_GPU_COUNT"),
    "elapsed_sec": round(time.time() - start, 3),
    "response": response.choices[0].message.content,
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

echo "Qwen vLLM is ready; starting ACE-Step audio loop on ACE_VISIBLE=${ACE_VISIBLE}"
nvidia-smi

LOOP_BRIEFS="${LOOP_BRIEFS:-data/briefs/steel_roar.json data/briefs/sunlit_cat.json data/briefs/night_fog_detective.json}"
BRIEF_ARGS=()
for BRIEF_PATH in ${LOOP_BRIEFS}; do
  BRIEF_ARGS+=(--brief "${BRIEF_PATH}")
done
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/loops}"
LOOP_SEED="${LOOP_SEED:-20260602}"
LOOP_SEEDS="${LOOP_SEEDS:-${LOOP_SEED}}"
LOOP_ROUNDS="${LOOP_ROUNDS:-3}"
LOOP_BATCH_SIZE="${LOOP_BATCH_SIZE:-4}"
LOOP_DURATION_SEC="${LOOP_DURATION_SEC:-75}"
SUBJECTIVE_ROUTE="${SUBJECTIVE_ROUTE:-a1}"
ACE_LYRIC_STYLE="${ACE_LYRIC_STYLE:-text_verbatim}"
ACE_MODEL_VARIANT="${ACE_MODEL_VARIANT:-turbo}"
ACE_THINKING="${ACE_THINKING:-0}"
ACE_LM_MODEL_PATH="${ACE_LM_MODEL_PATH:-}"
ACE_USE_COT_METAS="${ACE_USE_COT_METAS:-0}"
ACE_USE_COT_CAPTION="${ACE_USE_COT_CAPTION:-0}"
ACE_USE_COT_LANGUAGE="${ACE_USE_COT_LANGUAGE:-0}"
EXPORT_LYRIC_AUDIT="${EXPORT_LYRIC_AUDIT:-1}"
LYRIC_AUDIT_OUTPUT_ROOT="${LYRIC_AUDIT_OUTPUT_ROOT:-outputs/lyric_alignment_audit}"

LYRIC_ALIGNMENT_ARGS=()
if [[ "${LYRIC_ALIGNMENT:-0}" == "1" ]]; then
  LYRIC_ALIGNMENT_ARGS=(
    --lyric-alignment
    --demucs-device cuda
    --whisper-device cuda
    --whisper-compute-type "${WHISPER_COMPUTE_TYPE:-float16}"
  )
fi

ACE_THINKING_ARGS=()
if [[ "${ACE_THINKING}" == "1" ]]; then
  ACE_THINKING_ARGS=(--ace-thinking)
  if [[ -n "${ACE_LM_MODEL_PATH}" ]]; then
    ACE_THINKING_ARGS+=(--ace-lm-model-path "${ACE_LM_MODEL_PATH}")
  fi
  if [[ "${ACE_USE_COT_METAS}" == "1" ]]; then
    ACE_THINKING_ARGS+=(--ace-use-cot-metas)
  fi
  if [[ "${ACE_USE_COT_CAPTION}" == "1" ]]; then
    ACE_THINKING_ARGS+=(--ace-use-cot-caption)
  fi
  if [[ "${ACE_USE_COT_LANGUAGE}" == "1" ]]; then
    ACE_THINKING_ARGS+=(--ace-use-cot-language)
  fi
fi

run_audio_loop_once() {
  local seed="$1"
  CUDA_VISIBLE_DEVICES="${ACE_VISIBLE}" .venv-compose/bin/python evaluation/run_acestep_audio_loop.py \
    "${BRIEF_ARGS[@]}" \
    --output-root "${OUTPUT_ROOT}" \
    --seed "${seed}" \
    --rounds "${LOOP_ROUNDS}" \
    --batch-size "${LOOP_BATCH_SIZE}" \
    --duration-sec "${LOOP_DURATION_SEC}" \
    --endpoint "http://${HOST}:${PORT}/v1" \
    --director-model "${MODEL}" \
    --subjective-route "${SUBJECTIVE_ROUTE}" \
    --ace-lyric-style "${ACE_LYRIC_STYLE}" \
    --ace-model-variant "${ACE_MODEL_VARIANT}" \
    --inspiration-mutation \
    "${ACE_THINKING_ARGS[@]}" \
    "${LYRIC_ALIGNMENT_ARGS[@]}"
}

export_lyric_audit_once() {
  local seed="$1"
  if [[ "${EXPORT_LYRIC_AUDIT}" != "1" ]]; then
    return 0
  fi
  local manifest_path="${OUTPUT_ROOT}/manifest.json"
  if [[ ! -f "${manifest_path}" ]]; then
    echo "Lyric audit export skipped: missing ${manifest_path}" >&2
    return 0
  fi
  local run_roots=()
  mapfile -t run_roots < <(
    MANIFEST_PATH="${manifest_path}" .venv-compose/bin/python -c '
import json, os
manifest = json.load(open(os.environ["MANIFEST_PATH"], encoding="utf-8"))
for summary in manifest.get("summaries", []):
    run_dir = summary.get("run_dir")
    if run_dir:
        print(run_dir)
'
  )
  if [[ "${#run_roots[@]}" -eq 0 ]]; then
    echo "Lyric audit export skipped: no run_dir entries in ${manifest_path}" >&2
    return 0
  fi
  local label="job${SLURM_JOB_ID:-nojob}_seed${seed}_$(date +%Y%m%d_%H%M%S)_option_lyric_audit"
  local audit_args=(--output-root "${LYRIC_AUDIT_OUTPUT_ROOT}" --label "${label}")
  local run_root
  for run_root in "${run_roots[@]}"; do
    audit_args+=(--run-root "${run_root}")
  done
  echo "Exporting per-candidate lyric audit: ${LYRIC_AUDIT_OUTPUT_ROOT}/${label}"
  .venv-compose/bin/python evaluation/export_lyric_alignment_audit.py "${audit_args[@]}" || {
    echo "Lyric audit export failed for seed ${seed}; continuing because loop evidence JSON/WAV already exists." >&2
    return 0
  }
}

run_audio_loop() {
  local seed
  for seed in ${LOOP_SEEDS}; do
    echo "Running ACE-Step audio loop with LOOP_SEED=${seed}"
    run_audio_loop_once "${seed}"
    export_lyric_audit_once "${seed}"
  done
}

if ! run_audio_loop; then
  echo "ACE audio loop failed. Restarting resident Qwen vLLM once, then retrying loop." >&2
  if [[ "${RESTART_VLLM_ON_LOOP_FAILURE:-1}" != "1" ]]; then
    exit 1
  fi
  kill "${SERVER_PID}" 2>/dev/null || true
  wait "${SERVER_PID}" 2>/dev/null || true
  LOG_PATH="outputs/logs/qwen_vllm_audio_loop.${SLURM_JOB_ID}.retry.log"
  export LOG_PATH
  CUDA_VISIBLE_DEVICES="${VLLM_VISIBLE}" \
  TP_SIZE="${TP_SIZE}" \
  PP_SIZE="${PP_SIZE:-1}" \
  HOST="${HOST}" \
  PORT="${PORT}" \
  DTYPE="${DTYPE:-bfloat16}" \
  GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}" \
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}" \
  ./serving/start_vllm.sh >"${LOG_PATH}" 2>&1 &
  SERVER_PID=$!
  echo "retry_server_pid=${SERVER_PID}"
  echo "retry_server_log=${LOG_PATH}"
  READY=0
  for _ in $(seq 1 600); do
    if curl -fsS "http://${HOST}:${PORT}/v1/models" >/tmp/qwen_loop_models_retry.${SLURM_JOB_ID}.json 2>/dev/null; then
      READY=1
      break
    fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "retry vLLM server exited early" >&2
      tail -160 "${LOG_PATH}" >&2 || true
      exit 1
    fi
    sleep 2
  done
  if [[ "${READY}" != "1" ]]; then
    echo "retry vLLM server did not become ready" >&2
    tail -160 "${LOG_PATH}" >&2 || true
    exit 1
  fi
  echo "retry Qwen vLLM is ready; rerunning ACE-Step audio loop."
  run_audio_loop
fi

.venv-llm/bin/python -c '
import json, os, time
manifest_path = os.environ.get("OUTPUT_ROOT", "outputs/loops") + "/manifest.json"
manifest = json.load(open(manifest_path, encoding="utf-8")) if os.path.exists(manifest_path) else {}
host = os.environ.get("HOST", "127.0.0.1")
port = os.environ.get("PORT", "8010")
keepalive = os.environ.get("KEEPALIVE_AFTER_LOOP", "1") == "1"
payload = {
    "status": "ace_audio_loop_done_vllm_keepalive" if keepalive else "ace_audio_loop_done_exiting",
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.uname().nodename,
    "endpoint": f"http://{host}:{port}/v1",
    "vllm_visible": os.environ["VLLM_VISIBLE"],
    "vllm_gpu_count": os.environ.get("VLLM_GPU_COUNT"),
    "ace_visible": os.environ["ACE_VISIBLE"],
    "keepalive_after_loop": keepalive,
    "manifest": manifest_path,
    "summary_count": len(manifest.get("summaries", [])),
    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
}
for path in (os.environ["LOOP_DONE_PATH"], os.environ["STATE_PATH"], os.environ["LATEST_PATH"]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
print(json.dumps(payload, ensure_ascii=False, indent=2))
'

nvidia-smi
date '+LOOP_DONE %Y-%m-%d %H:%M:%S %Z'

if [[ "${KEEPALIVE_AFTER_LOOP}" == "1" ]]; then
  echo "Keeping Qwen vLLM alive until the Slurm job is cancelled or reaches its time limit."
  while kill -0 "${SERVER_PID}" 2>/dev/null; do
    sleep 60
  done
else
  echo "KEEPALIVE_AFTER_LOOP=0; exiting after loop."
fi
