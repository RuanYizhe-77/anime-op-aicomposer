# Environment-specific example scripts for a Slurm/A100 cluster; edit paths, partitions, and node names for your environment.
#!/usr/bin/env bash
#SBATCH -p <your-a100-partition>
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:2
#SBATCH -t 0-01:00
#SBATCH -J ai_composer
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err

set -euo pipefail

cd "${AICOMPOSER_ROOT:-$PWD}"
mkdir -p outputs/logs outputs/plan_smoke

export HF_HOME=${MODEL_DIR}/hf_cache
export HF_HUB_CACHE=${MODEL_DIR}/hf_cache/hub
export TRANSFORMERS_CACHE=${MODEL_DIR}/hf_cache/hub
export VLLM_CACHE_ROOT=${MODEL_DIR}/vllm_cache
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=<repo>${PYTHONPATH:+:$PYTHONPATH}

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8041}"
MODEL="${SERVED_MODEL_NAME:-Qwen2.5-32B-Instruct}"
OUT_DIR="outputs/plan_smoke/showcase_no_keyscenes_${SLURM_JOB_ID}"
LOG_PATH="outputs/logs/qwen_plan_nokey_server.${SLURM_JOB_ID}.log"
TMP_BRIEF="${OUT_DIR}/swarm_tide.no_key_scenes.json"
PLAN_JSON="${OUT_DIR}/step2_llm_plan.json"
RAW_JSON="${OUT_DIR}/step2_llm_plan.raw.json"
SUMMARY_JSON="${OUT_DIR}/summary.json"
export HOST PORT SERVED_MODEL_NAME="${MODEL}" OUT_DIR TMP_BRIEF PLAN_JSON RAW_JSON SUMMARY_JSON LOG_PATH

mkdir -p "${OUT_DIR}"

echo "JOBID=${SLURM_JOB_ID:-}"
echo "NODELIST=${SLURM_JOB_NODELIST:-}"
echo "HOST=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
date '+START %Y-%m-%d %H:%M:%S %Z'
nvidia-smi

.venv-compose/bin/python -c '
import json
import os
from pathlib import Path

src = Path("data/briefs/swarm_tide.json")
dst = Path(os.environ["TMP_BRIEF"])
raw = json.loads(src.read_text(encoding="utf-8"))
raw.pop("key_scenes_jp", None)
dst.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"tmp_brief": str(dst), "has_key_scenes_jp": "key_scenes_jp" in raw}, ensure_ascii=False))
'

TP_SIZE="${TP_SIZE:-2}" \
PP_SIZE="${PP_SIZE:-1}" \
HOST="${HOST}" \
PORT="${PORT}" \
DTYPE="${DTYPE:-bfloat16}" \
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.86}" \
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}" \
./serving/start_vllm.sh >"${LOG_PATH}" 2>&1 &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null || true; wait ${SERVER_PID} 2>/dev/null || true' EXIT

echo "server_pid=${SERVER_PID}"
echo "server_log=${LOG_PATH}"

READY=0
for _ in $(seq 1 360); do
  if curl -fsS "http://${HOST}:${PORT}/v1/models" >/tmp/qwen_plan_nokey_models.${SLURM_JOB_ID}.json 2>/dev/null; then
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

.venv-compose/bin/python compose/plan.py \
  --brief "${TMP_BRIEF}" \
  --out "${PLAN_JSON}" \
  --raw-out "${RAW_JSON}" \
  --endpoint "http://${HOST}:${PORT}/v1" \
  --model "${MODEL}" \
  --max-tokens "${PLANNER_MAX_TOKENS:-850}" \
  --include-lyrics

.venv-compose/bin/python -c '
import json
import os
from pathlib import Path

plan = json.loads(Path(os.environ["PLAN_JSON"]).read_text(encoding="utf-8"))
lyrics = plan.get("lyrics", [])
summary = {
    "status": "ok",
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.uname().nodename,
    "tmp_brief": os.environ["TMP_BRIEF"],
    "plan_json": os.environ["PLAN_JSON"],
    "raw_json": os.environ["RAW_JSON"],
    "has_key_scenes_in_tmp_brief": False,
    "derived_from_stage_plan": plan.get("derived_from_stage_plan"),
    "mode": plan.get("mode"),
    "tempo_range": plan.get("tempo_range"),
    "arc_arousal": [seg.get("arousal") for seg in plan.get("arc", [])],
    "section_labels": [seg.get("label") for seg in plan.get("arc", [])],
    "lyrics_count": len(lyrics),
    "lyrics_text": [line.get("text_japanese", "") for line in lyrics],
    "lyrics_mentions_stock_key_scene_terms": any(("夜明け" in line.get("text_japanese", "") or "光が群れ" in line.get("text_japanese", "")) for line in lyrics),
}
Path(os.environ["SUMMARY_JSON"]).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
'

nvidia-smi
date '+END %Y-%m-%d %H:%M:%S %Z'
