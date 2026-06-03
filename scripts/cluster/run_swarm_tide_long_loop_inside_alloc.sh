# Environment-specific example scripts for a Slurm/A100 cluster; edit paths, partitions, and node names for your environment.
#!/usr/bin/env bash
set -euo pipefail

cd "${AICOMPOSER_ROOT:-$PWD}"
mkdir -p outputs/logs outputs/loops

export HF_HOME=${MODEL_DIR}/hf_cache
export HF_HUB_CACHE=${MODEL_DIR}/hf_cache/hub
export TRANSFORMERS_CACHE=${MODEL_DIR}/hf_cache/hub
export TORCH_HOME=${MODEL_DIR}/torch_cache
export ACESTEP_CHECKPOINTS_DIR=${MODEL_DIR}/acestep_checkpoints
export ACESTEP_DISABLE_TQDM=1
export TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/aicomposer_matplotlib}"
export PYTHONPATH=<repo>:<repo>/external/ACE-Step-1.5${PYTHONPATH:+:$PYTHONPATH}

BRIEF="${BRIEF:-data/briefs/swarm_tide.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/loops}"
LOOP_SEED="${LOOP_SEED:-20260603}"
LOOP_ROUNDS="${LOOP_ROUNDS:-8}"
LOOP_BATCH_SIZE="${LOOP_BATCH_SIZE:-4}"
LOOP_DURATION_SEC="${LOOP_DURATION_SEC:-75}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8023}"
MODEL="${SERVED_MODEL_NAME:-Qwen2.5-32B-Instruct}"
ACE_VISIBLE="${ACE_VISIBLE:-2}"
SUBJECTIVE_ROUTE="${SUBJECTIVE_ROUTE:-a1}"
ACE_LYRIC_STYLE="${ACE_LYRIC_STYLE:-text_verbatim}"
WHISPER_COMPUTE_TYPE="${WHISPER_COMPUTE_TYPE:-float16}"

date '+EXTENDED_LOOP_START %Y-%m-%d %H:%M:%S %Z'
echo "JOBID=${SLURM_JOB_ID:-}"
echo "NODE=$(hostname)"
echo "BRIEF=${BRIEF}"
echo "OUTPUT_ROOT=${OUTPUT_ROOT}"
echo "LOOP_SEED=${LOOP_SEED}"
echo "LOOP_ROUNDS=${LOOP_ROUNDS}"
echo "LOOP_BATCH_SIZE=${LOOP_BATCH_SIZE}"
echo "LOOP_DURATION_SEC=${LOOP_DURATION_SEC}"
echo "ENDPOINT=http://${HOST}:${PORT}/v1"
echo "MODEL=${MODEL}"
echo "ACE_VISIBLE=${ACE_VISIBLE}"

CUDA_VISIBLE_DEVICES="${ACE_VISIBLE}" .venv-compose/bin/python evaluation/run_acestep_audio_loop.py \
  --brief "${BRIEF}" \
  --output-root "${OUTPUT_ROOT}" \
  --seed "${LOOP_SEED}" \
  --rounds "${LOOP_ROUNDS}" \
  --batch-size "${LOOP_BATCH_SIZE}" \
  --duration-sec "${LOOP_DURATION_SEC}" \
  --endpoint "http://${HOST}:${PORT}/v1" \
  --director-model "${MODEL}" \
  --subjective-route "${SUBJECTIVE_ROUTE}" \
  --ace-lyric-style "${ACE_LYRIC_STYLE}" \
  --inspiration-mutation \
  --lyric-alignment \
  --demucs-device cuda \
  --whisper-device cuda \
  --whisper-compute-type "${WHISPER_COMPUTE_TYPE}"

date '+EXTENDED_LOOP_DONE %Y-%m-%d %H:%M:%S %Z'
