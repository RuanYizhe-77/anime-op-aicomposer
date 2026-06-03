# Environment-specific example scripts for a Slurm/A100 cluster; edit paths, partitions, and node names for your environment.
#!/usr/bin/env bash
#SBATCH -p <your-a100-partition>
#SBATCH -G 1
#SBATCH -t 0-01:30
#SBATCH -J ai_composer
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err

set -euo pipefail

cd "${AICOMPOSER_ROOT:-$PWD}"
mkdir -p outputs/logs

export HF_HOME=${MODEL_DIR}/hf_cache
export HF_HUB_CACHE=${MODEL_DIR}/hf_cache/hub
export TRANSFORMERS_CACHE=${MODEL_DIR}/hf_cache/hub
export TORCH_HOME=${MODEL_DIR}/torch_cache
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=<repo>:<repo>/external/ACE-Step-1.5${PYTHONPATH:+:$PYTHONPATH}

WAV_PATH="${WAV_PATH:-outputs/acestep_audio_loop/sunlit_cat_20260602_121401_seed20260602/final/candidate.wav}"
PLAN_PATH="${PLAN_PATH:-outputs/acestep_audio_loop/sunlit_cat_20260602_121401_seed20260602/plan.json}"
OUT_DIR="${OUT_DIR:-outputs/lyric_alignment_validation/${SLURM_JOB_ID:-manual}}"
WHISPER_COMPUTE_TYPE="${WHISPER_COMPUTE_TYPE:-float16}"

echo "JOBID=${SLURM_JOB_ID:-}"
echo "HOST=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "WAV_PATH=${WAV_PATH}"
echo "PLAN_PATH=${PLAN_PATH}"
echo "OUT_DIR=${OUT_DIR}"
date '+START %Y-%m-%d %H:%M:%S %Z'
nvidia-smi

.venv-compose/bin/python evaluation/validate_lyric_alignment_chain.py \
  --wav "${WAV_PATH}" \
  --plan "${PLAN_PATH}" \
  --out "${OUT_DIR}" \
  --demucs-device cuda \
  --whisper-device cuda \
  --whisper-compute-type "${WHISPER_COMPUTE_TYPE}"

date '+DONE %Y-%m-%d %H:%M:%S %Z'
