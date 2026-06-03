# Environment-specific example scripts for a Slurm/A100 cluster; edit paths, partitions, and node names for your environment.
#!/usr/bin/env bash
#SBATCH -p <your-a100-partition>
#SBATCH -G 1
#SBATCH -t 0-04:00
#SBATCH -J ai_composer
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err

set -euo pipefail

cd "${AICOMPOSER_ROOT:-$PWD}"
OUT_ROOT="${OUT_ROOT:-outputs/acestep_lyric_match_probe}"
mkdir -p outputs/logs "${OUT_ROOT}"

export HF_HOME=${MODEL_DIR}/hf_cache
export HF_HUB_CACHE=${MODEL_DIR}/hf_cache/hub
export TRANSFORMERS_CACHE=${MODEL_DIR}/hf_cache/hub
export ACESTEP_CHECKPOINTS_DIR=${MODEL_DIR}/acestep_checkpoints
export ACESTEP_DISABLE_TQDM=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=<repo>:<repo>/external/ACE-Step-1.5${PYTHONPATH:+:$PYTHONPATH}

echo "JOBID=${SLURM_JOB_ID:-}"
echo "NODELIST=${SLURM_JOB_NODELIST:-}"
echo "HOST=$(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "OUT_ROOT=${OUT_ROOT}"
date '+START %Y-%m-%d %H:%M:%S %Z'
nvidia-smi

.venv-compose/bin/python evaluation/probe_acestep_lyric_matching.py \
  --out-root "${OUT_ROOT}" \
  --checkpoints-dir ${MODEL_DIR}/acestep_checkpoints \
  --duration-sec 75 \
  --seed 20260620 \
  --turbo-batch-size 2 \
  --sft-inference-steps 32 \
  --sft-guidance-scale 3.5 \
  --lm-backend pt

date '+END %Y-%m-%d %H:%M:%S %Z'
