# Environment-specific example scripts for a Slurm/A100 cluster; edit paths, partitions, and node names for your environment.
#!/usr/bin/env bash
#SBATCH -p <your-a100-partition>
#SBATCH -G 1
#SBATCH -t 0-12:00
#SBATCH -J ai_composer
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err

set -euo pipefail

cd "${AICOMPOSER_ROOT:-$PWD}"
mkdir -p outputs/logs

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
date '+START %Y-%m-%d %H:%M:%S %Z'
nvidia-smi

.venv-compose/bin/python evaluation/probe_acestep_a100_bf16.py \
  --out-root outputs/acestep_a100_bf16_probe \
  --checkpoints-dir ${MODEL_DIR}/acestep_checkpoints \
  --duration-sec 75 \
  --turbo-batch-size 4 \
  --turbo-guidance-scale 1.0 \
  --sft-inference-steps 32 \
  --sft-guidance-scale 3.5 \
  --lm-backend pt

date '+END %Y-%m-%d %H:%M:%S %Z'
