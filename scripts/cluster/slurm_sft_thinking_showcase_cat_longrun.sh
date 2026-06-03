# Environment-specific example scripts for a Slurm/A100 cluster; edit paths, partitions, and node names for your environment.
#!/usr/bin/env bash
#SBATCH -p <your-a100-partition>
#SBATCH --gres=gpu:nvidia_a100-sxm4-40gb:4
#SBATCH -t 0-12:00
#SBATCH -J ai_composer
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err

set -euo pipefail

cd "${AICOMPOSER_ROOT:-$PWD}"

export PORT="${PORT:-8032}"
export KEEPALIVE_AFTER_LOOP="${KEEPALIVE_AFTER_LOOP:-0}"
export LOOP_BRIEFS="${LOOP_BRIEFS:-data/briefs/swarm_tide.json data/briefs/sunlit_cat.json}"
export LOOP_SEEDS="${LOOP_SEEDS:-20260631 20260632}"
export LOOP_ROUNDS="${LOOP_ROUNDS:-8}"
export LOOP_BATCH_SIZE="${LOOP_BATCH_SIZE:-1}"
export LOOP_DURATION_SEC="${LOOP_DURATION_SEC:-75}"
export LYRIC_ALIGNMENT="${LYRIC_ALIGNMENT:-1}"
export ACE_LYRIC_STYLE="${ACE_LYRIC_STYLE:-text_verbatim}"
export EXPORT_LYRIC_AUDIT="${EXPORT_LYRIC_AUDIT:-1}"
export LYRIC_AUDIT_OUTPUT_ROOT="${LYRIC_AUDIT_OUTPUT_ROOT:-outputs/lyric_alignment_audit}"

# SFT+thinking comparison requested by the author. SFT uses the official
# default 50 inference steps in evaluation/run_acestep_audio_loop.py.
export ACE_MODEL_VARIANT="${ACE_MODEL_VARIANT:-sft}"
export ACE_THINKING="${ACE_THINKING:-1}"
export ACE_LM_MODEL_PATH="${ACE_LM_MODEL_PATH:-acestep-5Hz-lm-1.7B}"

# Keep Qwen-authored caption/lyrics stable for this comparison; the ACE
# thinking path can still use the LM-DiT inference route without CoT rewrites.
export ACE_USE_COT_METAS="${ACE_USE_COT_METAS:-0}"
export ACE_USE_COT_CAPTION="${ACE_USE_COT_CAPTION:-0}"
export ACE_USE_COT_LANGUAGE="${ACE_USE_COT_LANGUAGE:-0}"

exec bash evaluation/slurm_qwen_vllm_plus_acestep_loop.sh
