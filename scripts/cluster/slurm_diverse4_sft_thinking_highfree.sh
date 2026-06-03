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

export PORT="${PORT:-8064}"
export KEEPALIVE_AFTER_LOOP="${KEEPALIVE_AFTER_LOOP:-0}"
export LOOP_BRIEFS="${LOOP_BRIEFS:-data/briefs/sunlit_cat.json data/briefs/night_fog_detective.json data/briefs/letters_in_april.json data/briefs/second_wind_club.json}"
export LOOP_SEEDS="${LOOP_SEEDS:-20260731 20260732}"
export LOOP_ROUNDS="${LOOP_ROUNDS:-8}"
export LOOP_BATCH_SIZE="${LOOP_BATCH_SIZE:-1}"
export LOOP_DURATION_SEC="${LOOP_DURATION_SEC:-75}"
export LYRIC_ALIGNMENT="${LYRIC_ALIGNMENT:-1}"
export ACE_LYRIC_STYLE="${ACE_LYRIC_STYLE:-text_verbatim}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/loops_highfree_batch/diverse4_sft_thinking_20260603}"
export EXPORT_LYRIC_AUDIT="${EXPORT_LYRIC_AUDIT:-1}"
export LYRIC_AUDIT_OUTPUT_ROOT="${LYRIC_AUDIT_OUTPUT_ROOT:-outputs/lyric_alignment_audit_highfree_batch/diverse4_sft_thinking_20260603}"

export ACE_MODEL_VARIANT="${ACE_MODEL_VARIANT:-sft}"
export ACE_THINKING="${ACE_THINKING:-1}"
export ACE_LM_MODEL_PATH="${ACE_LM_MODEL_PATH:-acestep-5Hz-lm-1.7B}"

export ACE_USE_COT_METAS="${ACE_USE_COT_METAS:-0}"
export ACE_USE_COT_CAPTION="${ACE_USE_COT_CAPTION:-0}"
export ACE_USE_COT_LANGUAGE="${ACE_USE_COT_LANGUAGE:-0}"

exec bash evaluation/slurm_qwen_vllm_plus_acestep_loop.sh
