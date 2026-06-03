# Environment-specific example scripts for a Slurm/A100 cluster; edit paths, partitions, and node names for your environment.
#!/usr/bin/env bash
set -euo pipefail

# Submit the next strict lyric-gated long loop. This script only submits the
# Slurm job; compute still runs inside evaluation/slurm_qwen_vllm_plus_acestep_loop.sh.

cd "${AICOMPOSER_ROOT:-$PWD}"

export LOOP_BRIEFS="${LOOP_BRIEFS:-data/briefs/swarm_tide.json data/briefs/sunlit_cat.json data/briefs/night_fog_detective.json data/briefs/steel_roar.json}"
export LOOP_SEED="${LOOP_SEED:-20260607}"
export LOOP_ROUNDS="${LOOP_ROUNDS:-8}"
export LOOP_BATCH_SIZE="${LOOP_BATCH_SIZE:-4}"
export LOOP_DURATION_SEC="${LOOP_DURATION_SEC:-75}"
export LYRIC_ALIGNMENT="${LYRIC_ALIGNMENT:-1}"
export ACE_LYRIC_STYLE="${ACE_LYRIC_STYLE:-text_verbatim}"
export PORT="${PORT:-8026}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/loops}"

echo "Submitting strict4_long with:"
echo "  LOOP_BRIEFS=${LOOP_BRIEFS}"
echo "  LOOP_SEED=${LOOP_SEED}"
echo "  LOOP_ROUNDS=${LOOP_ROUNDS}"
echo "  LOOP_BATCH_SIZE=${LOOP_BATCH_SIZE}"
echo "  ACE_LYRIC_STYLE=${ACE_LYRIC_STYLE}"
echo "  PORT=${PORT}"

sbatch --export=ALL -J strict4_long evaluation/slurm_qwen_vllm_plus_acestep_loop.sh
