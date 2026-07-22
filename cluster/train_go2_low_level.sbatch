#!/usr/bin/env bash
#SBATCH --job-name=go2-low-level
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/scratch/lj2634/Isaac-Go2-Low-Level-RL}"
ISAACLAB_PYTHON="${ISAACLAB_PYTHON:-/scratch/lj2634/envs/isaaclab232_v2/bin/python}"
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERATIONS="${MAX_ITERATIONS:-1500}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda:0}"
TASK="${TASK:-Isaac-Go2-Low-Level-Flat-v0}"

cd "${PROJECT_DIR}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_DIR}/source/isaac_go2_low_level_rl:${PYTHONPATH:-}"

echo "PROJECT_DIR=${PROJECT_DIR}"
echo "ISAACLAB_PYTHON=${ISAACLAB_PYTHON}"
echo "TASK=${TASK}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "MAX_ITERATIONS=${MAX_ITERATIONS}"
echo "SEED=${SEED}"
echo "DEVICE=${DEVICE}"
nvidia-smi

srun "${ISAACLAB_PYTHON}" scripts/rsl_rl/train.py \
  --task "${TASK}" \
  --headless \
  --num_envs "${NUM_ENVS}" \
  --max_iterations "${MAX_ITERATIONS}" \
  --seed "${SEED}" \
  --device "${DEVICE}"
