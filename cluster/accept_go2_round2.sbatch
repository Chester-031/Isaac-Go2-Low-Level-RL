#!/usr/bin/env bash
#SBATCH --job-name=go2-r2-accept
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00

set -Eeuo pipefail

PROJECT_DIR="/scratch/lj2634/Isaac-Go2-Low-Level-RL"
ISAACLAB_ROOT="/scratch/lj2634/IsaacLab_232_src_37ddf62"
ENV_ROOT="/scratch/lj2634/envs/isaaclab232_v2"
GLU_ROOT="/scratch/lj2634/vendor/libglu-9.0.0"

PY="${ENV_ROOT}/bin/python"
PLAY_SCRIPT="${PROJECT_DIR}/scripts/rsl_rl/play_go2_round2_acceptance.py"

TASK="${TASK:-Isaac-Go2-Low-Level-Round2-v0}"
CHECKPOINT="${CHECKPOINT:?CHECKPOINT is required}"
RESULT_DIR="${RESULT_DIR:?RESULT_DIR is required}"
SEGMENT_STEPS="${SEGMENT_STEPS:-50}"
RENDER_EVERY="${RENDER_EVERY:-2}"
SEED="${SEED:-43}"

mkdir -p "${RESULT_DIR}"

test -x "${PY}"
test -f "${PLAY_SCRIPT}"
test -f "${CHECKPOINT}"
test -e "${GLU_ROOT}/lib/libGLU.so.1"

RUNTIME_ROOT="/scratch/lj2634/job_runtime/${SLURM_JOB_ID}_go2_round2_acceptance"

mkdir -p \
    "${RUNTIME_ROOT}/home" \
    "${RUNTIME_ROOT}/tmp" \
    "${RUNTIME_ROOT}/cache" \
    "${RUNTIME_ROOT}/config" \
    "${RUNTIME_ROOT}/data"

export HOME="${RUNTIME_ROOT}/home"
export TMPDIR="${RUNTIME_ROOT}/tmp"
export XDG_CACHE_HOME="${RUNTIME_ROOT}/cache"
export XDG_CONFIG_HOME="${RUNTIME_ROOT}/config"
export XDG_DATA_HOME="${RUNTIME_ROOT}/data"
export PYTHONNOUSERSITE=1

export PYTHONPATH="${PROJECT_DIR}/source/isaac_go2_low_level_rl:${ISAACLAB_ROOT}/source/isaaclab:${ISAACLAB_ROOT}/source/isaaclab_tasks:${ISAACLAB_ROOT}/source/isaaclab_rl:${PYTHONPATH:-}"

export LD_LIBRARY_PATH="${GLU_ROOT}/lib:${ENV_ROOT}/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="${ENV_ROOT}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"

echo "JOB_ID=${SLURM_JOB_ID}"
echo "TASK=${TASK}"
echo "CHECKPOINT=${CHECKPOINT}"
echo "RESULT_DIR=${RESULT_DIR}"
echo "SEGMENT_STEPS=${SEGMENT_STEPS}"
echo "RENDER_EVERY=${RENDER_EVERY}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

nvidia-smi

cd "${PROJECT_DIR}"

srun --export=ALL --unbuffered \
    "${PY}" "${PLAY_SCRIPT}" \
    --task "${TASK}" \
    --checkpoint "${CHECKPOINT}" \
    --num_envs 1 \
    --seed "${SEED}" \
    --segment_steps "${SEGMENT_STEPS}" \
    --render_every "${RENDER_EVERY}" \
    --acceptance_dir "${RESULT_DIR}" \
    --device cuda:0 \
    --headless \
    --enable_cameras
