#!/usr/bin/env bash
#SBATCH --job-name=go2-soccer-physics
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00

set -Eeuo pipefail

trap '
    RC=$?
    echo \
        "SOCCER_PHYSICS_ERROR rc=${RC} line=${LINENO} cmd=${BASH_COMMAND}" \
        >&2
' ERR

PROJECT_DIR="/scratch/lj2634/Isaac-Go2-Low-Level-RL"
ISAACLAB_ROOT="/scratch/lj2634/IsaacLab_232_src_37ddf62"
ENV_ROOT="/scratch/lj2634/envs/isaaclab232_v2"
GLU_ROOT="/scratch/lj2634/vendor/libglu-9.0.0"

PY="${ENV_ROOT}/bin/python"
SCRIPT="${PROJECT_DIR}/scripts/soccer/soccer_physics_smoke.py"

RESULT_DIR="${RESULT_DIR:?RESULT_DIR is required}"

test -x "${PY}"
test -f "${SCRIPT}"
test -e "${GLU_ROOT}/lib/libGLU.so.1"

mkdir -p "${RESULT_DIR}"

RUNTIME_ROOT="/scratch/lj2634/job_runtime/${SLURM_JOB_ID}_soccer_physics"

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
echo "RESULT_DIR=${RESULT_DIR}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

cd "${PROJECT_DIR}"

srun --export=ALL --unbuffered \
    "${PY}" "${SCRIPT}" \
    --output_dir "${RESULT_DIR}" \
    --device cuda:0 \
    --headless
