#!/usr/bin/env bash
#SBATCH --job-name=go2-combo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:08:00

set -Eeuo pipefail

PROJECT_DIR="/scratch/lj2634/Isaac-Go2-Low-Level-RL"
ISAACLAB_ROOT="/scratch/lj2634/IsaacLab_232_src_37ddf62"
ENV_ROOT="/scratch/lj2634/envs/isaaclab232_v2"
GLU_ROOT="/scratch/lj2634/vendor/libglu-9.0.0"

PY="${ENV_ROOT}/bin/python"
PLAYER="${PROJECT_DIR}/scripts/rsl_rl/play_go2_combined_commands.py"

: "${TASK:?TASK is required}"
: "${CHECKPOINT:?CHECKPOINT is required}"
: "${RESULT_DIR:?RESULT_DIR is required}"

mkdir -p "${RESULT_DIR}"

echo "JOB_ID=${SLURM_JOB_ID}"
echo "TASK=${TASK}"
echo "CHECKPOINT=${CHECKPOINT}"
echo "RESULT_DIR=${RESULT_DIR}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

test -x "${PY}"
test -f "${PLAYER}"
test -s "${CHECKPOINT}"
test -e "${GLU_ROOT}/lib/libGLU.so.1"
test -e "${ENV_ROOT}/lib/libstdc++.so.6"

RUNTIME_ROOT="/scratch/lj2634/job_runtime/${SLURM_JOB_ID}_combo"

export HOME="${RUNTIME_ROOT}/home"
export XDG_CACHE_HOME="${RUNTIME_ROOT}/cache"
export XDG_CONFIG_HOME="${RUNTIME_ROOT}/config"
export XDG_DATA_HOME="${RUNTIME_ROOT}/data"
export TMPDIR="${RUNTIME_ROOT}/tmp"

mkdir -p \
    "${HOME}" \
    "${XDG_CACHE_HOME}" \
    "${XDG_CONFIG_HOME}" \
    "${XDG_DATA_HOME}" \
    "${TMPDIR}"

export PYTHONPATH="${PROJECT_DIR}/source/isaac_go2_low_level_rl:${ISAACLAB_ROOT}/source/isaaclab:${ISAACLAB_ROOT}/source/isaaclab_tasks:${PYTHONPATH:-}"

export LD_LIBRARY_PATH="${GLU_ROOT}/lib:${ENV_ROOT}/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="${ENV_ROOT}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"

RUN_LOG="${RESULT_DIR}/combined_validation.log"

set +e

srun \
    --export=ALL \
    --unbuffered \
    "${PY}" \
    "${PLAYER}" \
    --task "${TASK}" \
    --checkpoint "${CHECKPOINT}" \
    --result_dir "${RESULT_DIR}" \
    --seed 43 \
    --device cuda:0 \
    --headless \
    --enable_cameras \
    2>&1 |
    tee "${RUN_LOG}"

RUN_RC="${PIPESTATUS[0]}"

set -e

echo
echo "===== Result inventory ====="

find "${RESULT_DIR}" \
    -maxdepth 2 \
    -type f \
    -printf '%TY-%Tm-%Td %TH:%TM:%TS | %10s | %P\n' |
    sort

if \
    [ "${RUN_RC}" -eq 0 ] &&
    [ -s "${RESULT_DIR}/combined_commands.mp4" ] &&
    [ -s "${RESULT_DIR}/combined_summary.json" ] &&
    [ -s "${RESULT_DIR}/combined_trajectory.csv" ] &&
    [ -f "${RESULT_DIR}/COMBINED_COMMANDS_OK" ]
then
    echo
    echo "COMBINED_COMMAND_ACCEPTANCE_PASS"
    echo "HIGH_LEVEL_PPO_GATE_OPEN"
    echo "COMBINED_COMMAND_VIDEO_READY"
    exit 0
fi

if [ -s "${RESULT_DIR}/combined_commands.mp4" ]; then
    echo
    echo "COMBINED_COMMAND_REVIEW_VIDEO_READY"
    echo "REVIEW_VIDEO=${RESULT_DIR}/combined_commands.mp4"
fi

echo
echo "COMBINED_COMMAND_ACCEPTANCE_FAILED"
echo "RUN_RC=${RUN_RC}"

exit 2
