#!/usr/bin/env bash
#SBATCH --job-name=go2-m2-goal
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:12:00

set -Eeuo pipefail

PROJECT_DIR="/scratch/lj2634/Isaac-Go2-Low-Level-RL"
ISAACLAB_ROOT="/scratch/lj2634/IsaacLab_232_src_37ddf62"
ENV_ROOT="/scratch/lj2634/envs/isaaclab232_v2"
GLU_ROOT="/scratch/lj2634/vendor/libglu-9.0.0"

PY="${ENV_ROOT}/bin/python"
SCRIPT="${PROJECT_DIR}/scripts/soccer/play_go2_soccer_milestone2.py"

TASK="${TASK:-Isaac-Go2-Soccer-Milestone2-v0}"
CHECKPOINT="${CHECKPOINT:?CHECKPOINT is required}"
RESULT_DIR="${RESULT_DIR:?RESULT_DIR is required}"

MAX_STEPS="${MAX_STEPS:-650}"
RENDER_EVERY="${RENDER_EVERY:-2}"
GOAL_HOLD_STEPS="${GOAL_HOLD_STEPS:-50}"
SEED="${SEED:-43}"

mkdir -p "${RESULT_DIR}"

test -x "${PY}"
test -f "${SCRIPT}"
test -f "${CHECKPOINT}"
test -e "${GLU_ROOT}/lib/libGLU.so.1"

RUNTIME_ROOT="/scratch/lj2634/job_runtime/${SLURM_JOB_ID}_milestone2"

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
export PYTHONUNBUFFERED=1

export PYTHONPATH="${PROJECT_DIR}/source/isaac_go2_low_level_rl:${ISAACLAB_ROOT}/source/isaaclab:${ISAACLAB_ROOT}/source/isaaclab_tasks:${ISAACLAB_ROOT}/source/isaaclab_rl:${PYTHONPATH:-}"

export LD_LIBRARY_PATH="${GLU_ROOT}/lib:${ENV_ROOT}/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="${ENV_ROOT}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"

RUN_LOG="${RESULT_DIR}/milestone2_run.log"

echo "JOB_ID=${SLURM_JOB_ID}"
echo "TASK=${TASK}"
echo "CHECKPOINT=${CHECKPOINT}"
echo "RESULT_DIR=${RESULT_DIR}"
echo "MAX_STEPS=${MAX_STEPS}"
echo "RENDER_EVERY=${RENDER_EVERY}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

cd "${PROJECT_DIR}"

set +e

timeout \
    --signal=TERM \
    --kill-after=30s \
    8m \
    srun --export=ALL --unbuffered \
        "${PY}" "${SCRIPT}" \
        --task "${TASK}" \
        --checkpoint "${CHECKPOINT}" \
        --result_dir "${RESULT_DIR}" \
        --max_steps "${MAX_STEPS}" \
        --render_every "${RENDER_EVERY}" \
        --goal_hold_steps "${GOAL_HOLD_STEPS}" \
        --seed "${SEED}" \
        --device cuda:0 \
        --headless \
        --enable_cameras \
    2>&1 |
    tee "${RUN_LOG}"

RUN_RC="${PIPESTATUS[0]}"

set -e

VIDEO="${RESULT_DIR}/milestone2_goal_demo.mp4"
SUMMARY="${RESULT_DIR}/milestone2_summary.json"
TRAJECTORY="${RESULT_DIR}/trajectory.csv"
TRANSITIONS="${RESULT_DIR}/state_transitions.csv"

if grep -q \
    'MILESTONE2_VISUALIZATION_READY' \
    "${RUN_LOG}" \
    2>/dev/null &&
   [ -s "${VIDEO}" ] &&
   [ -s "${SUMMARY}" ] &&
   [ -s "${TRAJECTORY}" ] &&
   [ -s "${TRANSITIONS}" ]; then

    touch "${RESULT_DIR}/MILESTONE2_OK"

    echo
    echo "MILESTONE2_BATCH_ACCEPTED"
    echo "RUN_RC=${RUN_RC}"
    echo "VIDEO=${VIDEO}"

    exit 0
fi

# M2_REVIEW_VIDEO_REPORT_V1
REVIEW_VIDEO="${RESULT_DIR}/milestone2_goal_demo.mp4"

if [ -s "${REVIEW_VIDEO}" ]; then
    touch "${RESULT_DIR}/MILESTONE2_REVIEW_READY"

    echo
    echo "MILESTONE2_REVIEW_ARTIFACTS_READY"
    echo "REVIEW_VIDEO=${REVIEW_VIDEO}"
    ls -lh "${REVIEW_VIDEO}"
fi

echo
echo "MILESTONE2_BATCH_FAILED"
echo "RUN_RC=${RUN_RC}"

# A zero Python return code is not success unless all required
# artifacts and the explicit success marker were produced.
FAIL_RC="${RUN_RC}"

if [ "${FAIL_RC}" -eq 0 ]; then
    FAIL_RC=70
fi

echo "BATCH_EXIT_RC=${FAIL_RC}"
exit "${FAIL_RC}"
