#!/bin/bash
#SBATCH --account=torch_pr_1066_general
#SBATCH --job-name=go2-phaseA-preflight
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00

set -Eeuo pipefail

trap '
    rc=$?
    echo "PHASEA_PREFLIGHT_SLURM_ERROR rc=${rc} line=${LINENO} cmd=${BASH_COMMAND}" >&2
    exit "${rc}"
' ERR

PROJECT_DIR="/scratch/lj2634/Isaac-Go2-Low-Level-RL"
ISAACLAB_ROOT="/scratch/lj2634/IsaacLab_232_src_37ddf62"
ENV_ROOT="/scratch/lj2634/envs/isaaclab232_v2"
GLU_ROOT="/scratch/lj2634/vendor/libglu-9.0.0"

PY="${ENV_ROOT}/bin/python"
TRAIN_SCRIPT="${PROJECT_DIR}/scripts/soccer/train_go2_soccer_high_level_phaseA.py"

: "${TASK:?TASK is required}"
: "${LOW_LEVEL_CHECKPOINT:?LOW_LEVEL_CHECKPOINT is required}"
: "${RUN_DIR:?RUN_DIR is required}"
LOG_DIR="${LOG_DIR:-${RUN_DIR}/logs}"
: "${RUN_NAME:?RUN_NAME is required}"

mkdir -p "${RUN_DIR}" "${LOG_DIR}"

exec > >(tee -a "${RUN_DIR}/preflight.log") 2>&1

echo "===== Phase-A TensorDict preflight ====="
echo "JOB_ID=${SLURM_JOB_ID}"
echo "HOST=$(hostname)"
echo "TASK=${TASK}"
echo "LOW_LEVEL_CHECKPOINT=${LOW_LEVEL_CHECKPOINT}"
echo "RUN_DIR=${RUN_DIR}"
echo "LOG_DIR=${LOG_DIR}"
echo "RUN_NAME=${RUN_NAME}"
echo "NUM_ENVS=64"
echo "PREFLIGHT_ONLY=1"

test -x "${PY}"
test -s "${TRAIN_SCRIPT}"
test -s "${LOW_LEVEL_CHECKPOINT}"
test -e "${ENV_ROOT}/lib/libstdc++.so.6"

if [ -e "${GLU_ROOT}/lib/libGLU.so.1" ]; then
    export LD_LIBRARY_PATH="${GLU_ROOT}/lib:${ENV_ROOT}/lib:${LD_LIBRARY_PATH:-}"
else
    export LD_LIBRARY_PATH="${ENV_ROOT}/lib:${LD_LIBRARY_PATH:-}"
fi

export LD_PRELOAD="${ENV_ROOT}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}"

export PYTHONPATH="${PROJECT_DIR}/source/isaac_go2_low_level_rl:${ISAACLAB_ROOT}/source/isaaclab:${ISAACLAB_ROOT}/source/isaaclab_tasks:${PYTHONPATH:-}"

RUNTIME_ROOT="/scratch/lj2634/job_runtime/${SLURM_JOB_ID}_phaseA_preflight"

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

git -C "${PROJECT_DIR}" rev-parse HEAD \
    > "${RUN_DIR}/git_commit.txt"

git -C "${PROJECT_DIR}" status --short \
    > "${RUN_DIR}/git_status.txt"

sha256sum "${LOW_LEVEL_CHECKPOINT}" \
    > "${RUN_DIR}/low_level_checkpoint.sha256"

set +e

srun \
    --export=ALL \
    --unbuffered \
    "${PY}" \
    "${TRAIN_SCRIPT}" \
    --task "${TASK}" \
    --low_level_checkpoint "${LOW_LEVEL_CHECKPOINT}" \
    --log_dir "${LOG_DIR}" \
    --run_name "${RUN_NAME}" \
    --num_envs 64 \
    --max_iterations 1 \
    --low_level_steps_per_action 5 \
    --high_level_episode_steps 300 \
    --seed 43 \
    --preflight_only \
    --device cuda:0 \
    --headless

RUN_RC=$?

set -e

echo
echo "===== Preflight result ====="
echo "RUN_RC=${RUN_RC}"

find "${RUN_DIR}" \
    -maxdepth 6 \
    -type f \
    -printf '%TY-%Tm-%Td %TH:%TM:%TS | %12s | %p\n' \
    | sort \
    > "${RUN_DIR}/output_inventory.txt"

cat "${RUN_DIR}/output_inventory.txt"

if \
    [ "${RUN_RC}" -eq 0 ] &&
    [ -f "${LOG_DIR}/HIGH_LEVEL_PHASE_A_PREFLIGHT_OK" ] &&
    grep -Fq \
        'HIGH_LEVEL_PHASE_A_PREFLIGHT_ONLY_COMPLETE' \
        "${RUN_DIR}/preflight.log"
then
    touch "${RUN_DIR}/PHASEA_TENSORDICT_PREFLIGHT_OK"

    echo
    echo "PHASEA_TENSORDICT_PREFLIGHT_COMPLETE"
    echo "LOG_DIR=${LOG_DIR}"
    exit 0
fi

echo
echo "PHASEA_TENSORDICT_PREFLIGHT_FAILED"
echo "RUN_RC=${RUN_RC}"

exit 2
