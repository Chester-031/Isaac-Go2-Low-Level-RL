#!/usr/bin/env bash
#SBATCH --job-name=go2-low-level
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/scratch/lj2634/Isaac-Go2-Low-Level-RL}"
ISAACLAB_PYTHON="${ISAACLAB_PYTHON:-/scratch/lj2634/envs/isaaclab232_v2/bin/python}"

NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERATIONS="${MAX_ITERATIONS:-1500}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda:0}"
TASK="${TASK:-Isaac-Go2-Low-Level-Flat-v0}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

RUN_NAME="${RUN_NAME:-go2_low_level_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-/scratch/lj2634/runs/go2_low_level/${RUN_NAME}}"

TRAIN_SCRIPT="${PROJECT_DIR}/scripts/rsl_rl/train.py"
SOURCE_ROOT="${PROJECT_DIR}/source/isaac_go2_low_level_rl"

mkdir -p "${RUN_DIR}"

# 避免 Isaac Sim 写满 /home quota。
RUNTIME_DIR="/scratch/lj2634/job_runtime/${SLURM_JOB_ID}"
mkdir -p \
    "${RUNTIME_DIR}/home" \
    "${RUNTIME_DIR}/cache" \
    "${RUNTIME_DIR}/omniverse"

export HOME="${RUNTIME_DIR}/home"
export XDG_CACHE_HOME="${RUNTIME_DIR}/cache"
export OMNI_USER_CONFIG_PATH="${RUNTIME_DIR}/omniverse"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export PYTHONPATH="${SOURCE_ROOT}:${PYTHONPATH:-}"

exec > >(tee -a "${RUN_DIR}/training.log") 2>&1

echo "============================================================"
echo "Go2 low-level locomotion PPO"
echo "============================================================"
date --iso-8601=seconds
hostname

echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "SLURM_JOB_ACCOUNT=${SLURM_JOB_ACCOUNT:-unknown}"
echo "SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-unknown}"
echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-unknown}"

echo "PROJECT_DIR=${PROJECT_DIR}"
echo "ISAACLAB_PYTHON=${ISAACLAB_PYTHON}"
echo "TRAIN_SCRIPT=${TRAIN_SCRIPT}"
echo "TASK=${TASK}"
echo "NUM_ENVS=${NUM_ENVS}"
echo "MAX_ITERATIONS=${MAX_ITERATIONS}"
echo "SEED=${SEED}"
echo "DEVICE=${DEVICE}"
echo "RUN_NAME=${RUN_NAME}"
echo "RUN_DIR=${RUN_DIR}"
echo "RESUME_CHECKPOINT=${RESUME_CHECKPOINT}"

test -d "${PROJECT_DIR}"
test -x "${ISAACLAB_PYTHON}"
test -f "${TRAIN_SCRIPT}"
test -d "${SOURCE_ROOT}"

echo
echo "=== GPU ==="
nvidia-smi

GPU_NAME="$(
    nvidia-smi \
        --query-gpu=name \
        --format=csv,noheader |
    head -n 1
)"

echo "GPU_NAME=${GPU_NAME}"

case "${GPU_NAME}" in
    *L40S*)
        ;;
    *)
        echo "ERROR: expected L40S but received: ${GPU_NAME}" >&2
        exit 30
        ;;
esac

echo
echo "=== Git snapshot ==="

git -C "${PROJECT_DIR}" rev-parse HEAD \
    > "${RUN_DIR}/git_commit.txt"

git -C "${PROJECT_DIR}" branch --show-current \
    > "${RUN_DIR}/git_branch.txt"

git -C "${PROJECT_DIR}" status --short \
    > "${RUN_DIR}/git_status.txt"

git -C "${PROJECT_DIR}" ls-files |
    sort \
    > "${RUN_DIR}/tracked_files.txt"

git -C "${PROJECT_DIR}" diff --binary \
    > "${RUN_DIR}/git_uncommitted.patch"

echo
echo "=== Environment versions ==="

"${ISAACLAB_PYTHON}" - <<'PY' \
    > "${RUN_DIR}/environment_versions.txt" 2>&1
import importlib
import importlib.metadata
import platform
import sys

print("python_version:", sys.version)
print("python_executable:", sys.executable)
print("platform:", platform.platform())

for module_name in (
    "torch",
    "isaacsim",
    "isaaclab",
    "isaaclab_tasks",
):
    try:
        module = importlib.import_module(module_name)
        print(
            f"module.{module_name}:",
            getattr(module, "__file__", None),
        )
    except Exception as exc:
        print(
            f"module.{module_name}.error:",
            repr(exc),
        )

for distribution_name in (
    "torch",
    "isaacsim",
    "isaaclab",
    "isaaclab-rl",
    "rsl-rl-lib",
    "gymnasium",
):
    try:
        version = importlib.metadata.version(distribution_name)
        print(
            f"distribution.{distribution_name}:",
            version,
        )
    except Exception as exc:
        print(
            f"distribution.{distribution_name}: unavailable",
            repr(exc),
        )
PY

cat "${RUN_DIR}/environment_versions.txt"

cat > "${RUN_DIR}/resolved_launch_config.txt" <<CONFIG
task=${TASK}
num_envs=${NUM_ENVS}
max_iterations=${MAX_ITERATIONS}
seed=${SEED}
device=${DEVICE}
run_name=${RUN_NAME}
run_dir=${RUN_DIR}
account=${SLURM_JOB_ACCOUNT:-unknown}
partition=${SLURM_JOB_PARTITION:-unknown}
job_id=${SLURM_JOB_ID}
initialization=random_from_scratch
resume=false
checkpoint_argument=omitted
pretrained_checkpoint=false
CONFIG

echo
echo "=== Starting training ==="
if [ -n "${RESUME_CHECKPOINT}" ]; then
    echo "Continuing the same actor from: ${RESUME_CHECKPOINT}"
else
    echo "Starting from random initialization."
fi

# train.py 当前以工作目录为日志根目录。
# GO2_RESUME_ARGS_V1
RESUME_ARGS=()

if [ -n "${RESUME_CHECKPOINT}" ]; then
    test -f "${RESUME_CHECKPOINT}"
    RESUME_ARGS=(
        --resume_checkpoint
        "${RESUME_CHECKPOINT}"
    )
fi

# 在 RUN_DIR 中执行，可以确保日志、配置和 checkpoint 全部位于 scratch run 内。
cd "${RUN_DIR}"

srun --export=ALL --unbuffered \
    env \
    LD_LIBRARY_PATH="/scratch/lj2634/envs/isaaclab232_v2/lib:${LD_LIBRARY_PATH:-}" \
    LD_PRELOAD="/scratch/lj2634/envs/isaaclab232_v2/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}" \
    "${ISAACLAB_PYTHON}" \
    "${TRAIN_SCRIPT}" \
    --task "${TASK}" \
    --headless \
    --num_envs "${NUM_ENVS}" \
    --max_iterations "${MAX_ITERATIONS}" \
    --seed "${SEED}" \
    --device "${DEVICE}" \
    --run_name "${RUN_NAME}" \
    "${RESUME_ARGS[@]}"

echo
echo "=== Training finished ==="

find "${RUN_DIR}" \
    -type f \
    -printf '%TY-%Tm-%Td %TH:%TM:%TS %12s %p\n' |
    sort \
    > "${RUN_DIR}/output_inventory.txt"

cat "${RUN_DIR}/output_inventory.txt"

date --iso-8601=seconds \
    > "${RUN_DIR}/completed_at.txt"
