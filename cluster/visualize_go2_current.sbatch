#!/usr/bin/env bash
#SBATCH --job-name=go2-vis-1499
#SBATCH --account=torch_pr_1066_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00

set -Eeuo pipefail

trap 'rc=$?; echo "VIS_ERROR rc=${rc} line=${LINENO} cmd=${BASH_COMMAND}" >&2; exit "${rc}"' ERR
echo "VIS_START host=$(hostname) time=$(date -Is)"

PROJECT_DIR="/scratch/lj2634/Isaac-Go2-Low-Level-RL"
ISAACLAB_ROOT="/scratch/lj2634/IsaacLab_232_src_37ddf62"
ENV_ROOT="/scratch/lj2634/envs/isaaclab232_v2"
GLU_ROOT="/scratch/lj2634/vendor/libglu-9.0.0"
PY="${ENV_ROOT}/bin/python"

TASK="Isaac-Go2-Low-Level-Flat-v0"

CKPT_SOURCE="/scratch/lj2634/runs/go2_low_level/go2_low_level_2048e_1500it_20260722_211351/logs/rsl_rl/go2_low_level/2026-07-22_21-16-50_go2_low_level_2048e_1500it_20260722_211351/model_1499.pt"

VIS_ROOT="/scratch/lj2634/runs/go2_low_level/visualization_current"
CKPT_COPY="${VIS_ROOT}/input/model_1499.pt"
FINAL_VIDEO="${VIS_ROOT}/videos/model_1499.mp4"
VIDEO_LENGTH=600

PLAY_SOURCE_DIR="${PROJECT_DIR}/scripts/rsl_rl"
PLAY_SCRIPT="${VIS_ROOT}/work/play_go2.py"

test -d "${PROJECT_DIR}"
test -d "${ISAACLAB_ROOT}"
test -x "${PY}"
test -e "${GLU_ROOT}/lib/libGLU.so.1"

# GO2_RTX_RUNTIME_PREFLIGHT_V2
NEURAY_LIB="$(
    find \
        "${ENV_ROOT}/lib/python3.11/site-packages/isaacsim/extscache" \
        -path '*/iray/libneuray.so' \
        -print \
        -quit
)"

if [ -z "${NEURAY_LIB}" ] || [ ! -f "${NEURAY_LIB}" ]; then
    echo "RTX_PREFLIGHT_FAILED: libneuray.so not found" >&2
    exit 41
fi

RTX_LDD_FILE="${VIS_ROOT}/slurm/libneuray-ldd-${SLURM_JOB_ID}.txt"

LD_LIBRARY_PATH="${GLU_ROOT}/lib:${ENV_ROOT}/lib:${LD_LIBRARY_PATH:-}" \
    ldd "${NEURAY_LIB}" |
    tee "${RTX_LDD_FILE}"

MISSING_RTX_LIBS="$(
    awk '/not found/ { print }' "${RTX_LDD_FILE}"
)"

if [ -n "${MISSING_RTX_LIBS}" ]; then
    echo "RTX_PREFLIGHT_FAILED: unresolved dependencies" >&2
    printf '%s\n' "${MISSING_RTX_LIBS}" >&2
    exit 42
fi

if ! grep -q \
    "libGLU.so.1 => ${GLU_ROOT}/lib/libGLU.so.1" \
    "${RTX_LDD_FILE}"; then
    echo "RTX_PREFLIGHT_FAILED: private libGLU was not selected" >&2
    grep 'libGLU.so.1' "${RTX_LDD_FILE}" >&2 || true
    exit 43
fi

echo "RTX_RUNTIME_PREFLIGHT_OK"
test -f "${CKPT_SOURCE}"
test -f "${PLAY_SOURCE_DIR}/play.py"
test -f "${PLAY_SOURCE_DIR}/cli_args.py"

mkdir -p \
    "${VIS_ROOT}/input" \
    "${VIS_ROOT}/videos" \
    "${VIS_ROOT}/work" \
    "${VIS_ROOT}/slurm"

rm -rf \
    "${VIS_ROOT}/input/videos" \
    "${VIS_ROOT}/input/exported"

rm -f \
    "${FINAL_VIDEO}" \
    "${VIS_ROOT}/VIDEO_OK"

# 使用 checkpoint 副本，避免在正式训练目录里产生视频或导出文件。
cp -f "${CKPT_SOURCE}" "${CKPT_COPY}"

cp -f "${PLAY_SOURCE_DIR}/play.py" \
      "${PLAY_SCRIPT}"

cp -f "${PLAY_SOURCE_DIR}/cli_args.py" \
      "${VIS_ROOT}/work/cli_args.py"

# 只修改本次工作副本，使官方 play.py 注册自定义 Go2 task。
if ! grep -q 'import isaac_go2_low_level_rl.tasks' "${PLAY_SCRIPT}"; then
    sed -i \
        '/^import isaaclab_tasks/a import isaac_go2_low_level_rl.tasks  # noqa: F401' \
        "${PLAY_SCRIPT}"
fi

grep -q 'import isaac_go2_low_level_rl.tasks' "${PLAY_SCRIPT}"

RUNTIME_DIR="/scratch/lj2634/job_runtime/${SLURM_JOB_ID}_go2_visualization"

mkdir -p \
    "${RUNTIME_DIR}/home" \
    "${RUNTIME_DIR}/cache" \
    "${RUNTIME_DIR}/omniverse" \
    "${VIS_ROOT}/bin"

export HOME="${RUNTIME_DIR}/home"
export XDG_CACHE_HOME="${RUNTIME_DIR}/cache"
export OMNI_USER_CONFIG_PATH="${RUNTIME_DIR}/omniverse"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export PYTHONPATH="${PROJECT_DIR}/source/isaac_go2_low_level_rl:${PYTHONPATH:-}"

# 明确寻找可用的 ffmpeg，避免 command -v 静默退出。
FFMPEG_EXE="$(command -v ffmpeg 2>/dev/null || true)"

if [ -z "${FFMPEG_EXE}" ]; then
    FFMPEG_EXE="$(
        "${PY}" -c \
        'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())' \
        2>/dev/null || true
    )"
fi

if [ -z "${FFMPEG_EXE}" ] || [ ! -x "${FFMPEG_EXE}" ]; then
    FFMPEG_EXE="$(
        find "${ENV_ROOT}" "${ISAACLAB_ROOT}" \
            -type f \
            -name ffmpeg \
            -perm -u+x \
            -print -quit \
            2>/dev/null || true
    )"
fi

if [ -z "${FFMPEG_EXE}" ] || [ ! -x "${FFMPEG_EXE}" ]; then
    echo "VIS_ERROR: no executable ffmpeg was found" >&2
    echo "Searched PATH, imageio_ffmpeg, ${ENV_ROOT}, and ${ISAACLAB_ROOT}" >&2
    exit 127
fi

mkdir -p "${VIS_ROOT}/bin"
ln -sf "${FFMPEG_EXE}" "${VIS_ROOT}/bin/ffmpeg"
export PATH="${VIS_ROOT}/bin:${PATH}"

echo "FFMPEG_SELECTED=${FFMPEG_EXE}"
"${FFMPEG_EXE}" -version

cat > "${VIS_ROOT}/path_manifest.txt" <<PATHS
cluster_project=${PROJECT_DIR}
checkpoint_source=${CKPT_SOURCE}
checkpoint_copy=${CKPT_COPY}
visualization_root=${VIS_ROOT}
final_video=${FINAL_VIDEO}
local_result_root=/home/ubuntu/下载/go2_low_level_results
PATHS

echo "============================================================"
echo "Go2 checkpoint visualization"
echo "============================================================"
echo "HOST=$(hostname)"
echo "JOB_ID=${SLURM_JOB_ID}"
echo "TASK=${TASK}"
echo "CHECKPOINT=${CKPT_SOURCE}"
echo "FINAL_VIDEO=${FINAL_VIDEO}"
echo "VIDEO_LENGTH=${VIDEO_LENGTH}"

nvidia-smi \
    --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader

sha256sum "${CKPT_SOURCE}" \
    > "${VIS_ROOT}/checkpoint_sha256.txt"

cd "${VIS_ROOT}/work"

srun --export=ALL --unbuffered \
    env \
    LD_LIBRARY_PATH="${GLU_ROOT}/lib:${ENV_ROOT}/lib:${LD_LIBRARY_PATH:-}" \
    LD_PRELOAD="${ENV_ROOT}/lib/libstdc++.so.6${LD_PRELOAD:+:${LD_PRELOAD}}" \
    "${PY}" \
    "${PLAY_SCRIPT}" \
    --task "${TASK}" \
    --checkpoint "${CKPT_COPY}" \
    --num_envs 1 \
    --seed 42 \
    --device cuda:0 \
    --headless \
    --video \
    --video_length "${VIDEO_LENGTH}"

RAW_VIDEO="$(
    find "${VIS_ROOT}/input/videos/play" \
        -maxdepth 1 \
        -type f \
        -name '*.mp4' \
        -print \
        | head -n 1
)"

test -n "${RAW_VIDEO}"
test -s "${RAW_VIDEO}"

cp -f "${RAW_VIDEO}" "${FINAL_VIDEO}"
test -s "${FINAL_VIDEO}"

sha256sum "${FINAL_VIDEO}" \
    > "${VIS_ROOT}/video_sha256.txt"

touch "${VIS_ROOT}/VIDEO_OK"

echo
echo "VISUALIZATION_OK"
echo "VIDEO=${FINAL_VIDEO}"
ls -lh "${FINAL_VIDEO}"
