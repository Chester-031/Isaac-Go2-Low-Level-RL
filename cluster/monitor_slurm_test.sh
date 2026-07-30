#!/usr/bin/env bash

set -Eeuo pipefail
shopt -s nullglob

if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
    echo \
        "Usage: $0 JOB_ID RESULT_DIR SUCCESS_MARKER [PROGRESS_REGEX]" \
        >&2
    exit 64
fi

JOB_ID="$1"
RESULT_DIR="$2"
SUCCESS_MARKER="$3"
PROGRESS_REGEX="${4:-PROGRESS|PASS:|FAIL:|READY|ERROR}"

INTERVAL="${INTERVAL:-10}"
STALL_SECONDS="${STALL_SECONDS:-120}"

OUT="${RESULT_DIR}/slurm-${JOB_ID}.out"
ERR="${RESULT_DIR}/slurm-${JOB_ID}.err"

LAST_SIGNATURE=""
LAST_CHANGE="$(date +%s)"
SUCCESS_REPORTED=0
STALL_REPORTED=0

signature() {
    local files=(
        "${OUT}"
        "${ERR}"
        "${RESULT_DIR}"/*.log
        "${RESULT_DIR}"/*.json
        "${RESULT_DIR}"/*.csv
        "${RESULT_DIR}"/*.mp4
        "${RESULT_DIR}"/*_OK
    )

    {
        for file in "${files[@]}"; do
            if [ -e "${file}" ]; then
                stat -c '%n|%s|%Y' "${file}" 2>/dev/null || true
            fi
        done
    } |
        sort |
        sha256sum |
        awk '{print $1}'
}

success_seen() {
    local files=(
        "${OUT}"
        "${ERR}"
        "${RESULT_DIR}"/*.log
    )

    grep -hq "${SUCCESS_MARKER}" \
        "${files[@]}" 2>/dev/null
}

latest_progress() {
    local files=(
        "${OUT}"
        "${ERR}"
        "${RESULT_DIR}"/*.log
    )

    grep -hE \
        "${PROGRESS_REGEX}|${SUCCESS_MARKER}" \
        "${files[@]}" \
        2>/dev/null |
        tail -n 1 || true
}

echo "JOB_ID=${JOB_ID}"
echo "RESULT_DIR=${RESULT_DIR}"
echo "SUCCESS_MARKER=${SUCCESS_MARKER}"
echo

while true; do
    QUEUE="$(
        squeue -h \
            -j "${JOB_ID}" \
            -o '%T|elapsed=%M|limit=%l|node=%R' \
            2>/dev/null || true
    )"

    NOW="$(date +%s)"
    CURRENT_SIGNATURE="$(signature)"

    if [ "${CURRENT_SIGNATURE}" != "${LAST_SIGNATURE}" ]; then
        LAST_SIGNATURE="${CURRENT_SIGNATURE}"
        LAST_CHANGE="${NOW}"
        STALL_REPORTED=0
    fi

    QUIET_SECONDS=$((NOW - LAST_CHANGE))
    PROGRESS="$(latest_progress)"

    if [ -z "${QUEUE}" ]; then
        break
    fi

    printf \
        '[%s] %-56s quiet=%3ss\n' \
        "$(date '+%H:%M:%S')" \
        "${QUEUE}" \
        "${QUIET_SECONDS}"

    if [ -n "${PROGRESS}" ]; then
        echo "  ${PROGRESS}"
    fi

    if success_seen; then
        if [ "${SUCCESS_REPORTED}" -eq 0 ]; then
            echo
            echo "RESULT=SUCCESS_MARKER_SEEN_CLEANUP_PENDING"
            echo "测试逻辑已完成，正在等待 Isaac Sim 或 Slurm 清理。"
            echo
            SUCCESS_REPORTED=1
        fi
    elif [ "${QUIET_SECONDS}" -ge "${STALL_SECONDS}" ] &&
         [ "${STALL_REPORTED}" -eq 0 ]; then
        echo
        echo "RESULT=POSSIBLY_STALLED"
        echo "连续 ${QUIET_SECONDS} 秒无日志或结果文件变化。"
        echo
        STALL_REPORTED=1
    fi

    sleep "${INTERVAL}"
done

echo
echo "===== Final Slurm state ====="

sacct -j "${JOB_ID}" \
    --format=JobID,JobName%28,State,ExitCode,Elapsed,NodeList \
    2>/dev/null || true

echo
echo "===== Final markers ====="

grep -hEn \
    "${PROGRESS_REGEX}|${SUCCESS_MARKER}" \
    "${OUT}" \
    "${ERR}" \
    "${RESULT_DIR}"/*.log \
    2>/dev/null || true

echo
if success_seen; then
    echo "RESULT=TEST_LOGIC_PASSED"
    exit 0
fi

echo "RESULT=TEST_DID_NOT_REACH_SUCCESS_MARKER"
exit 1
