#!/usr/bin/env bash
# 사용법: bash run.sh <preflight|0|1|2|3a|3b|3c|3d|all|report> [--fg]
#   기본은 백그라운드(nohup+setsid) 실행: 셸을 닫아도 계속 돌고 로그·결과가 LEWM_OUT 에 저장됩니다.
#   --fg 는 현재 셸에서 실행(작업 제출 시스템 jobsubmit/sbatch 안에서 쓸 때).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${LEWM_ENV_FILE:-$HERE/config.env}"
if [ ! -f "$CONFIG" ]; then echo "config.env 가 없습니다. config.env.example 을 복사해 값을 채우세요." >&2; exit 2; fi
set -a; source "$CONFIG"; set +a
STAGE="${1:-}"; MODE="${2:-}"
case "$STAGE" in preflight|0|1|2|3a|3b|3c|3d|all|report) ;; *) echo "사용법: bash run.sh <preflight|0|1|2|3a|3b|3c|3d|all|report> [--fg]" >&2; exit 2;; esac
PY="${LEWM_PYTHON:-python}"
mkdir -p "$LEWM_OUT/logs" "$LEWM_OUT/status"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
if [ -n "${LEWM_GPU:-}" ]; then export CUDA_VISIBLE_DEVICES="$LEWM_GPU"; fi
PIDFILE="$LEWM_OUT/status/run.pid"
if [ "$STAGE" != preflight ] && [ "$STAGE" != report ] && [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "이미 실행 중입니다 (pid $(cat "$PIDFILE")). 상태: bash status.sh / 중지: bash stop.sh" >&2; exit 3
fi
LOG="$LEWM_OUT/logs/stage_${STAGE}_$(date +%Y%m%d_%H%M%S).log"
CMD=("$PY" -u -m lewm_memory.pipeline --stage "$STAGE")
if [ "$MODE" = "--fg" ] || [ "$STAGE" = preflight ] || [ "$STAGE" = report ]; then
  ln -sfn "$LOG" "$LEWM_OUT/logs/latest.log"
  set +e; "${CMD[@]}" 2>&1 | tee "$LOG"; code=${PIPESTATUS[0]}; set -e
  exit "$code"
fi
ln -sfn "$LOG" "$LEWM_OUT/logs/latest.log"
if command -v setsid >/dev/null 2>&1; then
  nohup setsid "${CMD[@]}" > "$LOG" 2>&1 < /dev/null &
else
  nohup "${CMD[@]}" > "$LOG" 2>&1 < /dev/null &
fi
echo $! > "$PIDFILE"
sleep 2
echo "단계 $STAGE 를 백그라운드로 시작했습니다. 셸을 닫아도 계속 실행됩니다."
echo "  로그   : $LOG"
echo "  상태   : bash $HERE/status.sh"
echo "  결과   : $LEWM_OUT/results/summary.md"
