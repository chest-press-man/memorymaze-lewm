#!/usr/bin/env bash
# 실행 중인 단계를 중지합니다(프로세스 그룹 전체). 다시 실행하면 끝난 부분은 건너뜁니다.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${LEWM_ENV_FILE:-$HERE/config.env}"
set -a; source "$CONFIG"; set +a
PIDFILE="$LEWM_OUT/status/run.pid"
if [ ! -f "$PIDFILE" ] || ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "실행 중인 작업이 없습니다."; exit 0; fi
PID="$(cat "$PIDFILE")"; PGID="$(ps -o pgid= -p "$PID" | tr -d ' ')"
if [ -n "$PGID" ] && [ "$PGID" = "$PID" ]; then kill -TERM -- "-$PGID"; else kill -TERM "$PID"; fi
sleep 3
kill -0 "$PID" 2>/dev/null && { if [ "$PGID" = "$PID" ]; then kill -KILL -- "-$PGID"; else kill -KILL "$PID"; fi; }
echo "중지했습니다 (pid $PID)."
