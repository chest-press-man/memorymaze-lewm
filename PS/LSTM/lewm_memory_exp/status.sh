#!/usr/bin/env bash
# 현재 진행 상태, 최근 로그, 결과 요약을 보여줍니다.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${LEWM_ENV_FILE:-$HERE/config.env}"
set -a; source "$CONFIG"; set +a
S="$LEWM_OUT/status"
ALIVE=0
if [ -f "$S/run.pid" ] && kill -0 "$(cat "$S/run.pid")" 2>/dev/null; then ALIVE=1; echo "실행 중 (pid $(cat "$S/run.pid"))"; else echo "실행 중인 작업 없음"; fi
for f in "$S"/stage_*.json; do
  [ -f "$f" ] || continue
  "${LEWM_PYTHON:-python}" - "$f" "$ALIVE" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
if d['state']=='RUNNING' and sys.argv[2]=='0':
    d['state']='DEAD';d['message']='프로세스가 없음(강제 종료 등). 같은 명령으로 다시 실행하면 이어서 진행'
print(f"  stage {d['stage']:>3}: {d['state']:<9} {d['time']}  {d.get('message','')[:300]}")
PY
done
[ -f "$S/progress.json" ] && echo "진행: $(cat "$S/progress.json" | tr -d '\n')"
if [ -e "$LEWM_OUT/logs/latest.log" ]; then echo "--- 최근 로그 ($LEWM_OUT/logs/latest.log)"; tail -n "${1:-15}" "$LEWM_OUT/logs/latest.log"; fi
if [ -f "$LEWM_OUT/results/summary.md" ]; then echo "--- 결과 요약: $LEWM_OUT/results/summary.md"; sed -n '1,45p' "$LEWM_OUT/results/summary.md"; fi
