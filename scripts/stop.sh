#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -f .env ]] && { set -a; source .env; set +a; }
PIDFILE="${TRANSNET_LOG_DIR:-./logs}/service.pid"
if [[ ! -f "$PIDFILE" ]] || ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "服务未运行"; rm -f "$PIDFILE"; exit 0
fi
PID=$(cat "$PIDFILE")
kill "$PID"
for i in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
kill -0 "$PID" 2>/dev/null && kill -9 "$PID"
rm -f "$PIDFILE"
echo "已停止（PID $PID）"
