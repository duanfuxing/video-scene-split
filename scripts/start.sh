#!/usr/bin/env bash
# 后台启动服务（nohup），日志写到 logs/。前台运行：FOREGROUND=1 bash scripts/start.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

# locale 无效时（例如 SSH 客户端带来系统里不存在的 LC_ALL=en_US.UTF-8），conda Python 加载 readline 会段错误
# （pip 新版本和 pytest 都会加载）。改用所有系统都有的 C.UTF-8。
if ! locale >/dev/null 2>&1 || locale 2>&1 | grep -q "Cannot set"; then
  export LC_ALL=C.UTF-8 LANG=C.UTF-8
fi
[[ -f .env ]] && { set -a; source .env; set +a; }
[[ -x bin/ffmpeg && -z "${TRANSNET_FFMPEG:-}" ]] && export TRANSNET_FFMPEG="$ROOT/bin/ffmpeg"
LOG_DIR=${TRANSNET_LOG_DIR:-./logs}
mkdir -p "$LOG_DIR"
PIDFILE="$LOG_DIR/service.pid"
PY=${VENV_DIR:-.venv}/bin/python

if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "服务已在运行（PID $(cat "$PIDFILE")）"; exit 0
fi
if [[ "${FOREGROUND:-0}" == "1" ]]; then
  exec "$PY" -m service.app
fi
nohup "$PY" -m service.app >> "$LOG_DIR/stdout.log" 2>&1 &
echo $! > "$PIDFILE"
PORT=${TRANSNET_PORT:-6006}
HOST=${TRANSNET_HOST:-0.0.0.0}
[[ "$HOST" == "0.0.0.0" ]] && HOST=127.0.0.1
echo "已启动（PID $!），等待模型加载与设备测速 ..."
for i in $(seq 1 180); do
  if curl -fs "http://$HOST:$PORT/healthz" >/dev/null 2>&1; then
    curl -s "http://$HOST:$PORT/healthz" | "$PY" -c 'import json,sys; d=json.load(sys.stdin); print("就绪：后端 %s，推理 %s，解码 %s，线程 %s" % (d.get("backend"), d["device"]["inference"], d["device"]["decode"], d.get("threads")))'
    exit 0
  fi
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "启动失败，最后的日志：" >&2; tail -30 "$LOG_DIR/stdout.log" >&2; exit 1
  fi
  sleep 1
done
echo "等待超时，请查看 $LOG_DIR/stdout.log" >&2; exit 1
