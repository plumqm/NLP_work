#!/bin/bash
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo '缺少 .venv 环境。请按 README 安装依赖。'
  read -r -p '按回车退出...'
  exit 1
fi
.venv/bin/python app.py &
app_pid=$!
for attempt in {1..60}; do
  if curl -fsS --max-time 2 http://127.0.0.1:7860/ >/dev/null 2>&1; then
    open -a 'Microsoft Edge' 'http://127.0.0.1:7860'
    wait "$app_pid"
    exit $?
  fi
  if ! kill -0 "$app_pid" 2>/dev/null; then
    wait "$app_pid"
    exit $?
  fi
  sleep 1
done
echo '界面启动超时，请查看上方报错。'
wait "$app_pid"
