#!/usr/bin/env bash
# 启动日内出力训练面板（默认 http://127.0.0.1:8765）
set -euo pipefail
cd "$(dirname "$0")"
exec python3 -m pv_panel.server --host "${HOST:-127.0.0.1}" --port "${PORT:-8765}" "$@"
