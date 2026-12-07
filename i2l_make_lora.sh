#!/usr/bin/env bash
# Style images -> Z-Image LoRA. Arguments are passed to i2l/i2l_make_lora.py (see --help).
cd "$(dirname "$0")"
PY=".venv-i2l/bin/python"
[ -x "$PY" ] || { echo "[ERROR] .venv-i2l missing: run ./install_i2l.sh first."; exit 1; }
exec "$PY" i2l/i2l_make_lora.py "$@"
