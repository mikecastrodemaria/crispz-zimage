#!/usr/bin/env bash
# Style -> LoRA (Z-Image-i2L): installs DiffSynth-Studio into its OWN venv, .venv-i2l.
# The main .venv is not touched. Needs git (DiffSynth is installed from GitHub).
set -e
cd "$(dirname "$0")"

if command -v python3.10 >/dev/null 2>&1; then PYCMD="python3.10"
elif command -v python3 >/dev/null 2>&1; then PYCMD="python3"
else echo "[ERROR] Python 3.10+ not found."; exit 1; fi
command -v git >/dev/null 2>&1 || { echo "[ERROR] git not found (needed for DiffSynth-Studio)."; exit 1; }

echo "=== crispz-zimage - Style -> LoRA environment (.venv-i2l) ==="
[ -x ".venv-i2l/bin/python" ] || "$PYCMD" -m venv ".venv-i2l"
PY=".venv-i2l/bin/python"
"$PY" -m pip install --quiet --upgrade pip setuptools wheel
"$PY" -m pip install -r i2l/requirements-i2l.txt
# DiffSynth's dependencies pull torch from PyPI: force the CUDA 12.8 build back AFTER them
# (RTX 50xx = sm_120). --no-deps keeps pip from undoing it.
"$PY" -m pip install --force-reinstall --no-deps torch torchvision \
    --index-url https://download.pytorch.org/whl/cu128
"$PY" -c "import torch, diffsynth; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
"$PY" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" || \
    echo "[WARNING] torch does not see a CUDA GPU."
echo
echo "Done. Models (~20 GB: SigLIP2-G384, DINOv3-7B, i2L) download on the first run into ./models-i2l."
echo "Try:  ./i2l_make_lora.sh my_style_folder --name mystyle --report vram.json"
