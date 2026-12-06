@echo off
rem Style -^> LoRA (Z-Image-i2L): installs DiffSynth-Studio into its OWN venv, .venv-i2l.
rem The main .venv is not touched. Needs git (DiffSynth is installed from GitHub).
setlocal
cd /d "%~dp0"
set PYCMD=python
py -3.10 -c "import sys" >nul 2>&1 && set PYCMD=py -3.10
where git >nul 2>&1 || (echo [ERROR] git not found, needed for DiffSynth-Studio. & exit /b 1)
echo === crispz-zimage - Style -^> LoRA environment (.venv-i2l) ===
if not exist ".venv-i2l\Scripts\python.exe" %PYCMD% -m venv .venv-i2l || exit /b 1
set PY=.venv-i2l\Scripts\python.exe
%PY% -m pip install --quiet --upgrade pip setuptools wheel || exit /b 1
%PY% -m pip install -r i2l\requirements-i2l.txt || exit /b 1
rem DiffSynth's dependencies pull torch from PyPI (a CPU-only build on Windows): force the
rem CUDA 12.8 build back AFTER them (RTX 50xx = sm_120). --no-deps keeps pip from undoing it.
%PY% -m pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu128 || exit /b 1
%PY% -c "import torch, diffsynth; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); raise SystemExit(0 if torch.cuda.is_available() else 1)" || (echo [ERROR] torch does not see the GPU. & exit /b 1)
echo.
echo Done. Models (~20 GB: SigLIP2-G384, DINOv3-7B, i2L) download on the first run into .\models-i2l.
echo Try:  i2l_make_lora.bat my_style_folder --name mystyle --report vram.json
endlocal
