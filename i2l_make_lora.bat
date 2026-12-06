@echo off
rem Style images -^> Z-Image LoRA. Arguments are passed to i2l\i2l_make_lora.py (see --help).
cd /d "%~dp0"
if not exist ".venv-i2l\Scripts\python.exe" (echo [ERROR] .venv-i2l missing: run install_i2l.bat first. & exit /b 1)
.venv-i2l\Scripts\python.exe i2l\i2l_make_lora.py %*
