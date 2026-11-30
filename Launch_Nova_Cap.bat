@echo off
title Nova Cap
cd /d "%~dp0"
set "BLENDCAP_CHECKPOINTS=%~dp0checkpoints"
set "BLENDCAP_MOGE_BASE=%~dp0checkpoints"
set "TORCH_HOME=%~dp0checkpoints\torch"
set "HF_HOME=%~dp0checkpoints\huggingface"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "YOLO_OFFLINE=true"
set "USE_ORT=0"
start "" "%~dp0venv\Scripts\pythonw.exe" -m studio.launcher
