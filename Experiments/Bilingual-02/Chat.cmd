@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "HF_HUB_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "UMI_PY=python"
if exist "..\Bilingual-01\.runtime\python.exe" set "UMI_PY=..\Bilingual-01\.runtime\python.exe"
"%UMI_PY%" -X utf8 -B -u src\chat_local.py --open %*
if errorlevel 1 pause
