@echo off
setlocal
cd /d "%~dp0"
set "UMI_PY=python"
if exist "..\Bilingual-01\.runtime\python.exe" set "UMI_PY=..\Bilingual-01\.runtime\python.exe"
"%UMI_PY%" -X utf8 -B -u src\ask5.py
if errorlevel 1 pause
endlocal
