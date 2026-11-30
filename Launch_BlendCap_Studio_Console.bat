@echo off
setlocal
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" -m studio.launcher
if errorlevel 1 pause
