@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" head_display\laptop.py %*
) else (
  python head_display\laptop.py %*
)
if errorlevel 1 pause
