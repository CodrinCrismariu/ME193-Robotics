@echo off
rem Works both from board\ in the project and from laptop\ in the board bundle (next to head_display\).
if exist "%~dp0head_display" (cd /d "%~dp0") else (cd /d "%~dp0..")
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" head_display\laptop.py %*
) else (
  python head_display\laptop.py %*
)
if errorlevel 1 pause
