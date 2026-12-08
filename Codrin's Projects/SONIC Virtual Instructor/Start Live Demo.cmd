@echo off
rem Chris's Retirement Plan: the walk-up professor demo (face + simulated G1 on this laptop, tutor on the Uno Q).
rem Opens http://127.0.0.1:8774/ once the Uno Q tutor is ready. Add ?record=1 to the URL for recording mode.
cd /d "%~dp0"
start "" /b cmd /c "timeout /t 25 >nul & start http://127.0.0.1:8774/"
".venv\Scripts\python.exe" -m professor_action.live_demo %*
if errorlevel 1 pause
