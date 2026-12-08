@echo off
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0runs\professor-action\laptop-control-bench\rerun.ps1" %*
pause
