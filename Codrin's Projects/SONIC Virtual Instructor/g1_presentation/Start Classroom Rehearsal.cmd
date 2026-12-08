@echo off
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0..\professor_action\presentation_start.ps1"
if errorlevel 1 pause
