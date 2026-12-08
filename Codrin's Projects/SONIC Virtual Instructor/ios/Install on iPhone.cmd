@echo off
title Install Professor on iPhone
pushd "%~dp0"
wsl.exe -d Ubuntu-24.04 --exec bash ./install-on-iphone.sh
if errorlevel 1 pause
popd
