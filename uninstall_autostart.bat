@echo off
REM Double-click: stop running automatically and stop the hidden engine.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\uninstall_autostart.ps1"
pause
