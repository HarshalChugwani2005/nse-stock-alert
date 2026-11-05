@echo off
REM Double-click: run the alert engine automatically (hidden) at logon and on weekday mornings.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\install_autostart.ps1"
pause
