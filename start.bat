@echo off
REM NSE Stock Alert - double-click to start (Windows)
cd /d "%~dp0"
title NSE Stock Alert

where python >nul 2>nul
if errorlevel 1 (
  echo Python is not installed. Install Python 3.13 from https://www.python.org/downloads/
  echo IMPORTANT: tick "Add Python to PATH" during install, then double-click start.bat again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo First run: creating a private Python environment...
  python -m venv .venv
)

REM Reinstall whenever requirements.txt changes (its hash is stored in .venv\installed.ok)
REM (no quotes around the relative exe path: cmd strips a leading quote inside for /f)
set "REQHASH="
for /f "usebackq delims=" %%h in (`.venv\Scripts\python.exe -c "import hashlib;print(hashlib.sha256(open('requirements.txt','rb').read()).hexdigest())"`) do set "REQHASH=%%h"
if not defined REQHASH set "REQHASH=unknown"
set "OLDHASH="
if exist ".venv\installed.ok" set /p OLDHASH=<".venv\installed.ok"
if not "%REQHASH%"=="%OLDHASH%" (
  echo Installing required packages - this takes a few minutes the first time...
  where uv >nul 2>nul
  if not errorlevel 1 (
    uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt || (echo Install failed. & pause & exit /b 1)
  ) else (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Install failed. & pause & exit /b 1)
  )
  >".venv\installed.ok" echo %REQHASH%
)

".venv\Scripts\python.exe" app.py start %*
pause
