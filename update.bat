@echo off
REM NSE Stock Alert - fast, safe update on Windows
cd /d "%~dp0"
title NSE Stock Alert - Update

where git >nul 2>nul || (echo git is not installed or not on PATH. & pause & exit /b 1)
if not exist ".venv\Scripts\python.exe" (
  echo No .venv found. Run start.bat once first.
  pause
  exit /b 1
)

for /f "delims=" %%c in ('git rev-parse --short HEAD') do set "BEFORE=%%c"
git fetch --quiet || (echo git fetch failed. & pause & exit /b 1)
set "UPSTREAM="
for /f "delims=" %%u in ('git rev-parse --short "@{u}" 2^>nul') do set "UPSTREAM=%%u"

if defined UPSTREAM if "%BEFORE%"=="%UPSTREAM%" if not "%~1"=="--test" (
  echo Already up to date ^(%BEFORE%^). Nothing to test or update.
  pause
  exit /b 0
)

for /f "delims=" %%s in ('git status --porcelain --untracked-files=no') do (
  echo Local changes to tracked files - commit or undo them first:
  git status --short --untracked-files=no
  pause
  exit /b 1
)

git pull --ff-only || (echo git pull failed. & pause & exit /b 1)
for /f "delims=" %%c in ('git rev-parse --short HEAD') do set "AFTER=%%c"

set "DEVHASH="
for /f "usebackq delims=" %%h in (`.venv\Scripts\python.exe -c "import hashlib;h=hashlib.sha256();[h.update(open(f,'rb').read()) for f in ('requirements.txt','requirements-dev.txt')];print(h.hexdigest())"`) do set "DEVHASH=%%h"
set "OLDDEV="
if exist ".venv\installed-dev.ok" set /p OLDDEV=<".venv\installed-dev.ok"
if not "%DEVHASH%"=="%OLDDEV%" (
  echo == requirements changed: installing
  where uv >nul 2>nul
  if not errorlevel 1 (
    uv pip install --python ".venv\Scripts\python.exe" -r requirements-dev.txt || (echo Install failed. & pause & exit /b 1)
  ) else (
    ".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt || (echo Install failed. & pause & exit /b 1)
  )
  >".venv\installed-dev.ok" echo %DEVHASH%
)

echo == Tests
".venv\Scripts\python.exe" -m pytest -q || (
  echo Tests failed! Please fix before restarting the engine.
  pause
  exit /b 1
)

echo.
echo Updated %BEFORE% -^> %AFTER% and all tests passed.
echo If the engine is currently running, restart it ^(Ctrl+C then start.bat, or restart the scheduled task^).
pause
