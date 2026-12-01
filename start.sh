#!/usr/bin/env bash
# NSE Stock Alert - start (macOS / Linux):  ./start.sh
set -e
cd "$(dirname "$0")"

PY=$(command -v python3 || command -v python || true)
if [ -z "$PY" ]; then
  echo "Python 3.13 is required: https://www.python.org/downloads/"
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "First run: creating a private Python environment..."
  "$PY" -m venv .venv
fi

# Reinstall whenever requirements.txt changes (its hash is stored in .venv/installed.ok)
REQHASH=$(.venv/bin/python -c "import hashlib;print(hashlib.sha256(open('requirements.txt','rb').read()).hexdigest())")
OLDHASH=$(cat .venv/installed.ok 2>/dev/null || true)
if [ "$REQHASH" != "$OLDHASH" ]; then
  echo "Installing required packages - this takes a few minutes the first time..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python .venv/bin/python -r requirements.txt
  else
    .venv/bin/python -m pip install -r requirements.txt
  fi
  echo "$REQHASH" > .venv/installed.ok
fi

exec .venv/bin/python app.py start "$@"
