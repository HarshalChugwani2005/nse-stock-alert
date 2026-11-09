#!/usr/bin/env bash
# Update the server to the latest main and restart:  bash deploy/update.sh
# Pulls, reinstalls packages if requirements changed, runs the tests, and only restarts when they pass,
# so a broken push never replaces a working engine. Settings changed from the dashboard (config.yaml)
# are kept across the pull.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

before=$(git rev-parse --short HEAD)
stashed=0
if ! git diff --quiet -- config.yaml; then
  git stash push --quiet -m "server config.yaml" -- config.yaml
  stashed=1
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "Local changes to tracked files other than config.yaml - commit or undo them first:"
  git status --short --untracked-files=no
  [ "$stashed" = 1 ] && git stash pop --quiet
  exit 1
fi
git pull --ff-only
if [ "$stashed" = 1 ] && ! git stash pop --quiet; then
  echo "config.yaml changed both here and in the repo. Your server copy is in 'git stash list';"
  echo "merge it by hand (git checkout -- config.yaml && git stash pop), then run this again."
  exit 1
fi
after=$(git rev-parse --short HEAD)

want=$(.venv/bin/python -c "import hashlib;print(hashlib.sha256(open('requirements.txt','rb').read()).hexdigest())")
if [ "$want" != "$(cat .venv/installed.ok 2>/dev/null || true)" ]; then
  echo "== requirements.txt changed: installing"
  uv pip install --python .venv/bin/python -r requirements-dev.txt
  echo "$want" > .venv/installed.ok
fi

echo "== Tests"
if ! .venv/bin/python -m pytest -q; then
  echo "Tests failed: NOT restarting; the engine keeps running $before. Fix, push, run this again."
  exit 1
fi

if [ "$before" = "$after" ] && [ "${1:-}" != "--restart" ]; then
  echo "Already up to date ($after). Nothing restarted (add --restart to restart anyway)."
  exit 0
fi
sudo systemctl restart nse-engine nse-dashboard
echo "Updated $before -> $after and restarted."
systemctl --no-pager --lines=0 status nse-engine | head -3
