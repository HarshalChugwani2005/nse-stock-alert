#!/usr/bin/env bash
# Update the server to the latest main and restart:  bash deploy/update.sh [--restart] [--force] [--test]
# - Fast no-op when already up to date (skips pytest unless --test or --restart is passed)
# - Restarts only the service(s) affected by the changed files (and syncs systemd units if changed)
# - Refuses to restart nse-engine during NSE market hours (09:15-15:30 IST) unless --force is passed
# - Verifies services stay active after restart and rolls back to the previous commit if nse-engine fails
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

DO_RESTART=0
DO_FORCE=0
DO_TEST=0
for arg in "$@"; do
  case "$arg" in
    --restart) DO_RESTART=1 ;;
    --force)   DO_FORCE=1 ;;
    --test)    DO_TEST=1 ;;
    *) echo "Unknown option: $arg (supported: --restart --force --test)"; exit 2 ;;
  esac
done

req_hash() {
  .venv/bin/python -c "import hashlib;h=hashlib.sha256();[h.update(open(f,'rb').read()) for f in ('requirements.txt','requirements-dev.txt')];print(h.hexdigest())"
}

sync_deps() {
  local want
  want=$(req_hash)
  if [ "$want" != "$(cat .venv/installed.ok 2>/dev/null || true)" ]; then
    echo "== requirements changed: installing"
    uv pip install --python .venv/bin/python -r requirements-dev.txt
    echo "$want" > .venv/installed.ok
  fi
}

sync_units() {
  local app_dir app_user address
  app_dir=$(pwd)
  app_user=$(id -un)
  address=$(cat .deploy_address 2>/dev/null || echo 127.0.0.1)
  for unit in nse-engine nse-dashboard; do
    sed -e "s|@USER@|$app_user|g" -e "s|@DIR@|$app_dir|g" -e "s|@ADDRESS@|$address|g" \
        "deploy/$unit.service" | sudo tee "/etc/systemd/system/$unit.service" >/dev/null
  done
  sudo systemctl daemon-reload
}

before=$(git rev-parse --short HEAD)
git fetch --quiet
upstream=$(git rev-parse --short '@{u}' 2>/dev/null || echo "")

if [ -n "$upstream" ] && [ "$before" = "$upstream" ] && [ "$DO_RESTART" = 0 ] && [ "$DO_TEST" = 0 ]; then
  echo "Already up to date ($before). Nothing to test or restart (add --restart or --test)."
  exit 0
fi

# Preserve config.yaml across the transition if it was tracked in an older commit.
cfg_backup=""
restore_cfg() {
  if [ -n "${cfg_backup:-}" ] && [ -f "$cfg_backup" ]; then
    mv "$cfg_backup" config.yaml
    cfg_backup=""
  fi
}
trap restore_cfg EXIT
if git ls-files --error-unmatch config.yaml >/dev/null 2>&1; then
  if ! git diff --quiet -- config.yaml; then
    cfg_backup=$(mktemp)
    cp config.yaml "$cfg_backup"
    git checkout -- config.yaml
  fi
fi

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "Local changes to tracked files - commit or undo them first:"
  git status --short --untracked-files=no
  exit 1
fi

git pull --ff-only
restore_cfg
if [ ! -f config.yaml ] && [ -f config.example.yaml ]; then
  cp config.example.yaml config.yaml
fi
after=$(git rev-parse --short HEAD)

sync_deps

if [ "$before" != "$after" ] || [ "$DO_TEST" = 1 ]; then
  echo "== Tests"
  if ! .venv/bin/python -m pytest -q; then
    echo "Tests failed: NOT restarting; the engine keeps running $before. Fix, push, run this again."
    exit 1
  fi
fi

if [ "$before" = "$after" ] && [ "$DO_RESTART" = 0 ]; then
  echo "Already up to date ($after). Nothing restarted (add --restart to restart anyway)."
  exit 0
fi

changed=$(git diff --name-only "$before" "$after")
restart_engine=0
restart_dash=0
units_changed=0

if [ "$DO_RESTART" = 1 ]; then
  restart_engine=1
  restart_dash=1
else
  while IFS= read -r f; do
    [ -z "$f" ] && continue
    case "$f" in
      deploy/nse-engine.service)    units_changed=1; restart_engine=1 ;;
      deploy/nse-dashboard.service) units_changed=1; restart_dash=1 ;;
      requirements*.txt)            restart_engine=1; restart_dash=1 ;;
      app.py|src/*)                 restart_engine=1; restart_dash=1 ;;
      dashboard.py)                 restart_dash=1 ;;
    esac
  done <<< "$changed"
fi

if [ "$units_changed" = 1 ]; then
  echo "== Syncing systemd unit files"
  sync_units
fi

if [ "$restart_engine" = 0 ] && [ "$restart_dash" = 0 ]; then
  echo "Updated $before -> $after (no runtime files changed; skipping service restart)."
  exit 0
fi

if [ "$restart_engine" = 1 ] && [ "$DO_FORCE" = 0 ]; then
  if .venv/bin/python -c "from src.market import is_market_open; raise SystemExit(0 if is_market_open() else 1)"; then
    echo "NSE market is currently OPEN. Refusing to restart nse-engine during live hours (pass --force to override)."
    if [ "$restart_dash" = 1 ]; then
      sudo systemctl restart nse-dashboard
      echo "Restarted nse-dashboard only."
    fi
    exit 1
  fi
fi

to_restart=()
[ "$restart_engine" = 1 ] && to_restart+=(nse-engine)
[ "$restart_dash" = 1 ] && to_restart+=(nse-dashboard)
sudo systemctl restart "${to_restart[@]}"

sleep 3
for svc in "${to_restart[@]}"; do
  if ! systemctl is-active --quiet "$svc"; then
    echo "ERROR: $svc failed to stay active after restart!"
    sudo journalctl -u "$svc" -n 20 --no-pager || true
    if [ "$before" != "$after" ] && [ "$svc" = "nse-engine" ]; then
      echo "Rolling back to $before..."
      git reset --hard "$before"
      restore_cfg
      sync_deps
      [ "$units_changed" = 1 ] && sync_units
      sudo systemctl restart "${to_restart[@]}"
    fi
    exit 1
  fi
done

echo "Updated $before -> $after and restarted: ${to_restart[*]}."
[ "$restart_engine" = 1 ] && systemctl --no-pager --lines=0 status nse-engine | head -3
