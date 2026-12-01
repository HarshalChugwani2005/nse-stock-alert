#!/usr/bin/env bash
# One-time server setup (Ubuntu 22.04 / 24.04, Debian 12): Python 3.13, the packages, the IST clock,
# swap on small machines, and two services that start at boot and restart after a crash.
#
#   cd ~/nse-stock-alert && bash deploy/setup.sh
#
# Run it as the normal user that will own the app (with sudo rights), not as root.
# Dashboard address: 127.0.0.1 by default (SSH tunnel). With Tailscale installed and logged in:
#   DASHBOARD_ADDRESS=$(tailscale ip -4) bash deploy/setup.sh
# Safe to run again (e.g. to change the dashboard address).
set -euo pipefail
cd "$(dirname "$0")/.."
APP_DIR=$(pwd)
APP_USER=$(id -un)
if [ -z "${DASHBOARD_ADDRESS:-}" ] && [ -f .deploy_address ]; then
  DASHBOARD_ADDRESS=$(cat .deploy_address)
fi
ADDRESS=${DASHBOARD_ADDRESS:-127.0.0.1}

if [ "$APP_USER" = "root" ]; then
  echo "Run this as a normal user, not root. Create one first:"
  echo "  adduser nse && usermod -aG sudo nse && su - nse"
  exit 1
fi
case "$ADDRESS" in
  127.0.0.1|localhost|100.*) ;;
  *) echo "DASHBOARD_ADDRESS=$ADDRESS looks public. The dashboard has no login: use 127.0.0.1 or a Tailscale 100.x address."
     exit 1 ;;
esac
echo "$ADDRESS" > .deploy_address

echo "== System packages and the India time zone"
sudo apt-get update -y
sudo apt-get install -y git curl ca-certificates
sudo timedatectl set-timezone Asia/Kolkata

# Training peaks at a few GB: give small machines swap so it can't be killed for lack of memory.
mem_mb=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
if [ "$mem_mb" -lt 3500 ] && [ "$(swapon --noheadings | wc -l)" -eq 0 ]; then
  echo "== ${mem_mb} MB of RAM and no swap: adding a 4 GB swap file"
  sudo fallocate -l 4G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

echo "== Python 3.13 (via uv; the system Python is left alone)"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
[ -x .venv/bin/python ] || uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -c "import hashlib;h=hashlib.sha256();[h.update(open(f,'rb').read()) for f in ('requirements.txt','requirements-dev.txt')];print(h.hexdigest())" > .venv/installed.ok
mkdir -p data models logs
[ -f config.yaml ] || cp config.example.yaml config.yaml

echo "== Checking the install with the test suite"
.venv/bin/python -m pytest -q

echo "== Services (start at boot, restart after a crash)"
for unit in nse-engine nse-dashboard; do
  sed -e "s|@USER@|$APP_USER|g" -e "s|@DIR@|$APP_DIR|g" -e "s|@ADDRESS@|$ADDRESS|g" \
      "deploy/$unit.service" | sudo tee "/etc/systemd/system/$unit.service" >/dev/null
done
sudo systemctl daemon-reload
sudo systemctl enable nse-engine nse-dashboard

if [ -f .env ]; then
  sudo systemctl restart nse-engine nse-dashboard
  echo
  echo "Running. Check with:  systemctl status nse-engine   and   tail -f logs/app.log"
else
  echo
  echo "No .env yet: copy data/, models/ and .env from your PC (README: Run it on a server),"
  echo "or run  .venv/bin/python app.py setup  here. Then:  sudo systemctl start nse-engine nse-dashboard"
fi
echo "Dashboard: http://$ADDRESS:8501"
[ "$ADDRESS" = "127.0.0.1" ] && echo "  from your PC:  ssh -L 8501:127.0.0.1:8501 $APP_USER@<server>  then open http://localhost:8501"
exit 0
