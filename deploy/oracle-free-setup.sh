#!/usr/bin/env bash
# One-time setup on Ubuntu (Oracle Cloud Always Free VM).
set -euo pipefail

APP_DIR="${APP_DIR:-$HOME/xauusd_dynamic_bot}"
REPO_URL="${REPO_URL:-}"

echo "=== XAU Bot — Oracle Cloud free VM setup ==="

sudo apt-get update -qq
sudo apt-get install -y python3 python3-venv python3-pip git ufw

if [[ -n "$REPO_URL" ]]; then
  git clone "$REPO_URL" "$APP_DIR"
fi
cd "$APP_DIR"

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Edit .env: nano $APP_DIR/.env"
fi

mkdir -p logs data
chmod +x run_live.sh

# Firewall: SSH + dashboard
sudo ufw allow OpenSSH
sudo ufw allow 8080/tcp
sudo ufw --force enable

# Oracle Ubuntu images ship iptables rules that only allow SSH and REJECT
# everything else *before* UFW chains — open 8080 in that ruleset too.
if [[ -f /etc/iptables/rules.v4 ]] && ! grep -q 'dport 8080' /etc/iptables/rules.v4; then
  sudo sed -i '/-A INPUT -p tcp -m state --state NEW -m tcp --dport 22 -j ACCEPT/a -A INPUT -p tcp -m state --state NEW -m tcp --dport 8080 -j ACCEPT' /etc/iptables/rules.v4
  sudo iptables -I INPUT 5 -p tcp -m state --state NEW -m tcp --dport 8080 -j ACCEPT
  if command -v netfilter-persistent >/dev/null 2>&1; then
    sudo netfilter-persistent save
  fi
fi

# systemd — bot
sudo tee /etc/systemd/system/xau-bot.service > /dev/null <<EOF
[Unit]
Description=XAU SMC Scalp Bot
After=network-online.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$APP_DIR
Environment=PYTHONUNBUFFERED=1
ExecStart=$APP_DIR/.venv/bin/python main.py
Restart=always
RestartSec=15

[Install]
WantedBy=multi-user.target
EOF

# systemd — dashboard
sudo tee /etc/systemd/system/xau-dashboard.service > /dev/null <<EOF
[Unit]
Description=XAU Bot Dashboard
After=network-online.target xau-bot.service

[Service]
Type=simple
User=$USER
WorkingDirectory=$APP_DIR
Environment=PYTHONUNBUFFERED=1
EnvironmentFile=-$APP_DIR/.env
ExecStart=$APP_DIR/.venv/bin/python web/dashboard.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable xau-bot xau-dashboard
sudo systemctl start xau-bot xau-dashboard

PUBLIC_IP=$(curl -s ifconfig.me || echo "YOUR_VM_IP")
echo ""
echo "Done. Open dashboard: http://${PUBLIC_IP}:8080"
echo "Set DASHBOARD_PIN in .env for basic protection."
echo "Logs: journalctl -u xau-bot -f"
