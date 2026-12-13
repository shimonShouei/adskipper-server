#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 24.04 VM (Oracle A1 arm64, Vultr, Hetzner...).
# Usage (as root):  PROVIDER=oracle REPO_URL=git@github.com:you/adskipper-server.git bash bootstrap-server.sh
#                   PROVIDER=generic ...   for any other provider
set -euo pipefail

PROVIDER="${PROVIDER:-generic}"
REPO_URL="${REPO_URL:?set REPO_URL to your server repo}"
APP_DIR=/opt/adskipper
APP_UID=10001   # must match the uid in the Dockerfile

echo "==> base packages"
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get -y upgrade
DEBIAN_FRONTEND=noninteractive apt-get -y install ca-certificates curl git sqlite3 restic sysstat unattended-upgrades

echo "==> timezone (so timers and logs read in Israel time)"
timedatectl set-timezone Asia/Jerusalem

echo "==> firewall (before Docker, so Docker's own rules are not persisted)"
if [ "$PROVIDER" = "oracle" ]; then
  # OCI Ubuntu images ship iptables rules that REJECT everything except SSH.
  # Also open TCP 80/443 (and UDP 443) in the VCN Security List in the OCI console.
  # (Docker-published ports are DNAT-ed through FORWARD, so these INPUT rules only matter for host-level listeners; harmless, kept.)
  DEBIAN_FRONTEND=noninteractive apt-get -y install iptables-persistent   # provides `netfilter-persistent`; `set -e` would abort without it
  iptables -C INPUT -p tcp -m state --state NEW -m multiport --dports 80,443 -j ACCEPT 2>/dev/null || \
    iptables -I INPUT -p tcp -m state --state NEW -m multiport --dports 80,443 -j ACCEPT
  iptables -C INPUT -p udp --dport 443 -j ACCEPT 2>/dev/null || iptables -I INPUT -p udp --dport 443 -j ACCEPT
  netfilter-persistent save
else
  apt-get -y install ufw
  ufw allow OpenSSH
  ufw allow 80/tcp
  ufw allow 443/tcp
  ufw allow 443/udp
  ufw --force enable
  # Note: Docker-published ports bypass ufw. We only publish 80/443 publicly and 8765 on 127.0.0.1.
fi

echo "==> Docker Engine + compose plugin (official convenience script)"
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sh
fi
systemctl enable --now docker

echo "==> automatic security updates; reboot (if needed) at 04:45, after the 04:00 backup"
cat >/etc/apt/apt.conf.d/52adskipper-unattended <<'EOF'
Unattended-Upgrade::Automatic-Reboot "true";
Unattended-Upgrade::Automatic-Reboot-Time "04:45";
EOF
dpkg-reconfigure -f noninteractive unattended-upgrades

echo "==> app directories"
mkdir -p "$APP_DIR/data"
if [ ! -d "$APP_DIR/src/.git" ]; then
  git clone "$REPO_URL" "$APP_DIR/src"
fi
chown -R "$APP_UID:$APP_UID" "$APP_DIR/data"

cat <<EOF

Done. Next:
  1. Copy docker-compose.yml, Caddyfile, .env (from .env.example) and backup.env into $APP_DIR
     chmod 600 $APP_DIR/.env $APP_DIR/backup.env
  2. Copy your data (checkpoint, classifier, fingerprints, feedback) into $APP_DIR/data
     then: chown -R $APP_UID:$APP_UID $APP_DIR/data
  3. Copy deploy/*.sh into $APP_DIR/deploy and run: $APP_DIR/deploy/deploy.sh
  4. Backups:  set -a; . $APP_DIR/backup.env; set +a; restic init
     then install deploy/adskipper-backup.{service,timer} into /etc/systemd/system and
     systemctl enable --now adskipper-backup.timer
EOF
