#!/usr/bin/env bash
# Userspace Tailscale for this folder (no root, no system service). Same setup as the original AdSkipper box.
#   ./tailscale.sh install      download the static tailscale binaries into bin/
#   ./tailscale.sh up           start tailscaled and log in (prints a login URL the first time)
#   ./tailscale.sh funnel       publish http://127.0.0.1:$PORT at https://<hostname>.<tailnet>.ts.net
#   ./tailscale.sh ensure       idempotent: daemon running, and funnel on if logged in (used by run_all.sh)
#   ./tailscale.sh status
# Hostname: $TS_HOSTNAME (default adskipper-laptop). Never prints auth keys.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$DIR"; mkdir -p bin ts_state logs
PORT=${PORT:-8765}; TS_HOSTNAME=${TS_HOSTNAME:-adskipper-laptop}; TS_VERSION=${TS_VERSION:-1.106.4}
SOCK="$DIR/ts_state/tailscaled.sock"
TS="$DIR/bin/tailscale --socket=$SOCK"
ts() { date '+%F %T'; }
log() { echo "$(ts) tailscale: $*" >> logs/tailscale.log; }
install() {
  [ -x bin/tailscaled ] && [ -x bin/tailscale ] && return 0
  curl -fsSL -o /tmp/ts.tgz "https://pkgs.tailscale.com/stable/tailscale_${TS_VERSION}_amd64.tgz" &&
    tar -xzf /tmp/ts.tgz -C /tmp && cp /tmp/tailscale_${TS_VERSION}_amd64/tailscale /tmp/tailscale_${TS_VERSION}_amd64/tailscaled bin/ &&
    chmod +x bin/tailscale bin/tailscaled
}
daemon_alive() { pgrep -f "tailscaled --tun=userspace-networking --statedir=$DIR/ts_state" >/dev/null 2>&1 && [ -S "$SOCK" ]; }
backend() { timeout 10 $TS status --json 2>/dev/null | python3 -c 'import sys,json;print(json.load(sys.stdin).get("BackendState",""))' 2>/dev/null; }
funnel_ok() { local o; o=$(timeout 10 $TS funnel status 2>/dev/null); echo "$o" | grep -q "Funnel on" && echo "$o" | grep -q "127.0.0.1:$PORT"; }
daemon() {
  install || { log "install failed"; return 1; }
  daemon_alive && return 0
  log "starting tailscaled"
  setsid nohup bin/tailscaled --tun=userspace-networking --statedir="$DIR/ts_state" --socket="$SOCK" >> logs/tailscaled.log 2>&1 < /dev/null 9>&- 8>&- &
  for _ in $(seq 1 20); do sleep 1; [ -S "$SOCK" ] && [ -n "$(backend)" ] && return 0; done
  return 1
}
case "${1:-status}" in
  install) install;;
  up) daemon && $TS up --hostname="$TS_HOSTNAME" --timeout=20s 2>&1 | grep -v -i "authkey" ; $TS status --self=true --peers=false 2>&1 | head -5;;
  funnel) daemon && timeout 30 $TS funnel --bg "$PORT"; $TS funnel status;;
  status) if daemon_alive; then echo "backend=$(backend)"; $TS funnel status 2>&1 | head -6; else echo "tailscaled down"; fi;;
  ensure)
    exec 8>logs/tailscale.flock; flock -w 60 8 || exit 1
    daemon || exit 1
    st=$(backend)
    [ "$st" = Running ] || { log "backend '$st' (needs login? run ./tailscale.sh up)"; exit 1; }
    funnel_ok || { log "funnel missing :$PORT -> funnel --bg"; timeout 30 $TS funnel --bg "$PORT" >> logs/tailscale.log 2>&1; }
    exit 0;;
  *) echo "usage: $0 install|up|funnel|ensure|status"; exit 2;;
esac
