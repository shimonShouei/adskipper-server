#!/usr/bin/env bash
# Foreground supervisor used by autostart: keeps Tailscale + Funnel healthy (every 30 s) and runs the server loop.
# Staying in the foreground also keeps the WSL distro running while Windows is logged in.
DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$DIR"; mkdir -p logs
exec 7>logs/run_all.flock; flock -n 7 || { echo "run_all already running"; exit 0; }
( while true; do ./tailscale.sh ensure 7>&- >/dev/null 2>&1; sleep 30; done ) 7>&- &
exec ./start.sh 7>&-
